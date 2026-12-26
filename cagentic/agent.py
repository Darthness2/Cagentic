"""Thin compatibility wrapper around QueryEngine.

The real loop lives in `cagentic.engine.QueryEngine`. This shim renders the
QueryEngine event stream to the terminal — which is what the REPL also does,
just inlined here.
"""

from __future__ import annotations

import logging
import re
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from . import ui
from .engine import STOPPED, Message, QueryEngine
from .ollama_client import OllamaClient, OllamaError
from .state import AppState
from .tools import ToolContext, ask_at_the_terminal, last_truncated, was_cut

logger = logging.getLogger(__name__)


class Agent:
    answer_apart = False  # the answer is wanted by itself, not among what is drawn
    # Called wherever a chat can be stored in the middle of a turn: once the message is in it, and
    # at each step, when every tool call has its result.
    on_step: Optional[Callable[["Agent"], None]] = None
    answering = False  # until the turn is over and stored
    prompt_follows = True  # where Ctrl-O shows the rest of a result; not after `cagentic -p`

    def __init__(
        self,
        client: OllamaClient,
        model: str,
        root: Path,
        yolo: bool = False,
        temperature: float = 0.4,
        on_turn_complete: Optional[Callable] = None,
        tools_enabled: bool = True,
        on_tools_disabled: Optional[Callable] = None,
        config: Optional[dict] = None,
        stream: bool = True,
        compact_schemas: bool = True,
        user_name: Optional[str] = None,
        dry_run: bool = False,
    ) -> None:
        self.state = AppState(
            workspace=root,
            home=Path.home(),
            yolo=yolo,
            tools_enabled=tools_enabled,
            user_name=user_name,
            dry_run=dry_run,
            plan_mode=dry_run,
        )
        from .permissions import terminal_resolver

        self.engine = QueryEngine(
            client=client,
            state=self.state,
            model=model,
            temperature=temperature,
            config=config,
            permission_resolver=terminal_resolver,
            stream=stream,
            compact_schemas=compact_schemas,
        )
        self.engine.executor.ask_user = ask_at_the_terminal
        self.engine.get_ready = self._bring_in_model
        self._memory: dict[bool, Any] = {}  # by whether it is Magnitude's
        self.client = client
        self.on_turn_complete = on_turn_complete
        self.on_tools_disabled = on_tools_disabled
        self.last_turn_failed = False
        # Text the user typed *during* the last turn (type-ahead). The REPL
        # submits it as the next turn instead of prompting.
        self.pending_input: str | None = None
        # Text the user was mid-typing when a turn ended — pre-fills the next
        # prompt so an unfinished line isn't silently thrown away.
        self.pending_partial: str = ""
        self._unconfined_said = False

        if on_tools_disabled is not None:

            def _watch(state, key, val):
                if key == "tools_enabled" and val is False:
                    try:
                        on_tools_disabled(self)
                    except Exception:
                        pass

            self.state.subscribe(_watch)

    @property
    def model(self) -> str:
        return self.engine.model

    @model.setter
    def model(self, value: str) -> None:
        self.engine.model = value

    @property
    def messages(self) -> list[dict]:
        return self.engine.messages

    @property
    def tools_enabled(self) -> bool:
        return self.state.tools_enabled

    @tools_enabled.setter
    def tools_enabled(self, value: bool) -> None:
        self.state.update(tools_enabled=value)
        self.engine.refresh_system_prompt()

    @property
    def ctx(self) -> ToolContext:
        return ToolContext(
            **self.state.to_tool_ctx_kwargs(),
            state=self.state,
            engine=self.engine,
            background=self.engine.background,
            tasks=self.engine.task_graph,
            teams=self.engine.teams,
            read_cache=self.engine._read_cache,
            widget_action=self.engine.executor.widget_action,
        )

    def reset(self) -> None:
        self.engine.reset()

    def load_messages(self, messages: list[dict]) -> None:
        self.engine.load_messages(messages)

    def refresh_system_prompt(self) -> None:
        self.engine.refresh_system_prompt()

    _refresh_system_prompt = refresh_system_prompt

    def turn(self, user_input: str, typeahead=None) -> str:
        """Run one turn. Returns the final text.

        `typeahead` (optional) lets the user compose while the model streams:
        plain Enter queues a message for the next turn, Ctrl-C interrupts this
        one and sends what was typed. The queued text is collected afterwards
        via `pending_input`, so the REPL submits it without re-prompting.
        """
        self.last_turn_failed = False
        self.pending_input = None
        self.pending_partial = ""
        active_ta = typeahead if (typeahead is not None and typeahead.can_run) else None
        # The echo row must live outside the scroll region, or streamed output
        # scrolls straight over what the user is typing.
        bar = ui.StatusBar(
            # The engine's figure: a count of the message texts left out the tool definitions,
            # so the bar said 9% while the model had read 18%.
            ctx_tokens=self.engine.context_usage()["used"],
            extra_reserved_rows=1 if active_ta else 0,
            # Read per turn, not once: `/model` can move the window mid-session.
            ctx_limit=self.engine.context_window(),
            compact_at=self.engine.compact_threshold(),
        )
        bar.start()
        if active_ta:
            active_ta.start_after_bar(bar)
        rs = _RenderState(answer_apart=self.answer_apart, prompt_follows=self.prompt_follows)
        gen = self.engine.submit_message(user_input)
        interrupt_check = active_ta.make_interrupt_check() if active_ta else None
        # Asked between events below, and by the engine while the model is silent: Ctrl-C did
        # nothing until the first word, minutes away for a large model that is still loading.
        self.engine.stop_asked = interrupt_check
        self.answering = True
        try:
            for msg in gen:
                if msg.kind == "delta" or msg.data.get("delta"):
                    bar.on_delta(msg.data.get("text", ""))
                elif msg.kind in ("context", "done"):
                    bar.on_done(self.engine.context_usage()["used"])
                render_event(msg, rs)
                # A message that a hook refused has no id: it isn't in the chat.
                asked = msg.kind == "user" and "id" in msg.data
                if self.on_step and (asked or msg.kind == "context"):
                    self.on_step(self)
                if msg.kind == "tool_call":
                    self._say_unconfined(msg.data.get("name", ""), rs)
                # POSIX Ctrl-C reaches the reader thread as \x03 rather than a
                # signal (the reader disables ISIG), so the loop has to poll.
                if interrupt_check is not None and interrupt_check():
                    close = getattr(gen, "close", None)
                    if callable(close):
                        close()
                    break
            # The engine hears it too, and ends by itself while the model is still silent.
            if interrupt_check is not None and interrupt_check() and not rs.completed:
                _say_stopped(rs)
        except KeyboardInterrupt:
            # On Windows, and anywhere while a question is open, Ctrl-C arrives here as a signal
            # instead. Keep whatever was typed so it isn't lost with the interrupted turn.
            if active_ta:
                active_ta.capture_interrupt()
            close = getattr(gen, "close", None)
            if callable(close):
                close()
            _say_stopped(rs)
        finally:
            self.engine.stop_asked = None
            if active_ta:
                active_ta.stop()
                # Whatever is left is a half-typed line: no Enter, no Ctrl-C,
                # the turn just finished first. That used to die with the reader
                # thread, so the user watched their sentence vanish.
                self.pending_partial = active_ta.partial_buffer()
                active_ta.reset_partial()
                # Ctrl-C text wins over an Enter-queued message: it's the more
                # recent, more deliberate instruction.
                self.pending_input = active_ta.consume_interrupt()
                if self.pending_input is None and rs.completed and not rs.failed:
                    self.pending_input = active_ta.take_pending()
                elif self.pending_input is None and not self.pending_partial:
                    # As in the app: the chat didn't go the way the message assumed, so it is
                    # not sent but goes back to the line. It used to run into the same error.
                    self.pending_partial = active_ta.take_pending() or ""
            bar.stop()
            self.last_turn_failed = rs.failed or not rs.completed
            if self.on_turn_complete:
                try:
                    self.on_turn_complete(self)
                except Exception:
                    pass
            self.answering = False
        return rs.final_text

    def _bring_in_model(self) -> int:
        """Have a local model in memory before it is asked anything. The milliseconds that took.

        Asked while it isn't, its engine loads it first and says nothing until that is done, for
        minutes with a big one. The terminal said "thinking" through all of it and then "check
        VRAM", so a model on its way in looked stuck. And an Ollama that wasn't running ended
        every message, while the app starts it. Both are done here as they are in the app.
        """
        from . import local_models
        from .desktop import wake_ollama
        from .magnitude_client import MagnitudeClient
        from .model_memory import ModelMemory, model_key

        client, model, engine = self.engine.client, self.engine.model, self.engine
        big = isinstance(client, MagnitudeClient)
        if not big and (not isinstance(client, OllamaClient) or re.search(r"[:-]cloud$", model)):
            return 0
        if big not in self._memory:
            self._memory[big] = (
                local_models.Memory()
                if big
                else ModelMemory(
                    lambda: engine.client, start_ollama=lambda: wake_ollama(engine.client)
                )
            )
        memory = self._memory[big]
        began = 0.0
        spinner = ui.Spinner("")
        try:
            while not engine.stopping():
                status = {} if big else memory.status()
                rows = memory.rows() if big else status["models"]
                row = next((r for r in rows if model_key(r["name"]) == model_key(model)), {})
                state = row.get("state", "")
                if state == "loaded" and (began or not row.get("reload")):
                    break
                if not row and status.get("ollama") == "slow" and not memory.still_asking():
                    break  # a server that doesn't say what is loaded: just ask the model
                if began and state == "error":
                    problem = OllamaError(row["error"], retry=False)
                    problem.code = row["code"]
                    raise problem
                if not began:
                    began = time.monotonic()
                    memory.load(model)
                    spinner.set_label(_loading(model, row, big))
                    spinner.start()
                    continue
                spinner.set_label(_loading(model, row, big))
                time.sleep(0.2)  # also what Ctrl-C ends on Windows
        except BaseException:
            _stop_loading(memory, model, began)
            raise
        finally:
            spinner.stop()
        if engine.stopping():
            _stop_loading(memory, model, began)
        elif began and isinstance(client, OllamaClient):
            client.use_briefly(model)
        return int((time.monotonic() - began) * 1000) if began else 0

    def _say_unconfined(self, tool: str, rs: _RenderState) -> None:
        """Before the first command of a session, say so if nothing confines it to the folder."""
        from . import sandbox
        from .permissions import SHELL_TOOLS

        if self._unconfined_said or tool not in SHELL_TOOLS:
            return
        self._unconfined_said = True
        if note := sandbox.unconfined(self.engine.config):
            _end_stream_line(rs)
            ui.meta(note)

    def stream(self, user_input: str) -> Iterator[Message]:
        return self.engine.submit_message(user_input)


def _loading(model: str, row: dict, big: bool) -> str:
    """What a model on its way into memory waits for, in the app's words."""
    from .model_choice import display_name, size_text

    waits = row.get("waits_for")
    if waits == "engine" or (big and not row.get("size") and not row.get("context")):
        return "Starting Magnitude" if big else "Starting Ollama"
    size = size_text(int(row.get("file_size") or 0))
    return f"Loading {display_name(model)} into memory" + (f" ({size})" if size else "")


def _stop_loading(memory: Any, model: str, began: float) -> None:
    """Nobody waits for the model any more, so it isn't left coming in for minutes."""
    if not began:
        return
    try:
        memory.unload(model)
    except Exception:
        logger.warning("could not stop loading %s", model, exc_info=True)


@dataclass
class _ToolRun:
    """Successful calls of one tool in a row. They share a line, which names all they were about."""

    name: str
    about: list[str]


@dataclass
class _RenderState:
    final_text: str = ""
    streaming: bool = False
    streamed_any: bool = False
    streamed_visible: bool = False
    md: ui.StreamMarkdown | None = None
    # By call id: reads that run side by side are all announced before the first result.
    pending_tool_calls: dict[str, dict] = field(default_factory=dict)
    run: _ToolRun | None = None
    failed: bool = False
    completed: bool = False
    # The answer goes into a file or to another program: what is drawn here is only the work.
    answer_apart: bool = False
    prompt_follows: bool = True


def _short_path(p: str) -> str:
    """Replace the home directory with '~' for display."""
    if not p:
        return p
    try:
        from pathlib import Path

        home = str(Path.home())
        if p == home:
            return "~"
        if p.startswith(home + "/") or p.startswith(home + "\\"):
            return "~" + p[len(home) :]
    except Exception:
        pass
    return p


# What came back from the last calls, newest last: (what was called, all of its result). A row
# shows a few words of it and Ctrl-O everything.
step_results: deque[tuple[str, str]] = deque(maxlen=20)

_EXIT = re.compile(r"(?:PASS|FAIL) \(exit code (-?\d+)\)")
_STREAM = re.compile(r"--- (?:stdout|stderr|output)(?: so far)? ---")
_FIRST, _LAST = 2, 3  # lines of a command's output that are shown: how it began and how it ended

_NOT_RUN = re.compile(
    r"ERROR:\s*(?:(?:permission denied|blocked by hook) \((.*?)\)?"
    r"|((?:denied by|the user did not approve|not approved|plan mode is|dry run is"
    r"|tool '\S+' is not in).*?)\.?)\s*$",
    re.IGNORECASE,
)
_WHY_NOT_RUN = (
    (r"denied by the user, who said never|permission cache: never", "you said never for this tool"),
    (r".*nobody answered", "nobody answered in time"),
    (r"plan mode", "plan mode is on"),
    (r"dry run", "dry run is on"),
    (r".*not in an enabled tool group", "this tool is turned off"),
)


def _not_run(first_line: str) -> str:
    """Why a call never ran, in the app's words (`unrunReason` in app.js), or "" when it did."""
    found = _NOT_RUN.match(first_line)
    if not found:
        return ""
    why = found[1] or found[2] or ""
    for pattern, words in _WHY_NOT_RUN:
        if re.match(pattern, why, re.IGNORECASE):
            return f"Not run: {words}"
    if re.match(r"user denied|denied by the user|the user did not approve", why, re.IGNORECASE):
        return "You said no"
    if why.lower().startswith("the reply was stopped"):
        return "Stopped"
    rule = re.match(r"denied by rule\s+(.+)", why, re.IGNORECASE)
    return f"Not run: your rule {rule[1]} forbids it" if rule else f"Not run: {why}"


def _printed(result: str) -> list[str] | None:
    """The lines a command printed, or None when this is not the result of a command.

    Without the lines around them, which are for the model."""
    first, *lines = result.split("\n")
    if not _EXIT.fullmatch(first) and not (lines and _STREAM.fullmatch(lines[0])):
        return None
    while lines and lines[-1].startswith(("NOTE: ", "  ↳ ")):
        lines.pop()
    lines = [line.rstrip() for line in lines if not _STREAM.fullmatch(line)]
    while lines and not lines[-1]:
        lines.pop()
    while lines and not lines[0]:
        del lines[0]
    return [] if lines == ["(no output)"] else lines


def _whole(result: str) -> str:
    """A result as it was before it was cut for the model, if that is still known."""
    kept = (last_truncated() or {}) if was_cut(result) else {}
    text = str(kept.get("text") or "")
    if not text.startswith(result[:200]):  # several can be cut in one step, the newest is kept
        return result
    return text + ("\n(the rest was too long to keep)" if kept.get("clipped") else "")


def _show_printed(lines: list[str], ctrl_o: bool) -> None:
    """What a command printed, below its row. Only its exit code was shown, so nobody saw which
    test had failed unless the model said so."""
    left_out = len(lines) - _FIRST - _LAST
    if left_out > 1:
        note = f"… {left_out:,} more lines" + (" · Ctrl-O shows all of it" if ctrl_o else "")
        lines = [*lines[:_FIRST], "", *lines[-_LAST:]]
    for index, line in enumerate(lines):
        if left_out > 1 and index == _FIRST:
            print("    " + ui.color(note, ui.SOFT))
            continue
        text = ui.truncate(ui.sanitize(line.expandtabs()), max(1, ui.width() - 5))
        print("    " + ui.color(text, ui.MUTED))


def _outcome(result: str) -> str:
    """What came of a call, for the end of its row: "203 lines", "+4 -1", the reason it failed."""
    first, _, rest = result.partition("\n")
    failed = first.startswith("ERROR:")
    first = re.sub(r"^(?:ERROR|OK):\s*", "", first).strip()
    if size := re.fullmatch(r"(?:.+ {2})?\(([^()]+)\)(?: {2}(.+))?", first):
        return ui.single_line(size[1] + (f", {size[2]}" if size[2] else ""))
    if change := re.match(r"\S+ .* (\+\d+) (-\d+)(?: |$)", first):
        return ui.color(change[1], ui.OK) + " " + ui.color(change[2], ui.ERR)
    first = ui.single_line(first)
    more = 0 if failed or not rest.strip() else len(rest.strip("\n").split("\n"))
    if not more:
        return first
    tail = f" · {more:,} more line{'' if more == 1 else 's'}"
    return ui.truncate(first, max(12, ui.width() // 2 - len(tail))) + tail


def _tool_heading(name: str, labels: tuple[str, str] | None, count: int) -> str:
    """What to call this tool on screen.

    The engine ships `label`/`label_plural` on every tool event precisely so the
    terminal, the web page and the phone cannot drift on wording — and then only
    the gateway read them, so the terminal said `read_file` where the page said
    "Read file". The plural form carries its own {n} slot, so a collapsed run
    reads "Read 5 files" rather than "Read file  x 5". Falls back to the raw
    identifier for anything that arrives without labels.
    """
    one, many = labels or ("", "")
    if count > 1:
        if many:
            try:
                return many.format(n=count)
            except (KeyError, IndexError, ValueError):
                pass
        return f"{one or name}  × {count}"
    return one or name


def _print_tool_line(mark: str, heading: str, about: str, outcome: str, tone: str) -> None:
    """One call in one line. How it ended is kept when the line is too long: behind a long
    command there was no room for it, and nobody saw that the command had failed."""
    heading, about = ui.single_line(heading), ui.single_line(about)
    room = ui.width() - 4 - ui._vlen(heading) - 2 * bool(about) - 2 * bool(outcome)
    outcome = ui.truncate(outcome, max(room // 2, room - ui._vlen(about), min(30, room - 10)))
    about = ui.truncate(about, room - ui._vlen(outcome))
    unrun = tone == ui.MUTED
    line = ui.color(f"  {mark} ", tone) + ui.color(heading, ui.MUTED if unrun else ui.DUSK)
    if about:
        line += "  " + ui.color(about, ui.MUTED)
    if outcome:
        line += "  " + ui.color(outcome, ui.MUTED if tone == ui.OK else tone)
    print(ui.truncate(line, ui.width()))


def _end_stream_line(rs: _RenderState) -> None:
    if rs.streaming:
        if rs.md is not None:
            rs.md.flush()
            rs.streamed_visible = rs.md.visible_emitted
            if not rs.md.at_start:
                ui.sync_write("\n")
        rs.streaming = False
        rs.md = None


def _render_result(call: dict, result: str, first_line: str, ok: bool, rs: _RenderState) -> None:
    name = call.get("name") or ""
    labels = (call.get("label") or "", call.get("label_plural") or "")
    about = _short_path(call.get("summary") or "")
    run, rs.run = rs.run, None

    if ok and call.get("undo"):
        # A line for each memory or skill. A second one took the place of the first, like the
        # second of two files that were read, so nobody saw what else had been kept.
        ui.tool_result(re.sub(r"^OK: | \[\w+\]", "", first_line) + "  (/memory undo)")
        return
    if why := "" if ok else _not_run(first_line):
        _print_tool_line(
            "×", call.get("ask") or _tool_heading(name, labels, 1), about, why, ui.MUTED
        )
        return

    heading = _tool_heading(name, labels, 1)
    whole = _whole(result)
    printed = _printed(whole)
    asked = str((call.get("args") or {}).get("command") or about)
    step_results.append(
        (
            "  ".join(filter(None, (heading, ui.sanitize(asked)))),
            re.sub(r"^OK:\s*", "", whole) if printed is None else "\n".join(printed),
        )
    )
    if printed is not None:
        code = _EXIT.fullmatch(first_line)
        if code and code[1] == "0":
            _print_tool_line("✓", heading, about, "" if printed else "no output", ui.OK)
        else:
            ended = f"ended with exit code {code[1]}" if code else _outcome(first_line)
            _print_tool_line("×", heading, about, ended, ui.ERR)
        _show_printed(printed, rs.prompt_follows)
        return
    if not ok:
        _print_tool_line("×", heading, about, _outcome(result), ui.ERR)
        return

    if run is not None and run.name == name and about and ui.supports_cursor_control():
        # Over the line above: reading five files is one step to a person.
        run.about.append(about)
        rs.run = run
        ui.sync_write("\r\033[1A\033[2K")
        named = list(dict.fromkeys(run.about))
        if len(named) == 1:  # one file in several parts
            _print_tool_line("✓", heading, f"{about}  × {len(run.about)}", "", ui.OK)
            return
        many = _tool_heading(name, labels, len(run.about))
        _print_tool_line("✓", many, ", ".join(named), "", ui.OK)
        return
    rs.run = _ToolRun(name, [about])
    outcome = _outcome(result)
    if was_cut(result) and rs.prompt_follows:
        outcome = "Ctrl-O shows all of it" + (f" · {outcome}" if outcome else "")
    _print_tool_line("✓", heading, about, outcome, ui.OK)


def _say_stopped(rs: _RenderState) -> None:
    """What the chat says at this place when it is opened again, here and in the app. An interrupt
    that said nothing looked exactly like the model going quiet."""
    ui.stop_all_spinners()
    _end_stream_line(rs)
    ui.warn(STOPPED["text"])
    rs.failed = True


def render_event(event: Message, rs: _RenderState) -> None:
    k, d = event.kind, event.data
    if rs.answer_apart:
        if k in ("delta", "thinking"):
            return
        if k == "tool_call" and rs.final_text:  # it was not the answer yet
            ui.assistant(rs.final_text)
            rs.final_text = ""

    # Reasoning that arrives in pieces is part of the same running reply.
    streams = k == "delta" or (k == "thinking" and bool(d.get("delta")))
    if not streams:
        _end_stream_line(rs)

    # Any event that prints something else closes the in-place tool run —
    # the next same-name tool can no longer reach the line above with \r↑.
    if k not in ("tool_call", "tool_result", "user", "context"):  # these print nothing
        rs.run = None

    if streams:
        if not rs.streaming:
            rs.md = ui.reply_stream()
            rs.streaming = True
        if rs.md is not None:
            if d.get("reclaim"):
                # Already printed as the answer, and a terminal can't take it back.
                rs.md.end_reasoning()
                ui.meta("↑ that was the model thinking; its answer starts here")
            else:
                rs.md.feed(d["text"], dim=k == "thinking")
        rs.streamed_any = True
    elif k == "thinking":
        ui.thinking(d["text"])
    elif k == "plan":
        ui.plan(d["steps"])
    elif k == "narration":
        ui.meta(d["text"])
    elif k == "assistant":
        rs.final_text = d["text"]
        if rs.answer_apart:
            pass
        elif rs.streamed_any and rs.streamed_visible:
            rs.streamed_any = False
            rs.streamed_visible = False
        else:
            rs.streamed_any = False
            rs.streamed_visible = False
            if d["text"].strip():
                ui.assistant(d["text"])
    elif k == "tool_call":
        # Nothing is printed yet: how it went decides what the line looks like.
        rs.pending_tool_calls[d.get("id", "")] = d
    elif k == "tool_result":
        result, first_line = d.get("result") or "", d.get("first_line") or ""
        # The result carries the labels too, but the words of the call are the ones to keep.
        call = {**d, **rs.pending_tool_calls.pop(d.get("id", ""), {})}
        if not first_line.startswith("[CACHED"):
            _render_result(call, result, first_line, bool(d.get("ok", True)), rs)
    elif k == "info":
        ui.info(d["text"])
    elif k == "context":
        # The status bar already carries the running context figure, so printing it per turn
        # would repeat what is on screen. Kept as an event because the phone and the web page
        # draw a meter from it.
        pass
    elif k == "warn":
        ui.warn(d["text"])
    elif k == "error":
        rs.failed = True
        ui.error(d["text"])
    elif k == "compact":
        # `turn` is None when a longer context length gave the model the older messages back.
        if d.get("turn") is not None:
            ui.info(
                "this chat got long, so the model now works from a summary of the older messages"
            )
    elif k == "tool_denied":
        pass  # its result comes next, and says it in the same line as what was asked for
    elif k == "done":
        rs.completed = True
        from .fmt import fmt_reply_line

        if line := fmt_reply_line(d.get("stats") or {}):
            ui.meta(line)
        ending = d.get("ending")
        if ending:
            rs.failed = ending["how"] == "failed"
            ui.warn(ending["text"])
