"""Thin compatibility wrapper around QueryEngine.

The real loop lives in `cagentic.engine.QueryEngine`. This shim renders the
QueryEngine event stream to the terminal — which is what the REPL also does,
just inlined here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Optional

from . import ui
from .engine import Message, QueryEngine
from .ollama_client import OllamaClient
from .state import AppState
from .tools import ToolContext, was_cut


class Agent:
    answer_apart = False  # the answer is wanted by itself, not among what is drawn
    # Called wherever a chat can be stored in the middle of a turn: once the message is in it, and
    # at each step, when every tool call has its result.
    on_step: Optional[Callable[["Agent"], None]] = None
    answering = False  # until the turn is over and stored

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
        rs = _RenderState(answer_apart=self.answer_apart)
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
                ui.stop_all_spinners()
                # Say so. The Windows path below prints this; here the turn
                # simply stopped, so an interrupt with an empty type-ahead
                # buffer looked exactly like the model going quiet.
                print()
                ui.warn("turn interrupted — back to prompt")
                rs.failed = True
        except KeyboardInterrupt:
            # Windows path: Ctrl-C arrives here as a signal instead. Keep
            # whatever was typed so it isn't lost with the interrupted turn.
            if active_ta:
                active_ta.capture_interrupt()
            close = getattr(gen, "close", None)
            if callable(close):
                close()
            ui.stop_all_spinners()
            print()
            ui.warn("turn interrupted — back to prompt")
            rs.failed = True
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


@dataclass
class _ToolRun:
    """A run of consecutive successful tool calls of the same name —
    rendered as one line that updates in place ('read_file × 5')."""

    name: str
    count: int = 1


@dataclass
class _RenderState:
    final_text: str = ""
    streaming: bool = False
    streamed_any: bool = False
    streamed_visible: bool = False
    md: ui.StreamMarkdown | None = None
    # By call id: reads that run side by side are all announced before the first result.
    pending_tool_calls: dict[str, tuple[str, str, tuple[str, str]]] = field(default_factory=dict)
    run: _ToolRun | None = None
    failed: bool = False
    completed: bool = False
    # The answer goes into a file or to another program: what is drawn here is only the work.
    answer_apart: bool = False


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


def _extract_meta(first_line: str, summary: str) -> str:
    """Pull the 'metadata tail' off a tool result — '(203 lines)' from
    success, the error reason from failure — without repeating any path
    that's already shown in the tool_call summary."""
    if not first_line:
        return ""
    s = first_line
    if s.startswith("ERROR:"):
        s = s[len("ERROR:") :].lstrip()
    if summary and s.startswith(summary):
        return s[len(summary) :].lstrip()[:80]
    # Path may appear mid-message ("not found: /Users/.../foo"); drop it.
    if summary and summary in s:
        s = s.replace(summary, "").strip(" :")
    return s[:80]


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


def _print_tool_line(
    name: str,
    summary: str,
    meta: str,
    *,
    ok: bool,
    count: int,
    labels: tuple[str, str] | None = None,
) -> None:
    """Render a tool call as a single line. Successful runs of the same
    name update in place ('× N'); failures paint the whole line red."""
    name_label = ui.single_line(_tool_heading(name, labels, count))
    summary = ui.single_line(summary)
    meta = ui.single_line(meta)
    if ok:
        marker = "  → "
        line = (
            ui.color(marker, ui.DUSK)
            + ui.color(name_label, ui.DUSK)
            + (("  " + ui.color(summary, ui.MUTED)) if summary else "")
            + ((ui.color("  ✓ ", ui.OK) + ui.color(meta, ui.MUTED)) if meta else "")
        )
    else:
        bits = [name_label]
        if summary:
            bits.append(summary)
        if meta:
            bits.append(meta)
        line = ui.color("  × " + "  ".join(bits), ui.ERR)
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
        # The line isn't printed yet — defer until the result arrives so we
        # know if it should be suppressed (CACHED), collapsed into a run,
        # or painted red on failure.
        rs.pending_tool_calls[d.get("id", "")] = (
            d["name"],
            d["summary"],
            (d.get("label") or "", d.get("label_plural") or ""),
        )
    elif k == "tool_result":
        name = d.get("name") or ""
        result = d.get("result") or ""
        first_line = d.get("first_line") or ""
        ok = bool(d.get("ok", True))
        pending = rs.pending_tool_calls.pop(d.get("id", ""), None)
        if first_line.startswith("[CACHED"):
            return

        summary = ""
        labels = (d.get("label") or "", d.get("label_plural") or "")
        if pending is not None:
            _, summary, pending_labels = pending
            # The result carries the labels too, but the call event is where
            # they were first seen; prefer it so both halves agree.
            labels = pending_labels or labels

        if ok and d.get("undo"):
            # A line for each memory or skill. A second one took the place of the first, like
            # the second of two files that were read, so nobody saw what else had been kept.
            ui.tool_result(re.sub(r"^OK: | \[\w+\]", "", first_line) + "  (/memory undo)")
            rs.run = None
            return

        # Special case: write_file / edit_file keeps the diff-style line.
        if ok and name in ("write_file", "edit_file"):
            import re as _re_edit

            m = _re_edit.match(r"OK:\s+(\w+)\s+(.+?)\s+\+(\d+)\s+-(\d+)\s*$", result)
            if m:
                op, path, adds, dels = m.group(1), m.group(2), m.group(3), m.group(4)
                line = (
                    ui.color("  ✓ ", ui.OK)
                    + " "
                    + ui.color(op, ui.DUSK)
                    + " "
                    + ui.color(ui.sanitize(_short_path(path)), ui.SURFACE)
                    + "  "
                    + ui.color(f"+{adds}", ui.OK)
                    + " "
                    + ui.color(f"-{dels}", ui.ERR)
                )
                print(ui.truncate(line, ui.width()))
                rs.run = None
                return

        meta = _extract_meta(first_line, summary)
        if was_cut(result):
            # First, because the end of a line that is too long for the window is not shown.
            meta = "Ctrl-O shows all of it" + (f" · {meta}" if meta else "")
        short_summary = _short_path(summary)

        if ok and rs.run is not None and rs.run.name == name and ui.supports_cursor_control():
            # Continue an existing run — overwrite the line above instead
            # of printing a new one, so "read_file × 5" shows in place.
            rs.run.count += 1
            ui.sync_write("\r\033[1A\033[2K")
            _print_tool_line(name, short_summary, meta, ok=True, count=rs.run.count, labels=labels)
        else:
            rs.run = _ToolRun(name=name) if ok else None
            _print_tool_line(name, short_summary, meta, ok=ok, count=1, labels=labels)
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
        pending = rs.pending_tool_calls.pop(d.get("id", ""), None)
        if pending is not None:
            pname, psummary, plabels = pending
            _print_tool_line(pname, _short_path(psummary), "", ok=False, count=1, labels=plabels)
        ui.warn(f"permission denied: {d['name']} ({d['reason']})")
        rs.run = None
    elif k == "done":
        rs.completed = True
        from .fmt import fmt_reply_line

        if line := fmt_reply_line(d.get("stats") or {}):
            ui.meta(line)
        ending = d.get("ending")
        if ending:
            rs.failed = ending["how"] == "failed"
            ui.warn(ending["text"])
