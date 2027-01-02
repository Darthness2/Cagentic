"""Sub-agents (forkSubagent).

Forks a child QueryEngine with a FRESH messages[] but inherited state
(workspace, github_token, yolo, …). The child runs an isolated turn — its own
plan, tools, loop — and returns a single string answer to the parent, so the
parent's main conversation stays focused.

Three things it deliberately does NOT do any more:

* run silently. The child used to be a true black box: whatever it read, ran or
  wrote was invisible, and the only evidence was a paragraph of prose. `on_event`
  reports each tool call as it happens so the caller can show its work.
* share the parent's HTTP client. `requests.Session` is not thread-safe and the
  background executor already runs up to eight sub-agents at once, so the shared
  session was a real hazard before anything asked for fan-out. Each child now
  builds its own where it can.
* get the full toolset regardless. `tool_groups` narrows what the child is even
  offered — a researcher that only needs to read has no business holding
  `run_bash`, and a child that cannot write is safe to run in parallel.
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from . import hang_up
from .permissions import NOBODY_TO_ASK, auto_deny_resolver, runs_unasked, session_rules
from .state import AppState
from .steps import HELPER_DID, STOPPED

if TYPE_CHECKING:  # pragma: no cover
    from .engine import QueryEngine

logger = logging.getLogger(__name__)

_STEPS_TOLD = 20
# A chat may go on for a thousand steps, with somebody who can stop it. A helper that is lost was
# lost for hours, and a local model answers nobody else meanwhile.
MOST_STEPS = 50
# Said about its answer to the chat that sent it. The texts of the engine speak to a person, who
# can say "continue".
_ENDED = {
    "length": "The answer reached its length limit, and the rest is missing.",
    "cut": "The connection closed before the answer was finished.",
}
_TOO_LONG = (
    "The job was more than the model can read at once. Give it in smaller parts, or give the "
    "model a longer context length."
)


class Trace:
    """What a helper did, a line for each step, from its events.

    It says how each step ended. It used to name the calls alone, so a file that the helper was
    not allowed to write stood there as "Wrote file out.txt", and the chat went by that.
    """

    def __init__(self) -> None:
        self.steps: list[str] = []
        self.now = ""  # the step it is at, or the last one it took
        self._about: dict[str, str] = {}
        self._undone: set[int] = set()
        self._for_the_chat = False

    def note(self, kind: str, data: dict) -> None:
        if kind == "tool_call":
            self._about[str(data.get("id"))] = about = str(data.get("summary") or "")
            doing = str(data.get("doing") or "")
            self.now = f"{doing}: {about}" if about not in ("", ".") else doing
        elif kind == "tool_denied":
            self._for_the_chat |= data.get("reason") == NOBODY_TO_ASK
        elif kind == "tool_result":
            step, outcome = str(data.get("step") or ""), str(data.get("outcome") or "")
            about = " ".join(self._about.pop(str(data.get("id")), "").split())
            if about == ".":  # the folder it works in
                about = Path(str(data.get("ctx_root") or "")).name
            what = f"{step} {about}".strip()
            if data.get("went") == "ok" and not outcome[:1].isupper():
                what += f", {outcome}" if outcome else ""  # "Read notes.txt, 3 lines"
            else:
                if data.get("went") == "unrun":
                    self._undone.add(len(self.steps))
                    what = f"Not done: {what[:1].lower()}{what[1:]}"
                what += f". {outcome.rstrip('.')}." if outcome else ""
            self.steps.append(what)
            self.now = what

    def __str__(self) -> str:
        """For the chat that sent it, after the answer. Empty when it used no tools."""
        if not self.steps:
            return ""
        # Not more than a screen of them, and what was not done is among them in any case.
        order = sorted(range(len(self.steps)), key=lambda i: (i not in self._undone, i))
        lines = [self.steps[i] for i in sorted(order[:_STEPS_TOLD])]
        if left := len(self.steps) - len(lines):
            lines.append(f"\u2026 and {left} more step{'' if left == 1 else 's'}")
        if self._for_the_chat:
            lines.append(
                "[A helper can't ask the user for a yes, and you can: if a step that was not done "
                "is needed, take it yourself.]"
            )
        return "\n".join([HELPER_DID, *lines])


def parallel_safe_groups() -> frozenset[str]:
    """Groups in which *every* tool is safe to run concurrently.

    Computed rather than listed. The hand-written list said
    `{"files", "web", "mcp", "system"}`, and three of those four were wrong:
    `files` holds write_file/edit_file/replace_lines/set_workspace, `mcp` holds
    mcp_call (arbitrary side effects on any connected server) and mcp_restart,
    `system` holds config_set. That list gated parallel fan-out, so children
    that could write were being run concurrently against one tree — each with
    its own AppState, so each with a private file_versions map that could not
    see its siblings' writes.

    Deriving it from CONCURRENT_SAFE means a tool added to a group cannot
    quietly re-introduce that: the group simply stops qualifying.
    """
    from .permissions import CONCURRENT_SAFE
    from .tools import TOOL_GROUPS

    return frozenset(
        group
        for group, names in TOOL_GROUPS.items()
        if names and set(names).issubset(CONCURRENT_SAFE)
    )


def subagent_is_read_only(tool_groups) -> bool:
    """Whether children limited to these groups are safe to run at once."""
    if not tool_groups:
        return False
    return set(tool_groups).issubset(parallel_safe_groups())


def own_client(parent: "QueryEngine") -> Any:
    """The parent's client, for something that is asked beside it.

    Its own only when sharing would actually hurt: the cloud clients keep a
    single `requests.Session`, which is not thread-safe, and sub-agents already
    run concurrently through the background executor. Ollama posts per request
    and shares fine.

    Deliberately not "always build a fresh one". A caller that handed
    QueryEngine a particular client — a test, an embedder, a gateway actor —
    means it, and quietly substituting one built from config would ignore that.
    """
    if getattr(parent.client, "_session", None) is None:
        return _stoppable(parent.client)

    from .providers import build_client, parse_model

    spec = str(getattr(parent.state, "active_model_spec", None) or parent.model)
    try:
        return _stoppable(build_client(parent.config or {}, parse_model(spec)[0]))
    except Exception:
        # A missing key or an unknown provider is not worth failing the call
        # over — the parent's client already works, shared session and all.
        logger.debug("sub-agent could not build its own client for %r", spec, exc_info=True)
        return parent.client


def _stoppable(client: Any) -> Any:
    """*client* with a `chat` that ends when the call it is on is hung up. Ollama's doesn't, so
    there its streamed counterpart stands in."""
    from .ollama_client import OllamaClient, OllamaError

    def chat(model, messages, tools=None, options=None, think=None) -> dict:
        for kind, data in stream(model, messages, tools, options, think):
            if kind == "done" and not data.get("truncated"):
                return data["message"]
        raise OllamaError("Ollama closed the connection before it had answered.")

    if getattr(client, "_session", None) is not None:
        hang_up.listen(client._session)
    elif isinstance(client, OllamaClient):
        stream = client.chat_stream_assembled
        client = copy.copy(client)
        setattr(client, "chat", chat)
    return client


def _model_for(parent: "QueryEngine", wanted: str | None) -> tuple[Any, str, str, str]:
    """A helper's client, its model's name and spec, and why that isn't the *wanted* one.

    It is the model that asks for another, often one it has made up, and nobody is asked about
    it. So it only gets one that makes no difference to the person: nobody reads the chat who
    doesn't read it already, and nothing is loaded, which could push out the model in use.
    """
    from .local_models import in_memory
    from .providers import build_client, parse_model, sent_to

    own = str(getattr(parent.state, "active_model_spec", None) or parent.model)
    provider, name = parse_model(str(wanted or "").strip())
    if name == wanted:  # it says nothing about the provider, so this chat's is meant
        provider = parse_model(own)[0]
    if not name or (provider, name) == parse_model(own):
        return own_client(parent), parent.model, own, ""
    spec = f"{provider}:{name}"
    if sent_to(spec) not in ("", sent_to(own)):
        why = "this chat isn't sent to anybody else"
    else:
        try:
            client = _stoppable(build_client(parent.config or {}, provider))
            if in_memory(client, name):
                return client, name, spec, ""
            why = "it isn't in memory"
        except Exception as exc:
            why = str(exc).splitlines()[0]
    return own_client(parent), parent.model, own, f"{wanted} wasn't used: {why}. This is {own}."


# Nobody is there to answer a question or to look at a plan or a chart. The task list and the
# memory are the chat's own, and nobody would read what a command prints after the helper has
# ended. One that sends helpers itself never comes to an end.
_NOT_FOR_A_HELPER = frozenset(
    {
        "bash_async",
        "config_get",
        "config_set",
        "deep_research",
        "skill_save",
        "sleep",
        "tool_search",
        "use_tool",
    }
)
_GROUPS_NOT_FOR_A_HELPER = frozenset(
    {"interaction", "planning", "tasks", "teams", "subagent", "memory", "widgets", "images"}
)


def _rules(chat: AppState, wanted: set[str] | None) -> dict[str, Any]:
    """What a helper of this *chat* may do: what the chat may without asking, and never more.

    `yolo` was once the only one of these that was copied, so a helper of a `--dry-run` or a
    plan-mode chat could write files, and a project's deny rule did not hold inside one. Later a
    helper that was given `tools=["web"]` had the web also where the person had switched it off,
    and one of a chat that acts without asking ran the commands they had said never to.
    """
    from .tools import TOOL_GROUPS, active_groups

    groups = active_groups(chat.tool_groups) - _GROUPS_NOT_FOR_A_HELPER
    if chat.mcp is None or not getattr(chat.mcp, "names", lambda: True)():
        groups.discard("mcp")  # no server is set up, so there is nothing these could list
    if wanted is not None:
        groups &= wanted
    helper = AppState(
        workspace=chat.workspace,
        home=chat.home,
        tool_groups=groups,
        tool_allowlist=chat.tool_allowlist,
        yolo=chat.yolo,
        # Documented as a gate that yolo cannot open.
        dry_run=chat.dry_run,
        plan_mode=chat.plan_mode,
        approval_mode=chat.approval_mode,
        ask_all=chat.ask_all,
        permission_rules={
            **chat.permission_rules,
            # The narrow ones the person approved at a prompt ("git status \u2026")
            # hold for a helper too: it has nobody to ask, so without them it is
            # refused what was already allowed.
            "allow": [*(chat.permission_rules.get("allow") or []), *session_rules(chat)],
        },
        # A yes that was given in the chat ("always allow any command") was given with the person
        # looking on, so it isn't handed on. A never is.
        permissions={name: said for name, said in chat.permissions.items() if said == "never"},
    )
    helper.tool_allowlist = frozenset(
        name
        for group in groups
        for name in TOOL_GROUPS[group]
        if name not in _NOT_FOR_A_HELPER and runs_unasked(name, helper)
    )
    return {name: getattr(helper, name) for name in _RULES}


_RULES = (
    "tool_groups",
    "tool_allowlist",
    "yolo",
    "dry_run",
    "plan_mode",
    "approval_mode",
    "ask_all",
    "permission_rules",
    "permissions",
)


def why_no_helper(chat: AppState, wanted: set[str] | None) -> str:
    """Why a helper of this *chat* could do nothing at all, or "". It could still write, so a
    small model made its report up."""
    if _rules(chat, wanted)["tool_allowlist"]:
        return ""
    if chat.ask_all:
        return (
            "the user wants to be asked about every step, and a helper can't ask. Do this "
            "yourself, step by step."
        )
    return (
        "a helper can't use any of these tools: they are switched off, or the user has to approve "
        "each call, and a helper can't ask. Do this yourself."
    )


def fork_subagent(
    parent: "QueryEngine",
    prompt: str,
    *,
    model: str | None = None,
    title: str = "subagent",
    role: str | None = None,
    tool_groups: set[str] | None = None,
    on_event: "Callable[[str, dict], None] | None" = None,
    stop_asked: "Callable[[], bool] | None" = None,
) -> str:
    """Run a sub-agent and return its final answer, or "ERROR: " and why there is none.

    `role` (optional) is appended to the system prompt — used by the team
    coordinator to give each teammate a persistent persona without
    rewriting the engine's system-prompt builder.

    `tool_groups` narrows what the child is offered; None inherits the parent's.
    `on_event` is called with (kind, data) for each of the child's events, so a
    caller can render what it is doing instead of waiting on a silent string.
    `stop_asked` says when the caller's own turn was stopped. Only for one that is waited for: a
    child in the background is meant to outlive the turn that started it.
    """
    from .engine import QueryEngine  # local import — avoids circular at module load
    from .providers import takes_tools
    from .tools import MAX_EDIT_HISTORY

    client, name, spec, instead = _model_for(parent, model)
    sub_state = AppState(
        workspace=parent.state.workspace,
        home=parent.state.home,
        github_token=parent.state.github_token,
        default_repository=parent.state.default_repository,
        workspace_boundary=parent.state.workspace_boundary,
        insecure_ssl=parent.state.insecure_ssl,
        # Without its spec the child took every model for one of Ollama's, and shortened what it
        # had read to fit a window that wasn't its own.
        active_model_spec=spec,
        tools_enabled=(
            parent.state.tools_enabled
            if name == parent.model
            else takes_tools(spec, parent.config or {})
        ),
        unattended=True,
        user_name=parent.state.user_name,
        effort=parent.state.effort,
        # What the chat is connected to. A helper started every MCP server a second time, and
        # found the port of the Chrome extension taken.
        mcp=parent.state.mcp,
        browser=parent.state.browser,
        # The number its one turn gets: /rewind takes back what it changed with the chat's own turn.
        turn_index=parent.state.turn_index - 1,
    )
    sub_state.update(**_rules(parent.state, tool_groups))
    sub = QueryEngine(
        client=client,
        state=sub_state,
        model=name,
        temperature=parent.temperature,
        config=parent.config,
        # Non-interactive: a sub-agent runs headless, so it must never block on
        # a terminal y/n prompt. Read-only tools are still allowed by the
        # permission gate; everything mutating is auto-denied. (If the parent
        # is in yolo mode, sub_state.yolo carries that through and approves.)
        permission_resolver=auto_deny_resolver,
        stream=False,
        sent_from=list(getattr(parent, "messages", None) or []),
    )
    # A helper's transcript is mostly what it read, not what the user said.
    sub.learning = False
    sub.stop_asked = stop_asked
    sub.most_steps = MOST_STEPS

    # Not onto the message itself: the prompt is written again when the helper changes
    # folder or its model turns out to have no tools, and the role was gone from then on.
    sub.system_suffix = "=== ROLE ===\n" + role if role else ""
    sub.project_system_prompt = getattr(parent, "project_system_prompt", "")
    sub.project_context = getattr(parent, "project_context", "")
    if sub.system_suffix or sub.project_system_prompt or sub.project_context:
        sub.refresh_system_prompt()

    # Several helpers at once run on threads of their own, where Stop didn't reach them: the turn
    # went on until the last of them had finished everything it had to do.
    call = hang_up.current() or hang_up.turns.get(parent)
    if call is not None:
        hang_up.turns[sub] = call

    def follow(_whose: AppState, changed: str, _value: Any) -> None:
        # "Act without asking" switched off, or Web, also stops what is under way. In the app this
        # hears of the other chats too, and what they changed there is their own.
        if changed in _RULES:
            sub_state.update(**_rules(parent.state, tool_groups))

    unfollow = parent.state.subscribe(follow)
    final = failed = cut = ""
    try:
        with hang_up.on(call):
            for ev in sub.submit_message(prompt):
                if on_event is not None:
                    try:
                        on_event(ev.kind, ev.data)
                    except Exception:
                        # Reporting progress must never be what kills the child.
                        logger.debug("sub-agent '%s' on_event raised", title, exc_info=True)
                if ev.kind in ("assistant", "done"):
                    final = ev.data.get("text") or final
                if ev.kind == "error":
                    too_long = ev.data.get("code") == "too_long"
                    failed = _TOO_LONG if too_long else str(ev.data.get("text") or "")
                elif ending := ev.kind == "done" and ev.data.get("ending"):
                    cut = _ENDED.get(ending["how"], "")
                    failed = "" if cut else ending["text"]
    except Exception as e:
        # A raised provider/engine exception must not crash the parent turn —
        # the caller only handles a returned string.
        logger.warning("sub-agent '%s' crashed", title, exc_info=True)
        failed = f"{type(e).__name__}: {e}"
    finally:
        unfollow()
        parent.count_helper(sub)
        if sub_state.edit_history:
            # /undo and /rewind knew nothing of the files a helper had changed.
            edits = [*parent.state.edit_history, *sub_state.edit_history]
            parent.state.update(edit_history=edits[-MAX_EDIT_HISTORY:])
    if failed or not final:
        # Without "ERROR:" it read as an answer, and the model told the person that all was well.
        if not failed and (call is not None and call.ended or stop_asked and stop_asked()):
            return f"ERROR: {STOPPED}"
        return f"ERROR: the helper ended without an answer: {failed or 'It said nothing.'}"
    answer = f"{final}\n\n[{cut}]" if cut else final
    return f"({instead})\n\n{answer}" if instead else answer
