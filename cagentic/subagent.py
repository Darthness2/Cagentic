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
from typing import TYPE_CHECKING, Any, Callable

from . import hang_up
from .permissions import NOBODY_TO_ASK, auto_deny_resolver, session_rules
from .state import AppState
from .steps import HELPER_DID, STOPPED

if TYPE_CHECKING:  # pragma: no cover
    from .engine import QueryEngine

logger = logging.getLogger(__name__)

_STEPS_TOLD = 20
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
        self._about: dict[str, str] = {}
        self._undone: set[int] = set()
        self._for_the_chat = False

    def note(self, kind: str, data: dict) -> None:
        if kind == "tool_call":
            self._about[str(data.get("id"))] = str(data.get("summary") or "")
        elif kind == "tool_denied":
            self._for_the_chat |= data.get("reason") == NOBODY_TO_ASK
        elif kind == "tool_result":
            step, outcome = str(data.get("step") or ""), str(data.get("outcome") or "")
            about = " ".join(self._about.pop(str(data.get("id")), "").split())
            what = f"{step} {about}".strip()
            if data.get("went") == "ok":
                what += f", {outcome}" if outcome else ""
            else:
                if data.get("went") == "unrun":
                    self._undone.add(len(self.steps))
                    what = f"Not done: {what[:1].lower()}{what[1:]}"
                what += f". {outcome.rstrip('.')}." if outcome else ""
            self.steps.append(what)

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

    client, name, spec, instead = _model_for(parent, model)
    sub_state = AppState(
        workspace=parent.state.workspace,
        home=parent.state.home,
        github_token=parent.state.github_token,
        default_repository=parent.state.default_repository,
        workspace_boundary=parent.state.workspace_boundary,
        yolo=parent.state.yolo,
        insecure_ssl=parent.state.insecure_ssl,
        # Without its spec the child took every model for one of Ollama's, and shortened what it
        # had read to fit a window that wasn't its own.
        active_model_spec=spec,
        tools_enabled=(
            parent.state.tools_enabled
            if name == parent.model
            else takes_tools(spec, parent.config or {})
        ),
        # Every restriction the parent is under has to come across too. This
        # used to copy `yolo` and nothing else, so the one permissive flag
        # propagated while `dry_run`, the deny rules, plan mode and the enabled
        # tool groups all silently reset to their permissive defaults — a
        # sub-agent forked from a `--dry-run` or plan-mode session could write
        # files, and a project `deny` rule did not apply inside one. dry_run in
        # particular is documented as a gate that yolo cannot open.
        dry_run=parent.state.dry_run,
        plan_mode=parent.state.plan_mode,
        approval_mode=parent.state.approval_mode,
        ask_all=parent.state.ask_all,
        permission_rules={
            **parent.state.permission_rules,
            # The narrow ones the person approved at a prompt ("git status …")
            # hold for a helper too: it has nobody to ask, so without them it is
            # refused what was already allowed.
            "allow": [
                *(parent.state.permission_rules.get("allow") or []),
                *session_rules(parent.state),
            ],
        },
        tool_groups=(
            set(tool_groups)
            if tool_groups
            else (None if parent.state.tool_groups is None else set(parent.state.tool_groups))
        ),
        tool_allowlist=parent.state.tool_allowlist,
        unattended=True,
        # Fresh permission cache — a black-box sub-agent must not inherit or
        # mutate the parent's approvals. Unlike the fields above this one is a
        # record of answers already given, not a restriction, so starting empty
        # is the conservative choice.
        permissions={},
    )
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
    )
    # A helper's transcript is mostly what it read, not what the user said.
    sub.learning = False
    sub.stop_asked = stop_asked

    if role:
        # Not onto the message itself: the prompt is written again when the helper changes
        # folder or its model turns out to have no tools, and the role was gone from then on.
        sub.system_suffix = "=== ROLE ===\n" + role
        sub.refresh_system_prompt()

    # Several helpers at once run on threads of their own, where Stop didn't reach them: the turn
    # went on until the last of them had finished everything it had to do.
    call = hang_up.current() or hang_up.turns.get(parent)
    if call is not None:
        hang_up.turns[sub] = call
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
    if failed or not final:
        # Without "ERROR:" it read as an answer, and the model told the person that all was well.
        if not failed and (call is not None and call.ended or stop_asked and stop_asked()):
            return f"ERROR: {STOPPED}"
        return f"ERROR: the helper ended without an answer: {failed or 'It said nothing.'}"
    answer = f"{final}\n\n[{cut}]" if cut else final
    return f"({instead})\n\n{answer}" if instead else answer
