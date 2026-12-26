"""Autonomous Agents (Coordinator).

The Coordinator drives long-lived teammates: when ticked, every teammate
with non-empty mailbox is processed by spawning a sub-agent with that
teammate's role + accumulated mail as the prompt. Replies land in the
teammate's transcript and (optionally) are surfaced as parent
notifications. With auto_claim=True, idle teammates also pick up
matching pending tasks from the TaskGraph and execute them.

Implemented as a synchronous tick — the parent calls Coordinator.tick()
or the model calls coordinator_tick() through a tool. Background mode is
just `BackgroundExecutor.submit_dream(prompt, run=tick_callable)`.
"""

from __future__ import annotations

import logging
import textwrap
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

from .subagent import Trace, fork_subagent
from .tasks import TaskGraph
from .teams import Teammate, TeamRegistry

if TYPE_CHECKING:  # pragma: no cover
    from .engine import QueryEngine

_log = logging.getLogger(__name__)

# Who is being asked right now. It was a mark in the teammate's file, and one that was at work when
# the app was closed was passed over for good.
_at_work: set[str] = set()
_REMEMBERED = 6  # messages of its own past that a teammate gets with a new one


@dataclass
class CoordResult:
    teammate: str
    inbox_count: int
    answer: str
    claimed_task_id: str | None = None
    did: str = ""  # step by step, as `Trace` tells it

    @property
    def failed(self) -> bool:
        return self.answer.startswith("ERROR: ")


def _claim_one_task(tasks: TaskGraph, tm: Teammate) -> str | None:
    """Find a pending task whose deps are all done and which is about one of the teammate's
    skills, if it has any. Mark active+parent."""

    def deps_done(task) -> bool:
        for dep_id in task.deps:
            dependency = tasks.get(dep_id)
            if dependency is None or dependency.status != "done":
                return False
        return True

    pending = [task for task in tasks.list(status="pending") if deps_done(task)]
    if tm.skills:
        skills_lc = [s.lower() for s in tm.skills]

        def fits(t) -> int:
            return sum(int(s in (t.title + " " + t.description).lower()) for s in skills_lc)

        pending = sorted(filter(fits, pending), key=fits, reverse=True)
    if not pending:
        return None
    pick = pending[0]
    tasks.update(pick.id, status="active", parent_id=tm.id)
    return pick.id


def tick(
    engine: "QueryEngine",
    *,
    team: str | None = None,
    auto_claim: bool = False,
    max_per_teammate: int = 1,
    say: Callable[[str], None] = lambda _: None,
    stop_asked: Callable[[], bool] | None = None,
) -> list[CoordResult]:
    """Have every teammate with mail answer it. *say* hears what they are at."""
    registry: TeamRegistry = engine.teams
    tasks = engine.task_graph
    results: list[CoordResult] = []

    max_per_teammate = max(1, int(max_per_teammate))
    for tm in registry.list_teammates(team):
        if stop_asked is not None and stop_asked():
            break
        if tm.id in _at_work:
            continue
        _at_work.add(tm.id)
        # One teammate's failure must not abort the whole tick — guard the
        # entire per-teammate flow and turn a raise into an error result.
        try:
            # Optionally claim a task to add to mailbox.
            claimed_id: str | None = None
            if auto_claim and not tm.mailbox:
                claimed_id = _claim_one_task(tasks, tm)
                if claimed_id:
                    t = tasks.get(claimed_id)
                    if t:
                        registry.deliver(
                            tm.team,
                            tm.id,
                            sender="coordinator",
                            kind="task",
                            content=f"[claimed task {t.id}]\n{t.title}\n\n{t.description}",
                        )
                        tm = registry.get_teammate(tm.team, tm.id) or tm

            if not tm.mailbox:
                continue

            mailbox = list(tm.mailbox[:max_per_teammate])
            trace = Trace()

            def follow(kind: str, data: dict, trace: Trace = trace, name: str = tm.name) -> None:
                before = trace.now
                trace.note(kind, data)
                if trace.now != before:
                    say(textwrap.shorten(f"{name}: {trace.now}", 100, placeholder="\u2026"))

            answer = fork_subagent(
                engine,
                _format_prompt(tm, mailbox),
                title=f"{tm.team}/{tm.name}",
                role=tm.role,
                on_event=follow,
                stop_asked=stop_asked,
            )
            result = CoordResult(
                teammate=f"{tm.team}/{tm.name}",
                inbox_count=len(mailbox),
                answer=answer,
                claimed_task_id=claimed_id,
                did=str(trace),
            )
            results.append(result)
            # Keep any mail that came in during the run, and what was not answered: it was gone
            # with the answer that never came. A claimed task says itself that it failed.
            if there := registry.get_teammate(tm.team, tm.id):
                if claimed_id or not result.failed:
                    there.mailbox = there.mailbox[len(mailbox) :]
                if not result.failed:
                    there.transcript.append(
                        {"ts": time.time(), "role": "outbound", "content": answer}
                    )
                there.busy = False
                registry.update_teammate(there)
            # If we claimed a task, mark it done (or failed if 'ERROR').
            if claimed_id and tasks.get(claimed_id):
                status = "failed" if result.failed else "done"
                tasks.update(claimed_id, status=status, result=answer[:2000])
        except Exception as e:
            _log.warning(
                "coordinator: teammate %s/%s failed: %s",
                tm.team,
                tm.name,
                e,
                exc_info=True,
            )
            results.append(
                CoordResult(
                    teammate=f"{tm.team}/{tm.name}",
                    inbox_count=len(tm.mailbox),
                    answer=f"ERROR: coordinator failed processing teammate: {type(e).__name__}: {e}",
                    claimed_task_id=None,
                )
            )
        finally:
            _at_work.discard(tm.id)

    return results


def _format_prompt(tm: Teammate, mailbox: list[dict]) -> str:
    head = f"You are {tm.name}, a teammate on team {tm.team}."
    if tm.role:
        head += f"\nRole: {tm.role}"
    if tm.skills:
        head += f"\nSkills: {', '.join(tm.skills)}"
    # It is told of nothing else that was ever said to it, and "and the second one?" meant nothing.
    waiting = {m.get("ts") for m in tm.mailbox}
    before = [entry for entry in tm.transcript if entry.get("ts") not in waiting][-_REMEMBERED:]
    if before:
        head += "\n\nWhat was said before:\n" + "\n\n".join(
            f"{'You' if entry.get('role') == 'outbound' else entry.get('from', '?')}: "
            + textwrap.shorten(str(entry.get("content") or ""), 1500, placeholder="\u2026")
            for entry in before
        )
    body = "\n\n".join(
        f"From {m.get('from', '?')} ({m.get('kind', 'msg')}):\n{m.get('content', '')}"
        for m in mailbox
    )
    return f"{head}\n\nIncoming:\n{body}\n\nRespond concisely and act if needed."
