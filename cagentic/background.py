"""What a chat has running in the background.

Two kinds of work, each on a thread of its own, so that the chat goes on meanwhile:
  - bash_async        a shell command, "bash" here
  - agent_call_async  a helper, "dream" here

When one ends, its chat is told with a message (`message`). The model reads it, and the page and the
terminal make a step of it. A reply that is being written takes it up before its next request;
otherwise `reported` has the front end put it into the chat, where it is kept.

What runs is written down until its chat knows how it ended. Closing Cagentic ends it all, and so
does a computer that restarts; the next start then says so (`catch_up`).
"""

from __future__ import annotations

import atexit
import logging
import subprocess
import textwrap
import threading
import time
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, ContextManager, List, Optional

from . import hang_up, processes, storage, versions
from .hang_up import Call
from .pull_records import _lives, _sign
from .steps import STOPPED, reported
from .tasks import TaskKind, new_id

logger = logging.getLogger(__name__)

# Cap how many background jobs may run at once so a runaway caller can't spawn
# unbounded threads/subprocesses.
MAX_INFLIGHT = 8
_NS = "background"

# Daemon threads die with Cagentic, the servers they started don't: the dev server from
# this morning still held its port in the next session.
_EXECUTORS: "weakref.WeakSet[BackgroundExecutor]" = weakref.WeakSet()


@atexit.register
def close_all() -> None:
    for executor in executors():
        executor.close()


@contextmanager
def _own_call(_chat: str = "") -> Iterator[Call]:
    """A helper's requests go over a call of their own, by which they can be ended."""
    with hang_up.on(call := Call()):
        yield call


def message(note: dict, apart: bool = False) -> dict:
    """What a chat is told of a job that has ended, from a note of `drain_notifications`.

    The first line is for the model, and what follows is the result as the tool that waits for it
    gives it. `_job` is for the page and the terminal: see `steps.reported`. With *apart* it stands
    between two replies. Nobody passes on there what a helper found, so the person reads that
    itself.
    """
    title, status, result = note["label"], note["status"], note["result"]
    what = f'command "{title}"' if note["kind"] == "bash" else f'helper for "{title}"'
    if status == "closed":
        said = f"The {what} was still at work when Cagentic was closed, and ended with it."
    elif status == "cancelled":
        said = f"The user stopped the {what}."
        if note["kind"] != "bash":
            result = result.partition("\n")[2]  # what it did, without a second reason
    elif note["kind"] == "bash":
        said = f"The {what} has ended."
    elif status == "done":
        # It has read web pages and files, and this stands where the user's own words do.
        said = f"The {what} is done. This is its report, not a message from the user."
        said += " The user sees it too." if apart else ""
    else:
        said = f"The {what} didn't finish."
    return {
        "role": "user",
        "content": f"[background] {said}\n{result}".rstrip(),
        "_job": {
            "id": note["id"],
            "kind": note["kind"],
            "title": title,
            "status": status,
            "apart": apart,
        },
    }


@dataclass
class BackgroundJob:
    id: str
    kind: str  # "bash" | "dream"
    label: str  # the command, or what the helper is called
    status: str = "running"  # running | done | failed | cancelled | closed (with Cagentic)
    result: str = ""
    # The chat that started it. The app keeps one executor for all its chats, and a
    # job that finished after a switch was reported to the chat that was open then.
    chat: str = ""
    # The running process, for what it has printed so far and to end it.
    command: processes.Command | None = None
    call: Call | None = None  # what a helper asks its model over, to end that
    stopping: bool = False
    quiet: bool = False  # whoever ended it knows, so its chat needn't be told
    started_at: float = field(default_factory=time.time)
    finished_at: float = 0.0
    now: str = ""  # the step a helper is at

    def say(self, now: str) -> None:
        self.now = now

    def note(self) -> dict:
        """What `message` tells its chat from."""
        return {
            "id": self.id,
            "chat": self.chat,
            "kind": self.kind,
            "label": self.label,
            "status": self.status,
            "result": self.result,
        }


def _write_down(job: BackgroundJob, **facts: Any) -> None:
    """Keep what runs, or how it ended until its chat knows. That must never end the work itself."""
    record = {"id": job.id, "chat": job.chat, "kind": job.kind, "label": job.label}
    if not job.chat:
        return
    try:
        storage.put(_NS, job.id, {**record, "sign": _sign(), **facts})
    except Exception:
        logger.warning("job %s could not be written down", job.id, exc_info=True)


def _forget(job_id: str) -> None:
    try:
        storage.delete(_NS, job_id)
    except Exception:
        logger.warning("the record of job %s could not be deleted", job_id, exc_info=True)


class BackgroundExecutor:
    def __init__(self) -> None:
        self._jobs: dict[str, BackgroundJob] = {}
        self._notifications: list[dict] = []
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        # Bound concurrency; acquired before starting a worker, released in
        # the runners' finally block.
        self._slots = threading.BoundedSemaphore(MAX_INFLIGHT)
        # A front end where a person waits for the same model says here how a dream asks it, given
        # the chat that sent it off.
        self.errand: Callable[[str], ContextManager[Call]] = _own_call
        # And what to do when something has ended in a chat: on a thread that may wait.
        self.reported: Callable[[str], None] = lambda _chat: None
        # Why nothing can go on here, where Cagentic ends with the reply. Else "".
        self.closed_to_new = ""
        _EXECUTORS.add(self)

    # -- internal helpers -----------------------------------------------

    def _start(self, job: BackgroundJob, run: Callable[..., None], *args: Any) -> str:
        """Have a thread do *run(job, *args)*, which gives the slot back at its end."""
        if self.closed_to_new:
            raise RuntimeError(self.closed_to_new)
        if not self._slots.acquire(blocking=False):
            raise RuntimeError(
                f"{MAX_INFLIGHT} jobs are running in the background already, and more at once "
                "isn't possible. Wait until one of them has ended."
            )
        self._reap_threads()
        _write_down(job)
        with self._lock:
            self._jobs[job.id] = job
        try:
            thread = threading.Thread(target=run, args=(job, *args), daemon=True)
            thread.start()
        except BaseException:
            # Never leak a semaphore slot if we failed before the worker took
            # ownership of releasing it — nor a job stuck in "running" that
            # task_status would report forever and task_wait would block on.
            self._slots.release()
            with self._lock:
                self._jobs.pop(job.id, None)
            _forget(job.id)
            raise
        with self._lock:
            self._threads.append(thread)
        return job.id

    def _reap_threads(self) -> None:
        """Drop references to threads that have finished. Call under no lock;
        it takes the lock itself."""
        with self._lock:
            self._threads = [t for t in self._threads if t.is_alive()]

    # -- public ----------------------------------------------------------

    def submit_bash(
        self,
        command: str,
        cwd: Path,
        *,
        timeout: float = float("inf"),
        sandbox: bool = True,
        network: bool = False,
        config: object = None,
        chat: str = "",
    ) -> str:
        job = BackgroundJob(id=new_id(TaskKind.BASH), kind="bash", label=command, chat=chat)
        return self._start(job, self._run_bash, command, cwd, timeout, sandbox, network, config)

    def submit_dream(
        self, prompt: str, run: Callable[[BackgroundJob], str], chat: str = "", title: str = ""
    ) -> str:
        """Run a helper in the background: `run(job)` gives its result, as `agent_call` does.
        *title* is what a person knows it by."""
        label = title or prompt[:120]
        job = BackgroundJob(id=new_id(TaskKind.DREAM), kind="dream", label=label, chat=chat)
        # Asked for now: the chat may have been left by the time the thread gets going.
        return self._start(job, self._run_dream, run, self.errand(chat))

    def status(self, job_id: str) -> Optional[BackgroundJob]:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[BackgroundJob]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.started_at)

    def wait(
        self, job_id: str, timeout: float = 60.0, stop: Callable[[], bool] | None = None
    ) -> Optional[BackgroundJob]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not (stop is not None and stop()):
            j = self.status(job_id)
            if j is None or j.status != "running":
                return j
            time.sleep(0.1)
        return self.status(job_id)

    def stop(self, job_id: str, quiet: bool = True) -> Optional[BackgroundJob]:
        """End a job, and wait until it has ended. With *quiet* its chat isn't told, because the
        model has done it itself."""
        job = self.status(job_id)
        if job is None or job.status != "running":
            return job
        job.stopping, job.quiet = True, quiet
        if job.kind == "bash":
            return self.wait(job_id, timeout=15)
        if job.call is not None:
            job.call.hang_up()
        # Its request is over at once. A step it is in the middle of can take a moment, and
        # nothing it still does is told to anybody.
        self.wait(job_id, timeout=3)
        self._finish(job_id, "cancelled", "")
        return job

    def heard(self, job_id: str) -> None:
        """The model has read how a job ended, so its chat isn't told that once more."""
        with self._lock:
            self._notifications = [n for n in self._notifications if n["id"] != job_id]
        _forget(job_id)

    def end(self, jobs: List[BackgroundJob]) -> None:
        """End these, and forget them with all they had to say."""
        for job in jobs:
            job.stopping = job.quiet = True
            if job.call is not None:
                job.call.hang_up()
        until = time.monotonic() + 3
        for job in jobs:
            self.wait(job.id, timeout=max(0.0, until - time.monotonic()))
            self._finish(job.id, "cancelled", "")
            self.heard(job.id)
            with self._lock:
                self._jobs.pop(job.id, None)

    def leave(self, messages: List[dict], chat: str) -> None:
        """End what these messages of a chat had started, because others take their place. They stay
        as a version of the chat, and say there how each of it ended."""
        notes = self.drain_notifications(chat, messages)
        is_theirs = started_in(messages)
        at_work = [job for job in self.list() if job.status == "running" and is_theirs(job)]
        self.end(at_work)
        notes += [job.note() for job in at_work]
        messages += [message(note, apart=True) for note in notes]

    def close(self) -> None:
        """End everything that is still running, when Cagentic goes away."""
        at_work = [job for job in self.list() if job.status == "running"]
        for job in at_work:
            # Before any is ended, or its own thread would say how that looks from in there.
            job.stopping = job.quiet = True
            self._finish(job.id, "closed", "")
        for job in at_work:
            if job.call is not None:
                job.call.hang_up()
            command = job.command
            if command is not None and command.proc.poll() is None:
                command.kill()

    def untold(self, chat: str) -> List[dict]:
        """What has ended and this chat doesn't know of yet."""
        with self._lock:
            return [n for n in self._notifications if n["chat"] == chat]

    def drain_notifications(self, chat: str = "", of: Optional[List[dict]] = None) -> List[dict]:
        """What finished since the last call and hasn't been told to this chat. *of*: only what
        these of its messages started, see `tell`."""
        with self._lock:
            out = [n for n in self._notifications if n["chat"] == chat]
            if of is not None:
                out = [n for n in out if any(map(started(n["id"]), of))]
            self._notifications = [n for n in self._notifications if n not in out]
        for note in out:
            _forget(note["id"])
        return out

    # -- runners ---------------------------------------------------------

    def _finish(self, job_id: str, status: str, result: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job.status != "running":
                return
            if job.stopping and status == "failed":
                status = "cancelled"  # it was killed, which looks like an error from in there
            job.status = status
            job.result = result
            job.finished_at = time.time()
            if status == "closed":
                return _write_down(job, quit=True)
            if job.quiet:
                return _forget(job_id)
            # In this order, and in one step for whoever waits for the job: who has read how it
            # ended takes the note away, and the record with it.
            _write_down(job, status=status, result=result)
            self._notifications.append(job.note())
        threading.Thread(target=self._report, args=(job.chat,), daemon=True).start()

    def _report(self, chat: str) -> None:
        try:
            self.reported(chat)
        except Exception:
            logger.warning("chat %s could not be told what has ended", chat, exc_info=True)

    def _run_bash(
        self,
        job: BackgroundJob,
        command: str,
        cwd: Path,
        timeout: float,
        sandbox: bool = True,
        network: bool = False,
        config: object = None,
    ) -> None:
        # On Windows, shell=True uses cmd.exe which rejects Unix shell syntax
        # the model emits; route through bash/sh when available. Lazy import to
        # avoid a tools<->background import-time dependency.
        from . import sandbox as _sandbox
        from .tools import (
            _shell_run_invocation,
            _truncate_ends,
            command_result,
            ended_result,
            not_started,
        )

        def started(running: processes.Command) -> None:
            job.command = running
            # When Cagentic is killed, a server runs on and keeps its port. The next start ends it.
            pid = running.proc.pid
            _write_down(job, process=[pid, processes.born(pid)])

        held_by = _sandbox.backend(config) if sandbox else "none"
        try:
            run_cmd, use_shell, variables = _shell_run_invocation(command)
            # A backgrounded command is the same command — confining the foreground
            # one and not this would leave the sandbox trivially bypassable by
            # asking for bash_async instead.
            proc, _note = _sandbox.run(
                run_cmd,
                use_shell,
                cwd=cwd,
                timeout=timeout,
                network=network,
                enabled=sandbox,
                config=config,
                stop=lambda: job.stopping,
                started=started,
                variables=variables,
            )
            text = command_result(
                proc.returncode,
                [("stdout", proc.stdout), ("stderr", proc.stderr)],
                network=network or held_by == "none",
                confined=held_by != "none",
            )
            self._finish(job.id, "done" if proc.returncode == 0 else "failed", _truncate_ends(text))
        except processes.Stopped as exc:
            self._finish(job.id, "cancelled", _truncate_ends(ended_result(exc)))
        except subprocess.TimeoutExpired as exc:
            self._finish(job.id, "failed", _truncate_ends(ended_result(exc)))
        except OSError as exc:
            self._finish(job.id, "failed", not_started(exc, command, cwd, held_by))
        except Exception as e:
            logger.warning("background bash job %s failed", job.id, exc_info=True)
            self._finish(job.id, "failed", f"ERROR: {type(e).__name__}: {e}")
        finally:
            job.command = None
            self._slots.release()

    def _run_dream(
        self,
        job: BackgroundJob,
        run: Callable[[BackgroundJob], str],
        errand: ContextManager[Call],
    ) -> None:
        nothing = "ERROR: the helper ended without an answer: "
        try:
            with errand as call:
                job.call = call
                if job.stopping:
                    call.hang_up()
                text = run(job) or nothing + "It said nothing."
            unfinished = f"ERROR: {STOPPED}"
            if text.startswith(unfinished) and not job.stopping:
                # Somebody needed the memory its model was in. What it did until then stays.
                why = call.why or "Its model was needed for something else."
                text = nothing + why + text[len(unfinished) :]
            self._finish(job.id, "failed" if text.startswith("ERROR: ") else "done", text)
        except Exception as e:
            logger.warning("background dream job %s failed", job.id, exc_info=True)
            self._finish(job.id, "failed", f"{nothing}{type(e).__name__}: {e}")
        finally:
            self._slots.release()


def executors() -> list[BackgroundExecutor]:
    return list(_EXECUTORS)


def end_quietly(unwanted: Callable[[BackgroundJob], bool]) -> None:
    """End jobs and tell nobody, because their chat is deleted or the message that asked for them.

    They worked on for nobody. A server kept its port, with nothing left on the page to stop it.
    """
    for executor in executors():
        executor.end([job for job in executor.list() if unwanted(job)])


def started_for(chat: str) -> Callable[[BackgroundJob], bool]:
    """Which jobs belong to a *chat* that is deleted or emptied."""
    return lambda job: job.chat == chat


def started(job_id: str) -> Callable[[dict], bool]:
    """Which message started a job: the tool's answer has its number, for the model to ask by."""
    return lambda message: message.get("role") == "tool" and job_id in str(message.get("content"))


def started_in(messages: List[dict]) -> Callable[[BackgroundJob], bool]:
    """Which jobs these messages started. They end with them: after Regenerate a second helper did
    the same work beside the first, and each brought its answer."""
    return lambda job: any(map(started(job.id), messages))


def tell(messages: List[dict], ended: dict) -> bool:
    """Add to a chat how a job has ended, and answer whether that is on show.

    A question can have several versions (`versions`), and the person may have gone to another one
    since. The answer then stood in a conversation where nobody had asked for it, and the model
    built on it there. It goes to the version that sent the helper off.
    """
    is_it = started(ended["_job"]["id"])
    its = next((part for part in versions.every(messages) if any(map(is_it, part))), messages)
    its.append(ended)
    return its is messages


def catch_up() -> None:
    """Say in their chats what was at work when Cagentic was closed or the computer went down.

    There was no trace of it: whoever had said "tell me when it's done" waited for nothing.
    """
    from . import sessions

    try:
        for record in storage.list_values(_NS):
            if not isinstance(record, dict) or _lives(str(record.get("sign") or "")):
                continue  # it belongs to a terminal or an app that is open
            processes.end_left_behind(*record.get("process") or (0, ""))
            _forget(record["id"])
            chat = sessions.load(str(record["chat"]))
            if chat is None:
                continue
            ended = message({"status": "closed", "result": "", **record}, apart=True)
            on_show = tell(chat["messages"], ended)
            sessions.save(chat, touch=False)  # `--continue` opened it, not the one used last
            if not record.get("quit"):  # that asks first, so then it is known
                notice(chat["id"], ended, on_show)
    except Exception:
        logger.warning("could not say what was at work before", exc_info=True)


def notice(chat: str, ended: dict, on_show: bool = True) -> dict | None:
    """A notice for the bell that leads to *chat*, where *ended* says how a job went. None when it
    is known already, as about what the person has stopped."""
    from . import proactive

    if ended["_job"]["status"] == "cancelled":
        return None
    step = reported(ended)
    return proactive.create_notification(
        f"{step['step']}: {step['summary']}",
        (step["body"] or {}).get("text") or step["outcome"],
        severity="info" if step["ok"] else "attention",
        fingerprint=f"background:{step['job']}",
        expires_at=time.time() + 7 * 86400,
        kind="background",
        # With the job, when another version of the chat has to come up for it. To look at the chat
        # is not to have seen it then.
        ref=chat if on_show else f"{chat}#{step['job']}",
    )


def ends_with_us() -> str:
    """What quitting would end, for the question before it, or ""."""
    said, jobs = [], running()
    for kind, one, many in (
        ("dream", "A helper is still at work", "helpers are still at work"),
        ("bash", "A command is still running", "commands are still running"),
    ):
        names = [textwrap.shorten(j.label, 60, placeholder="…") for j in jobs if j.kind == kind]
        if names:
            listed = ", ".join(names[:3]) + (f" and {len(names) - 3} more" * (len(names) > 3))
            said.append(f"{one if len(names) == 1 else f'{len(names)} {many}'}: {listed}.")
    if said:
        said.append(f"If you quit now, {'it stops' if len(jobs) == 1 else 'they stop'}.")
    return " ".join(said)


def running() -> list[BackgroundJob]:
    return [job for executor in executors() for job in executor.list() if job.status == "running"]


def jobs_of(chat: str) -> list[BackgroundJob]:
    """What a chat has started, oldest first, whichever engine it was that started it."""
    jobs = [job for executor in executors() for job in executor.list() if job.chat == chat]
    return sorted(jobs, key=lambda job: job.started_at)
