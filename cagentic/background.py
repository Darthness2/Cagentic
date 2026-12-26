"""What a chat has running in the background.

Two kinds of work, each on a thread of its own, so that the chat goes on meanwhile:
  - bash_async        a shell command, "bash" here
  - agent_call_async  a helper, "dream" here

When one ends, its chat is told with a message (`message`). The model reads it, and the page and the
terminal make a step of it. A reply that is being written takes it up before its next request;
otherwise `reported` has the front end put it into the chat, where it is kept.
"""

from __future__ import annotations

import atexit
import logging
import subprocess
import threading
import time
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, ContextManager, List, Optional

from . import hang_up, processes
from .hang_up import Call
from .steps import STOPPED
from .tasks import TaskGraph, TaskKind, new_id

logger = logging.getLogger(__name__)

# Cap how many background jobs may run at once so a runaway caller can't spawn
# unbounded threads/subprocesses.
MAX_INFLIGHT = 8


# Daemon threads die with Cagentic, the servers they started don't: the dev server from
# this morning still held its port in the next session.
_EXECUTORS: "weakref.WeakSet[BackgroundExecutor]" = weakref.WeakSet()


@atexit.register
def _close_all() -> None:
    for executor in list(_EXECUTORS):
        executor.close()


@contextmanager
def _own_call() -> Iterator[Call]:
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
    if status == "cancelled":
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


def executors() -> "list[BackgroundExecutor]":
    return list(_EXECUTORS)


def jobs_of(chat: str) -> "list[BackgroundJob]":
    """What a chat has started, oldest first, whichever engine it was that started it."""
    jobs = [job for executor in executors() for job in executor.list() if job.chat == chat]
    return sorted(jobs, key=lambda job: job.started_at)


@dataclass
class BackgroundJob:
    id: str
    kind: str  # "bash" | "dream"
    label: str  # the command, or what the helper is called
    status: str = "running"  # running | done | failed | cancelled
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
    # The concrete TaskGraph task id this job maps to (if any). Matching the
    # task to update by id avoids the bug where two jobs sharing a command
    # collided on `description == label`.
    task_id: str | None = None


class BackgroundExecutor:
    def __init__(self, tasks: TaskGraph | None = None) -> None:
        self.tasks = tasks
        self._jobs: dict[str, BackgroundJob] = {}
        self._notifications: list[dict] = []
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        # Bound concurrency; acquired before starting a worker, released in
        # the runners' finally block.
        self._slots = threading.BoundedSemaphore(MAX_INFLIGHT)
        # A front end where a person waits for the same model says here how a dream asks it.
        self.errand: Callable[[], ContextManager[Call]] = _own_call
        # And what to do when something has ended in a chat: on a thread that may wait.
        self.reported: Callable[[str], None] = lambda _chat: None
        _EXECUTORS.add(self)

    # -- internal helpers -----------------------------------------------

    def _take_slot(self) -> None:
        if not self._slots.acquire(blocking=False):
            raise RuntimeError(
                f"{MAX_INFLIGHT} jobs are running in the background already, and more at once "
                "isn't possible. Wait until one of them has ended."
            )
        self._reap_threads()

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
        self._take_slot()
        job_id = new_id(TaskKind.BASH)
        job = BackgroundJob(id=job_id, kind="bash", label=command, chat=chat)
        try:
            if self.tasks is not None:
                task = self.tasks.create(
                    title=f"bash: {command[:60]}",
                    kind=TaskKind.BASH,
                    description=command,
                    worktree=str(cwd),
                )
                self.tasks.update(task.id, status="active")
                job.task_id = task.id
            with self._lock:
                self._jobs[job_id] = job
            t = threading.Thread(
                target=self._run_bash,
                args=(job, command, cwd, timeout, sandbox, network, config),
                daemon=True,
            )
            t.start()
        except BaseException:
            # Never leak a semaphore slot if we failed before the worker took
            # ownership of releasing it — nor a job stuck in "running" that
            # task_status would report forever and task_wait would block on.
            self._slots.release()
            with self._lock:
                self._jobs.pop(job_id, None)
            raise
        with self._lock:
            self._threads.append(t)
        return job_id

    def submit_dream(
        self, prompt: str, run: Callable[[str], str], chat: str = "", title: str = ""
    ) -> str:
        """Run a helper in the background: `run(prompt)` gives its result, as `agent_call` does.
        *title* is what a person knows it by."""
        self._take_slot()
        job_id = new_id(TaskKind.DREAM)
        job = BackgroundJob(id=job_id, kind="dream", label=title or prompt[:120], chat=chat)
        try:
            with self._lock:
                self._jobs[job_id] = job
            t = threading.Thread(target=self._run_dream, args=(job, prompt, run), daemon=True)
            t.start()
        except BaseException:
            self._slots.release()
            with self._lock:
                self._jobs.pop(job_id, None)
            raise
        with self._lock:
            self._threads.append(t)
        return job_id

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

    def close(self) -> None:
        """End every command still running, when Cagentic goes away."""
        with self._lock:
            running = [j for j in self._jobs.values() if j.status == "running"]
        for job in running:
            job.stopping = job.quiet = True
            if job.call is not None:
                job.call.hang_up()
            command = job.command
            if command is not None and command.proc.poll() is None:
                command.kill()
            # Written here: the thread that ran it gets no more turns while Python
            # goes down, and the task stood in the list as "active" for ever.
            self._finish(job.id, "cancelled", "It ended when Cagentic was closed.")

    def untold(self, chat: str) -> bool:
        """Whether something has ended that this chat doesn't know of yet."""
        with self._lock:
            return any(n["chat"] == chat for n in self._notifications)

    def drain_notifications(self, chat: str = "") -> List[dict]:
        """What finished since the last call and hasn't been told to this chat."""
        with self._lock:
            out = [n for n in self._notifications if n["chat"] == chat]
            self._notifications = [n for n in self._notifications if n["chat"] != chat]
        return out

    # -- runners ---------------------------------------------------------

    def _finish(self, job_id: str, status: str, result: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job.status != "running":
                return
            if job.stopping and status == "failed":
                status = "cancelled"  # it was killed, which looks like an error from in there
            task_id = job.task_id
        # Update the concrete task by id — not by matching description, which
        # collided when two jobs shared the same command. This happens *before*
        # the job is marked finished: wait() returns the moment job.status
        # leaves "running", and a caller that then read the task saw it still
        # "active" (caught on Windows CI, where the task write is slow enough
        # to lose that race).
        if self.tasks is not None and task_id is not None:
            try:
                self.tasks.update(
                    task_id,
                    status=status,
                    result=result[:2000],
                )
            except Exception:
                logger.warning("background: failed updating task %s", task_id, exc_info=True)
        with self._lock:
            job.status = status
            job.result = result
            job.finished_at = time.time()
            if job.quiet:
                return
            self._notifications.append(
                {
                    "id": job_id,
                    "chat": job.chat,
                    "kind": job.kind,
                    "label": job.label,
                    "status": status,
                    "result": result,
                }
            )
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
        from .tools import _shell_run_invocation, _truncate_ends, command_result, ended_result

        def started(running: processes.Command) -> None:
            job.command = running

        try:
            run_cmd, use_shell = _shell_run_invocation(command)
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
            )
            text = command_result(
                proc.returncode,
                [("stdout", proc.stdout), ("stderr", proc.stderr)],
                network=network,
            )
            self._finish(job.id, "done" if proc.returncode == 0 else "failed", _truncate_ends(text))
        except processes.Stopped as exc:
            self._finish(job.id, "cancelled", _truncate_ends(ended_result(exc)))
        except subprocess.TimeoutExpired as exc:
            self._finish(job.id, "failed", _truncate_ends(ended_result(exc)))
        except Exception as e:
            logger.warning("background bash job %s failed", job.id, exc_info=True)
            self._finish(job.id, "failed", f"ERROR: {type(e).__name__}: {e}")
        finally:
            job.command = None
            self._slots.release()

    def _run_dream(self, job: BackgroundJob, prompt: str, run: Callable[[str], str]) -> None:
        nothing = "ERROR: the helper ended without an answer: "
        try:
            with self.errand() as call:
                job.call = call
                if job.stopping:
                    call.hang_up()
                text = run(prompt) or nothing + "It said nothing."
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
