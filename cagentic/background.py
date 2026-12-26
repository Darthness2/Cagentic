"""Background tasks.

A small daemon-thread executor that runs slow ops (shell commands, sub-agent
queries) without blocking the agent's main loop. Each submission returns a
task_id immediately; on completion, a notification is enqueued. The engine
drains pending notifications before each Ollama call and injects them into
the conversation as user messages so the model can react.

Two kinds of background work:
  - bash_async(cmd)   — run a shell command in a thread.
  - dream(prompt)     — fork a sub-agent in a thread; result comes back later.
"""

from __future__ import annotations

import atexit
import logging
import subprocess
import threading
import time
import weakref
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, ContextManager, List, Optional

from . import processes
from .hang_up import Call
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


@dataclass
class BackgroundJob:
    id: str
    kind: str  # "bash" | "dream"
    label: str  # the cmd / prompt
    status: str = "running"  # running | done | failed | cancelled
    result: str = ""
    # The chat that started it. The app keeps one executor for all its chats, and a
    # job that finished after a switch was reported to the chat that was open then.
    chat: str = ""
    # The running process, for what it has printed so far and to end it.
    command: processes.Command | None = None
    stopping: bool = False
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
        # A front end where a person waits for the same model says here how a dream asks it, given
        # the chat that sent it off.
        self.errand: Callable[[str], ContextManager[Call | None]] = lambda _chat: nullcontext()
        _EXECUTORS.add(self)

    # -- internal helpers -----------------------------------------------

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
        if not self._slots.acquire(blocking=False):
            raise RuntimeError(
                f"too many background jobs in flight (max {MAX_INFLIGHT}); wait for some to finish"
            )
        self._reap_threads()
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

    def submit_dream(self, prompt: str, run: Callable[[str], str], chat: str = "") -> str:
        """Run an arbitrary callable in the background. `run(prompt)` should
        return the final text. Used by the agent_call tool's async variant."""
        if not self._slots.acquire(blocking=False):
            raise RuntimeError(
                f"too many background jobs in flight (max {MAX_INFLIGHT}); wait for some to finish"
            )
        self._reap_threads()
        job_id = new_id(TaskKind.DREAM)
        job = BackgroundJob(id=job_id, kind="dream", label=prompt[:120], chat=chat)
        try:
            with self._lock:
                self._jobs[job_id] = job
            t = threading.Thread(
                target=self._run_dream,
                # Asked for now: the chat may have been left by the time the thread gets going.
                args=(job_id, prompt, run, self.errand(chat)),
                daemon=True,
            )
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

    def stop(self, job_id: str) -> Optional[BackgroundJob]:
        """End a job, and wait until it has ended."""
        job = self.status(job_id)
        if job is None or job.status != "running":
            return job
        job.stopping = True
        if job.kind == "bash":
            return self.wait(job_id, timeout=15)
        self._finish(job_id, "cancelled", "")  # a sub-agent: nothing to end, only its report
        return job

    def close(self) -> None:
        """End every command still running, when Cagentic goes away."""
        with self._lock:
            running = [j for j in self._jobs.values() if j.status == "running"]
        for job in running:
            job.stopping = True
            command = job.command
            if command is not None and command.proc.poll() is None:
                command.kill()
            # Written here: the thread that ran it gets no more turns while Python
            # goes down, and the task stood in the list as "active" for ever.
            self._finish(job.id, "cancelled", "It ended when Cagentic was closed.")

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
            if not job or job.status == "cancelled":
                return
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
            if status == "cancelled":
                return  # whoever stopped it knows
            self._notifications.append(
                {
                    "id": job_id,
                    "chat": job.chat,
                    "kind": job.kind,
                    "label": job.label,
                    "status": status,
                    "result": result[:2000],
                }
            )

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
        from .tools import _confinement_note, _shell_run_invocation, command_result, ended_result

        def started(running: processes.Command) -> None:
            job.command = running

        try:
            run_cmd, use_shell = _shell_run_invocation(command)
            # A backgrounded command is the same command — confining the foreground
            # one and not this would leave the sandbox trivially bypassable by
            # asking for bash_async instead.
            proc, note = _sandbox.run(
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
                notes=_confinement_note(note),
            )
            self._finish(job.id, "done" if proc.returncode == 0 else "failed", text)
        except processes.Stopped as exc:
            self._finish(job.id, "cancelled", ended_result(exc))
        except subprocess.TimeoutExpired as exc:
            self._finish(job.id, "failed", ended_result(exc))
        except Exception as e:
            logger.warning("background bash job %s failed", job.id, exc_info=True)
            self._finish(job.id, "failed", f"{type(e).__name__}: {e}")
        finally:
            job.command = None
            self._slots.release()

    def _run_dream(
        self,
        job_id: str,
        prompt: str,
        run: Callable[[str], str],
        errand: ContextManager[Call | None],
    ) -> None:
        try:
            with errand as call:
                text = run(prompt) or ""
            if call is not None and call.ended:
                reason = call.why or "Its model was needed for something else."
                self._finish(job_id, "failed", f"It was ended before it was done. {reason}")
                return
            self._finish(job_id, "done", text)
        except Exception as e:
            logger.warning("background dream job %s failed", job_id, exc_info=True)
            self._finish(job_id, "failed", f"{type(e).__name__}: {e}")
        finally:
            self._slots.release()
