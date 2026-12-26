"""What a terminal does with the work that goes on in the background.

The app has a strip above the message box, a chat that anything can be added to, and a bell. The
terminal has a prompt that waits for a line. "Tell me when it's done" was answered there with the
next message, whenever that came. Now what has ended is printed above the prompt at once, the footer
says that something is at work, `/background` what it is at, and a quit, which ends it all, asks
first.

The trades made here:

  * **Only the thread at the prompt prints, and adds to the chat.** A job ends on a thread of its own.
    That one asks until the prompt is open, or a reply that is being written has taken it up.
  * **A message goes first.** A local model answers one request after the other, so what a helper is
    asking is broken off for the person, and asked again after that.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Iterator
from typing import Any

from . import background, hang_up, sessions, terminal_models, ui
from .agent import Agent, show_ended
from .fmt import fmt_duration
from .prompt import above_the_prompt
from .providers import sent_to
from .steps import reported


class Beside:
    LOOK_EVERY = 0.2  # seconds between two looks at whether the prompt is open

    def __init__(
        self, agent: Agent, session: dict, save: Callable[[], Any], engines: terminal_models.Engines
    ) -> None:
        self._agent = agent
        self._session = session  # the open chat: `/new` and `/resume` fill it anew
        self._save = save
        self._engines = engines
        self._jobs = agent.engine.background
        self._asked = False  # the person waits for the first word of an answer
        # As `/background` has numbered them: the first can have ended since.
        self._listed: list[background.BackgroundJob] = []
        self._jobs.reported = self._hear
        self._jobs.errand = self._errand
        agent.on_request = self._go_first

    def footer(self) -> str:
        at_work = len(background.running())
        return f"{at_work} in the background" if at_work else ""

    def command(self, what: str = "", which: str = "") -> None:
        """What `/background` does: say what is at work, or end some of it."""
        at_work = background.running()
        if what not in ("", "stop") or not (which.isdigit() or which in ("", "all")):
            ui.warn("usage: /background  |  /background stop <n>  |  /background stop all")
        elif not at_work:
            ui.info("nothing is at work in the background")
        elif what and (which or len(at_work) == 1):
            self._stop(at_work if which in ("", "all") else self._numbered(int(which), at_work))
        else:
            self._list(at_work)

    def _list(self, at_work: list[background.BackgroundJob]) -> None:
        self._listed = at_work
        print()
        ui.heading("In the background")
        for number, job in enumerate(at_work, 1):
            printed = job.command.output() if job.command else ()
            last = [line for text in printed for line in text.splitlines() if line.strip()][-1:]
            about = [
                "command" if job.kind == "bash" else "helper",
                fmt_duration(time.time() - job.started_at),
                ui.single_line(last[0] if last else job.now),
            ]
            if job.chat != self._session["id"] and (chat := sessions.load(job.chat)):
                about.append(f"from “{ui.truncate(str(chat.get('title')), 40)}”")
            ui.list_item(
                ui.single_line(job.label),
                detail=" · ".join(filter(None, about)),
                marker=str(number),
            )
        ui.meta("/background stop <n> ends one")

    def _numbered(
        self, number: int, at_work: list[background.BackgroundJob]
    ) -> list[background.BackgroundJob]:
        listed = self._listed or at_work
        if not 0 < number <= len(listed):
            ui.warn(f"there is no number {number}; /background lists what is at work")
            return []
        if (job := listed[number - 1]) not in at_work:
            ui.info(f"{ui.single_line(job.label)}: it has ended already")
            return []
        return [job]

    def _stop(self, jobs: list[background.BackgroundJob]) -> None:
        for job in jobs:
            for executor in background.executors():
                executor.stop(job.id, quiet=False)
        for chat in dict.fromkeys(job.chat for job in jobs):
            self.take_in(chat)

    def take_in(self, chat: str = "") -> bool:
        """Put what has ended into its *chat*, and say so. For the thread at the prompt."""
        chat = chat or self._session["id"]
        notes = self._jobs.drain_notifications(chat)
        ended = [background.message(note, apart=True) for note in notes]
        if not ended:
            return False
        if chat == self._session["id"]:
            for message in ended:
                show_ended(message)
            self._agent.messages.extend(ended)
            self._save()
        elif not self._agent.state.dry_run and (left := sessions.load(chat)) is not None:
            for message in ended:
                background.tell(left["messages"], message)
            sessions.save(left)
            for message in ended:
                step = reported(message)
                ui.info(f"{step['step']}: {ui.truncate(step['summary'], 60)}")
                ui.meta(f"it is in “{ui.truncate(str(left.get('title')), 40)}” · /resume {chat}")
        return True

    def _hear(self, chat: str) -> None:
        while self._jobs.untold(chat):
            above_the_prompt(lambda: self.take_in(chat) and print())
            time.sleep(self.LOOK_EVERY)

    def _go_first(self, asked: bool) -> None:
        """The person's chat asks its model now, or has got the first word of the answer."""
        self._asked = asked
        for errand in list(self._engines.errands) if asked else ():
            errand.make_way()

    @contextlib.contextmanager
    def _errand(self, _chat: str) -> Iterator[hang_up.Call]:
        """How a helper asks its model, which is the chat's: see `hang_up.Errand`."""
        spec = str(self._agent.state.active_model_spec or self._agent.model)
        if sent_to(spec):  # a cloud model answers everybody at once
            with hang_up.on(call := hang_up.Call()):
                yield call
            return
        errand = hang_up.Errand(spec, lambda: self._asked, lambda: self._engines.is_there(spec))
        self._engines.errands.add(errand)
        try:
            with hang_up.on(errand):
                yield errand
        finally:
            self._engines.errands.discard(errand)
            self._engines.reply_over()
