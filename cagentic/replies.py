"""A reply that is being written, and everything that has been said of it so far.

A reply used to be a connection: its events went to the socket of the page that had asked. So a page
that was reloaded, closed or turned to another chat ended the reply with it, and no page could show
one that was already being written. Now a turn writes here, on a thread of its own, and never hears
who is reading. A page reads from the beginning, or from where it was cut off: it gets what there is
at once, and the rest as it comes.

The price is that the events stay in memory while the reply is written and a little while after it,
about 200 bytes for every word of it.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Iterator
from typing import Any

# How long a reader waits for something new before it says that there is nothing. It is when a
# page that has gone is noticed, so that no thread goes on reading for nobody.
LOOK = 0.5


class Reply:
    """Call it to write an event. It never fails and never waits for a reader."""

    def __init__(self, chat: str, message: str = "", id: str = "") -> None:
        self.chat = chat
        self.message = message  # what it answers, for a page that comes before it is in the chat
        self.id = id or uuid.uuid4().hex  # the page's own name for it, see Gateway.abort_generation
        self.began = time.monotonic()
        # The person's last message before this one, "" for none. Set when the turn has the chat as
        # it answers it: with what the terminal added, and without what an edit takes out.
        self.before: str | None = None
        self.settled = threading.Event()  # `before` is known, or never will be
        self.stop_asked = False
        # What the page can't tell from the events, and is told at the end: `ending`, when it was
        # stopped, and `undone`, when what it was to replace has been put back.
        self.outcome: dict[str, object] = {}
        self.over = False
        self.ended = 0.0
        # Since when somebody has been waiting: for a message that waited its turn, from the
        # reply before it on. And what went wrong, and what the system says about it at the end.
        self.since = self.began
        self.problem = ""
        self.notice: dict | None = None
        self.pages: list[Any] = []  # that are reading it now
        self._events: list[tuple[float, str, str]] = []
        self._answers: dict[str, str] = {}
        self._news = threading.Condition()

    def __call__(self, kind: str, data: dict) -> None:
        text = json.dumps(data)  # now: the engine goes on working with what it gave us
        if kind == "error":
            self.problem = str(data.get("text") or "")
        with self._news:
            if not self.over:
                self._events.append((time.monotonic() - self.began, kind, text))
                self._news.notify_all()

    @property
    def written(self) -> int:
        """How many events there are so far."""
        return len(self._events)

    @property
    def age(self) -> float:
        return time.monotonic() - self.began

    def begin(self, before: str) -> None:
        self.before = before
        self.settled.set()

    def answered(self, prompt: str, answer: str) -> None:
        """An approval or a question isn't waiting any more. Every page that shows it has to hear
        that, and one that comes later must not ask for it again."""
        with self._news:
            if prompt in self._answers:
                return  # by whoever answered, and now by the turn that waited for it
            self._answers[prompt] = answer
        self("answered", {"id": prompt, "answer": answer})

    def end(self) -> None:
        self("end", self.outcome)
        with self._news:
            self.over, self.ended = True, time.monotonic()
            self._news.notify_all()
        self.settled.set()

    def read(self, after: int = 0, patience: float = LOOK) -> Iterator[str | None]:
        """Event number *after* and all that follow, each as JSON, until the reply is over.

        None when nothing came for *patience* seconds. `n` in an event is where to go on after it,
        and `at` when it was written, in milliseconds from the beginning of the reply.
        """
        while True:
            with self._news:
                if after >= len(self._events) and not self.over:
                    self._news.wait(patience)
                fresh, answers = self._events[after:], dict(self._answers)
                over = self.over
            if fresh:
                yield from _told(fresh, after, answers)
                after += len(fresh)
            elif over:
                return
            else:
                yield None


def _told(events: list[tuple[float, str, str]], first: int, answers: dict[str, str]):
    """*events* for one who reads them now. Whoever comes late gets the text in long pieces rather
    than word by word, and nothing to answer that has been answered."""
    at = 0
    while at < len(events):
        when, kind, text = events[at]
        at += 1
        if kind in ("permission", "question"):
            asked = json.loads(text)
            if asked.get("id") in answers:
                if kind == "permission" and not asked.get("plan"):
                    continue  # its step says how it went; only a plan stays to be read
                text = json.dumps({**asked, "answer": answers[asked["id"]]})
        elif at < len(events) and events[at][1] == kind and _is_piece(kind, text):
            data = json.loads(text)
            pieces = [data["text"]]
            while at < len(events) and events[at][1] == kind:
                more = json.loads(events[at][2])
                if {**more, "text": ""} != {**data, "text": ""}:
                    break
                pieces.append(more["text"])
                at += 1
            text = json.dumps({**data, "text": "".join(pieces)})
        head = f'{{"kind": {json.dumps(kind)}, "data": {text}'
        yield f'{head}, "n": {first + at}, "at": {int(when * 1000)}}}'


def _is_piece(kind: str, text: str) -> bool:
    return kind == "delta" or (kind == "thinking" and '"delta": true' in text)
