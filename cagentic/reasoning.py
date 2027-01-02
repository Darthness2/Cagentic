"""Keeps a model's reasoning apart from its answer.

Reasoning used to travel inside the answer, wrapped in <think> tags, and every front end cut it
back out with a pattern. The first closing tag ended it, so a model that *mentioned* the tags
while thinking (our own prompt told it to use them) spilled the rest of its thoughts into the
reply, stray tag and all (Mete, Dec 25 2026). Now reasoning has its own channel from the client to
the screen, and this module is the only place that still reads tags, for the models that write
them into their answer and for chats saved before the change.

What counts as a tag:

- an opening tag, only at the start of a line: inside a sentence it is being talked about;
- nothing inside code, because an answer *about* these tags shows them in backticks, and nothing
  inside a tool call, whose arguments may be a file that contains them;
- a closing tag with nothing open means everything before it was reasoning. Chat templates that
  open the block in the prompt produce exactly that, and so does an engine whose own parser
  stopped at the first mention. By then the text is on screen as the answer, so the caller is told
  to `RECLAIM` it.

The trade: an answer that explains a bare closing tag in the middle of a sentence, without
backticks, folds into its own thinking block. It is still one click away, and models write markup
in backticks; the other way round, thoughts posing as the answer, is the bug.
"""

from __future__ import annotations

import re
import time

TEXT = "text"
THINKING = "thinking"
# Everything this message has shown as its answer so far was reasoning. The piece that comes with
# it is that text, for the thinking block it belongs in.
RECLAIM = "reclaim"

Event = tuple[str, str]

# How many tokens a model on this computer may think before one answer, by the effort dial, where it
# has no levels of its own. Even High has an end: what fills the context leaves no room to answer.
BUDGETS = {"low": 512, "medium": 4096, "high": 16384}
# What ends the thoughts of one that has used them up, as if it had written that itself.
ENOUGH = "\n\nThat is enough thinking. I will give my answer now."

# As the models of Mistral ([THINK]), Gemma 4 (<|channel>), Kimi, Seed and others spell it. A program
# that knows the model keeps the thoughts apart itself; with a file from Hugging Face they often come
# in the text.
_PAIRS = {
    **{f"<{name}>": f"</{name}>" for name in ("think", "thinking", "thought", "reasoning")},
    "<seed:think>": "</seed:think>",
    "<|channel>thought": "<channel|>",
    "[THINK]": "[/THINK]",
    "◁think▷": "◁/think▷",
}
_TAGS = (*_PAIRS, *_PAIRS.values())
_TOOL_TAGS = ("<tool>", "</tool>", "<tool_call>", "</tool_call>")
_ANY_TAG = "|".join(re.escape(tag) if tag[0] == "[" else f"(?i:{re.escape(tag)})" for tag in _TAGS)
_TAG_RX = re.compile(_ANY_TAG)
_TOKEN_RX = re.compile(r"\n|`+|~{3,}|</?tool(?:_call)?>|" + _ANY_TAG)
_LONGEST_TAG = max(map(len, (*_TAGS, *_TOOL_TAGS)))
_FENCE_LINE_RX = re.compile(r"^[ \t]*(?:`{3,}|~{3,})", re.MULTILINE)
# "wrap it in <think>...</think>" names the pair. Anything longer between them is a thought.
_MENTION_CHARS = 60


def budget(effort: str, context: int) -> int:
    """How many tokens a model may think at *effort*, in a *context* of that size. 0 is no limit."""
    most = BUDGETS.get(effort, 0)
    return min(most, context // 2) if context > 0 else most


def _held(text: str) -> int:
    """How much of the end of `text` could still turn into a tag."""
    for start in range(max(0, len(text) - _LONGEST_TAG), len(text)):
        tail = text[start:]
        if tail[0] == "<":
            tail = tail.lower()
        elif tail[0] not in "[◁":
            continue
        if any(tag.startswith(tail) and tag != tail for tag in (*_TAGS, *_TOOL_TAGS)):
            return len(text) - start
    return 0


class Splitter:
    """Sorts one message into reasoning and answer while it is still arriving.

    Feed it the pieces as they come; it returns what each one adds, holding back only what can't
    be judged yet (half a tag, or a tag after a backtick that may still be closed). `thinking` and
    `answer` always hold the message so far. Splitting a finished text goes through the same
    code, so a reply can't look different after a reload.
    """

    def __init__(self) -> None:
        self.thinking = ""
        self.answer = ""
        self._buf = ""  # arrived, not judged yet
        self._inside = False  # in a block the text itself opened
        self._fresh = False  # the next bit of reasoning starts a new paragraph
        self._since = ""  # the answer so far as it came, with the tag that ended the reasoning
        self._line = ""  # the current line, up to `_buf`
        self._ticks = 0  # length of the run of backticks that opened a code span on this line
        self._fence = ""  # what opened the code block the answer is in; "?" if the reasoning did
        self._in_tool = False
        self._mention = -1  # where on this line an opening tag was mentioned
        self._native = False  # reasoning came in its own field since the last piece of text

    # -- input --------------------------------------------------------------------------------

    def reasoned(self, text: str) -> list[Event]:
        """Reasoning that arrived in the provider's own field, never to be searched for tags."""
        out: list[Event] = []
        self._think(out, text)
        self._native = True
        return out

    def feed(self, text: str) -> list[Event]:
        if self._native:
            self._native = False
            self._quoting_code()
        self._buf += text
        return self._run(final=False)

    def close(self) -> list[Event]:
        """The message is over: judge what was held back."""
        return self._run(final=True)

    # -- output -------------------------------------------------------------------------------

    def _think(self, out: list[Event], text: str) -> None:
        if self._fresh or not self.thinking:
            text = text.lstrip()
            if not text:
                return
            if self.thinking:
                text = "\n\n" + text
        self._fresh = False
        self.thinking += text
        out.append((THINKING, text))

    def _say(self, out: list[Event], text: str) -> None:
        if self._inside:
            self._think(out, text)
            return
        self._since += text
        if not self.answer:
            text = text.lstrip()
        if text:
            self.answer += text
            self._fresh = True
            out.append((TEXT, text))

    def _reclaim(self, out: list[Event], closing: str) -> None:
        moved = self._since if self.answer else ""
        self.answer, self._since = "", closing
        self._fresh = True
        if moved:
            moved = moved if self.thinking else moved.lstrip()
            self.thinking += moved
            out.append((RECLAIM, moved))

    # -- the reader ---------------------------------------------------------------------------

    def _run(self, *, final: bool) -> list[Event]:
        out: list[Event] = []
        buf = self._buf
        # buf[said:] still has to be handed on; the current line continues at buf[line:].
        said = line = pos = 0
        end = -1
        while (m := _TOKEN_RX.search(buf, pos)) is not None:
            token, at, pos = m.group(), m.start(), m.end()
            if token == "\n":
                self._line, self._ticks, self._mention = "", 0, -1
                line = pos
                continue
            before = self._line + buf[line:at]
            if token[0] in "`~":
                if not self._code(token, before, buf, pos, final):
                    end = at
                    break
                continue
            verdict = self._judge(token, before, buf, pos, final)
            if verdict == "wait":
                end = at
                break
            if verdict == "text":
                continue
            self._say(out, buf[said:at])
            said = pos
            if verdict == "again":
                if self._fresh or not self.thinking:
                    self._line, line = "", pos  # the template opened the block, then the model did
                else:
                    said = at
                continue
            self._line, self._ticks, self._mention = "", 0, -1
            line = pos
            if verdict == "open":
                self._inside = self._fresh = True
            elif self._inside:
                self._inside = False
                self._since = self._since + token if self.answer else token
                self._quoting_code()
            else:
                self._reclaim(out, token)
        if end < 0:
            end = len(buf) if final else len(buf) - _held(buf[said:])
        self._say(out, buf[said:end])
        self._line += buf[line:end]
        self._buf = buf[end:]
        return _merged(out)

    def _quoting_code(self) -> None:
        """The reasoning ended inside a code block it was quoting: that block is still open, so
        the next bare ``` closes it and does not start one."""
        if len(_FENCE_LINE_RX.findall(self.thinking)) % 2:
            self._fence = "?"

    def _code(self, token: str, before: str, buf: str, pos: int, final: bool) -> bool:
        """Follow a run of backticks or tildes. False when more of the line has to arrive."""
        if pos == len(buf) and not final:
            return False  # the run may go on
        if not self._inside and not before.strip() and len(token) >= 3:
            stop = buf.find("\n", pos)
            if stop < 0 and not final:
                return False
            info = buf[pos : stop if stop >= 0 else len(buf)].strip()
            if self._fence and self._fence != "?":
                same = token[0] == self._fence[0] and len(token) >= len(self._fence)
                if same and not info:
                    self._fence = ""
                return True
            if token[0] == "~" or "`" not in info:
                self._fence = "" if self._fence and not info else token
                return True
        if token[0] == "`" and (self._inside or not self._fence):
            if not self._ticks:
                self._ticks = len(token)
            elif self._ticks == len(token):
                self._ticks = 0
        return True

    def _judge(self, token: str, before: str, buf: str, pos: int, final: bool) -> str:
        """What a tag is here: open, again (already open), close, text, or wait for more."""
        low = token.lower()
        if low in _TOOL_TAGS:
            if not self._inside and not self._fence:
                self._in_tool = low[1] != "/"
            return "text"
        if not self._inside:
            quoted = self._fence and self._fence != "?"
            if quoted or self._in_tool or before.lstrip().startswith("{"):
                return "text"
        if self._ticks:
            closing = re.compile(rf"\n|(?<!`)`{{{self._ticks}}}(?!`)").search(buf, pos)
            if closing is None and not final:
                return "wait"
            if closing is not None and closing.group() != "\n":
                return "text"
            self._ticks = 0
        if token in _PAIRS or low in _PAIRS:
            if self._inside:
                return "again"
            if not before.strip():
                return "open"
            self._mention = len(before) + len(token)
            return "text"
        if not self._inside and self._mention >= 0:
            named = len(before) - self._mention <= _MENTION_CHARS
            self._mention = -1
            if named:
                return "text"
        return "close"


QUIET = 3.0  # as in the page, see `quietSoon` in app.js


class Clock:
    """How long a model reasoned: from a piece of reasoning to the next piece of the answer.

    The page counts the same way while the reply streams, so "Thought for 51s" still says 51s when
    the chat is opened again.

    *silent* is for a model whose calls arrive as a whole, see `OllamaClient.silent_calls`: once it
    has said nothing for `QUIET` seconds, it was writing one. That went for thinking, too.
    """

    def __init__(self, silent: bool = False) -> None:
        self._total = 0.0
        self._first = self._since = self._last = -1.0
        self._silent = silent

    def note(self, kind: str) -> None:
        now = time.monotonic()
        if self._first < 0:
            self._first = now
        if kind == RECLAIM:
            self._total, self._since, self._last = 0.0, self._first, now
        elif kind == THINKING:
            self._last = now
            if self._since < 0:
                self._since = now
        else:
            self.stop()

    def stop(self) -> int:
        """Milliseconds so far."""
        if self._since >= 0:
            now = time.monotonic()
            if self._silent and now - self._last > QUIET:
                now = self._last
            self._total += now - self._since
            self._since = -1.0
        return int(self._total * 1000)


# How much of the end of the thoughts must be one passage, again and again, and how often it must
# stand there. An empty board or a ruled line repeats as well, but not for this long, and a draft
# is written out twice, but not three times with the same words in between.
_CIRCLE_CHARS = 3000
_CIRCLE_ROUNDS = 3
_PASSAGE_END = 60
_CIRCLE_SPAN = 60_000  # as far back as is looked: a passage longer than a third of it is a draft
# "41. United States - no 'x'", "42. United States - no 'x'": the list goes on, the thought doesn't.
_LIST_NUMBER_RX = re.compile(r"^([ \t]*)\d+(?=[.)])", re.MULTILINE)


def in_circles(thoughts: str) -> bool:
    """Whether a model has begun to think the same thing over and over.

    Small ones do, and none finds its way out by itself: Qwen3.5 0.8B wrote the same 364
    characters thirty times in six minutes, until somebody pressed Stop, and would have gone on
    until its context was full. Asked again, it went round in 1324. Asked for countries with an x,
    it noted "United States - no 'x'" as number 37, 38, 39 and so on.

    Only thoughts are looked at. Nobody sees them go round, as they are folded away, while a person
    who asks for a line a hundred times wants exactly that as the answer.
    """
    if len(thoughts) < _CIRCLE_CHARS:
        return False
    latest = _LIST_NUMBER_RX.sub(r"\1#", thoughts[-_CIRCLE_SPAN:])
    before = latest.rfind(latest[-_PASSAGE_END:], 0, len(latest) - 1)
    if before < 0:
        return False
    passage = len(latest) - _PASSAGE_END - before
    # Every passage is the one before it, so the text is itself, moved on by one passage.
    rounds = max(_CIRCLE_ROUNDS, -(-_CIRCLE_CHARS // passage))
    end = latest[-rounds * passage :]
    return len(end) == rounds * passage and end[passage:] == end[:-passage]


def _merged(events: list[Event]) -> list[Event]:
    out: list[Event] = []
    for kind, piece in events:
        if out and out[-1][0] == kind and kind != RECLAIM:
            out[-1] = (kind, out[-1][1] + piece)
        else:
            out.append((kind, piece))
    return out


def split(text: str, reasoning: str = "") -> tuple[str, str]:
    """(reasoning, answer) of a finished message. `reasoning` is what came in its own field."""
    text, reasoning = text or "", reasoning or ""
    if not _TAG_RX.search(text):
        return reasoning.strip(), text.strip()
    splitter = Splitter()
    if reasoning:
        splitter.reasoned(reasoning)
    splitter.feed(text)
    splitter.close()
    return splitter.thinking.strip(), splitter.answer.strip()


def answer_in(thoughts: object) -> str:
    """What a model answered inside its thoughts, for a request that brought nothing else and came to
    its end; "" when they are only thoughts.

    Marlin 9B, asked for a chat's name, thinks "Minecraft Server Crash Fix" and stops (Dec 2026).
    """
    text = str(thoughts or "").strip()
    return "" if "\n" in text else text


def answer_of(text: str) -> str:
    """Just what the model said."""
    return split(text)[1]
