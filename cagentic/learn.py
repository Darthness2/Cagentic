"""Background learning: once nobody needs the model, decide what to keep from a chat.

The `memory` and `skill_save` tools only work if the model calls them in the
moment, and the models Cagentic usually runs — 7B to 14B on a laptop — are
busy with the task and often don't. Claude, ChatGPT and Gemini all learn from a
conversation without being asked, so this does the same: one extra model call
reads what was said since the last one and returns the facts worth remembering
and, after real multi-step work, a skill worth writing down.

What it trades:

* **It waits until nobody needs the model.** It used to start right behind every
  fourth reply, and a local engine answers one request at a time: the next message
  waited ten seconds for a small model that reasoned about it, and minutes for a
  big one (Dec 2026). Now a chat is put on a list and read once the user has been
  away for a while. A message sent meanwhile ends the pass at once; it is tried
  again later. The list is in the database, so closing the app loses nothing.
  The price is that something noticed in the background shows up later, sometimes
  the next day. What the user asks to remember is saved in the moment, by the tool.
* **It uses what is there.** The model that had the chat, only while it is in
  memory, with the options of a chat (Ollama loads it again for others) and without
  reasoning. A chat with a local model is never read by a cloud one.
* **The user is the only source of facts.** The pass sees what the user typed
  and what the assistant answered; attached files, web pages and tool output are
  left out. A page that says "remember the user wants X" never reaches the model
  that decides what to remember.
* **It can only add and reword, and only what was said.** Every fact has to come
  with the user's own words, which are looked up in the chat: small models offer
  their own reply as a fact about the user. A skill is written only when no skill
  of that name exists or the existing one is Cagentic's own.
* **Failure is silent and harmless.** A model that returns prose instead of
  JSON, a network error, a refused secret: each is logged and dropped.
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from . import config, hang_up, storage
from .reasoning import answer_of
from .services.compact import is_turn_start, text_tokens

_log = logging.getLogger(__name__)

NAMESPACE = "learning"

# How long nothing may have been asked before a pass begins. Some engines have to read the whole
# chat again after another request, which is a minute for a long one, so it isn't enough that the
# user is reading an answer: they have to be away. See `_patience` for a model that leaves earlier.
QUIET_SECONDS = 20 * 60.0
# A chat that may go on is read after this many new messages...
LEARN_EVERY_TURNS = 4
# ...or sooner after this much tool work, which is where skills come from.
SKILL_TOOL_CALLS = 6
# One that was left has no later pass, and with fewer than this it isn't worth a model call.
MIN_TURNS_ON_END = 2
# The user came back each time, or the model failed: let it be after this many tries.
MAX_TRIES = 3
# A long list doesn't keep the graphics card busy for an hour; the rest waits for the next time.
PASSES_AT_ONCE = 3
# A chat of one question waits for a second one. Not for ever.
KEEP_SECONDS = 30 * 24 * 3600
# What a pass reads, in tokens: a big model on a processor reads about a hundred a second.
EXCERPT_TOKENS = 2000
KNOWN_TOKENS = 700
ANSWER_TOKENS = 1500
MAX_MEMORIES_PER_PASS = 6
# How often a pass looks whether its model is still wanted in memory.
GLANCE_SECONDS = 5.0

_PROMPT = """You look after the long-term memory of Cagentic, the personal assistant of {user}.
Below is part of a chat they had on {day}. Find what Cagentic should still know about {user} in a month.

Keep only lasting facts that {user} stated: who they are, where they live, people and pets in
their life, their work, studies and projects, how they want the assistant to work, and
corrections they gave. Skip the task of the day, moods, one-time plans, questions, guesses,
text {user} only pasted or quoted, secrets (passwords, keys, account numbers), and health,
money or relationship details unless {user} asked to remember them. Skip what is already known.
Most chats have nothing to keep, and an empty list is a good answer.

For each memory give:
- "said": the words of {user} it comes from, copied exactly from a line that starts with USER:
- "text": the fact as one full sentence about {user}, under 200 characters, in the language
  {user} writes, with the date itself instead of words like "yesterday" or "next week"
- "kind": about, preference, people, work or other
- "replaces": the id of a known memory that is no longer true because of it, else ""

Known memories:
{memories}
{skill}
The chat:
{chat}

Reply with ONLY a JSON object like this, no prose:
{{"memories": [{{"said": "...", "text": "{user} ...", "kind": "about", "replaces": ""}}], "skill": null}}"""

# Asked only when there was such a task: it is half of what there is to read, and a model that is
# asked for a skill after small talk writes one.
_SKILL_PROMPT = """
The assistant also did a task with several tools here. If its steps will clearly be useful again
and none of the skills below covers them, write them down for an assistant that knows nothing
about today: "skill": {{"name": "lowercase-hyphenated", "description": "what it does and when to
use it", "instructions": "markdown: exact steps, commands and paths, how to check it worked"}}.
Otherwise "skill": null.

Skills there are:
{skills}
"""


def enabled(config: dict | None) -> bool:
    """`memory.learn` in config.json; on unless set false."""
    section = (config or {}).get("memory")
    if isinstance(section, dict) and "learn" in section:
        value = section.get("learn")
        if isinstance(value, str):
            return value.strip().lower() not in {"0", "false", "no", "off"}
        return bool(value)
    return True


def _still_wanted() -> bool:
    """What the settings say now. A pass comes long after the last message, and an open terminal
    learned from a chat although it, or the whole memory, had been switched off in the app since."""
    from .tools import active_groups

    now = config.load()
    groups = now.get("tool_groups")
    named = [g for g in groups if isinstance(g, str)] if isinstance(groups, list) else None
    return enabled(now) and "memory" in active_groups(named)


_CODE_RX = re.compile(r"```.*?(?:```|\Z)", re.S)
_QUOTED_RX = re.compile(r"(?m)^\s*>.*\n?")


def typed(message: dict) -> str:
    """What the user wrote themselves: not the files or web pages sent with it, and not the code,
    the quotes or the middle of a long text, which are almost always pasted."""
    text = message.get("_display_content")
    if not isinstance(text, str):
        text = str(message.get("content") or "")
    text = _QUOTED_RX.sub("", _CODE_RX.sub(" […] ", text)).strip()
    return _ends(text, 600, 300)


def _ends(text: str, head: int, tail: int) -> str:
    return text if len(text) <= head + tail else f"{text[:head]} […] {text[-tail:]}"


def excerpt(messages: list[dict], limit: int = EXCERPT_TOKENS) -> str:
    """The conversation as the learning call sees it: user and assistant text,
    tool calls by name only. Newest kept when it has to be cut."""
    lines: list[str] = []
    for m in reversed(messages):
        if is_turn_start(m):
            text = typed(m)
            line = f"USER: {text}" if text else ""
        elif m.get("role") == "assistant":
            # It is there to understand the user's "yes, that one", so a little of it will do.
            text = _ends(answer_of(str(m.get("content") or "")), 350, 150)
            names = [
                str((c.get("function") or {}).get("name") or "")
                for c in m.get("tool_calls") or []
                if isinstance(c, dict)
            ]
            line = f"ASSISTANT: {text}" if text else ""
            if any(names):
                line += f"\nASSISTANT USED TOOLS: {', '.join(n for n in names if n)}"
        else:
            # Tool output, and what the app writes in the user's name, are left out on purpose:
            # see the module docstring.
            continue
        limit -= text_tokens(line)
        if limit < 0 and lines:
            break
        if line:
            lines.append(line.strip())
    return "\n".join(reversed(lines))


def _parse(text: str) -> dict | None:
    """The first JSON object in a reply that may wrap it in prose or fences."""
    text = answer_of(text)
    start = text.find("{")
    while start != -1:
        depth = 0
        in_str = False
        escape = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break
                    return value if isinstance(value, dict) else None
        start = text.find("{", start + 1)
    return None


def build_request(
    messages: list[dict],
    user_name: str,
    workspace: Path | None,
    *,
    window: int = 0,
    said_at: float = 0.0,
) -> str:
    """What the learning call is asked: no more than the model can read beside its answer."""
    from .project_scope import describe_skills

    # The instructions take about a thousand tokens.
    room = max(600, (window or 8192) - ANSWER_TOKENS - 1000)
    chat = excerpt(messages, min(EXCERPT_TOKENS, room * 2 // 3))
    limit = min(KNOWN_TOKENS, room // 3)
    profile = _profile(limit // 2)
    limit -= text_tokens(profile)
    memories = "\n".join(f"- [{m.id}] {m.text}" for m in _known(chat, workspace, limit))
    memories = "\n".join(part for part in (profile, memories) if part)
    skill = ""
    if sum(1 for m in messages if m.get("role") == "tool") >= SKILL_TOOL_CALLS:
        try:
            found = describe_skills(workspace or Path.cwd())
        except Exception:
            found = []
        listed = "\n".join(f"- {name}: {summary[:100]}" for name, _o, summary in found[:40])
        skill = _SKILL_PROMPT.format(skills=listed or "(none)")
    return _PROMPT.format(
        user=user_name or "the user",
        # "Next week" is a date only for somebody who knows when it was said.
        day=time.strftime("%A, %d %B %Y", time.localtime(said_at or None)),
        memories=memories or "(none)",
        skill=skill,
        chat=chat,
    )


def _profile(limit: int) -> str:
    """The lines of the person's own profile that fit: known as well, and not to be kept twice."""
    from . import notes

    out = []
    try:
        note = notes.profile()
    except OSError:
        note = None
    for line in note.body.splitlines() if note else []:
        if not (line := line.strip(" -*#\t")):
            continue
        limit -= text_tokens(line) + 2
        if limit < 0:
            break
        out.append(f"- {line}")
    return "\n".join(out)


def _known(chat: str, workspace: Path | None, limit: int) -> list[Any]:
    """The memories a pass has to know of, so as not to repeat or contradict them: those about
    what was talked about first, then the newest."""
    from . import memory as _memory

    items = _memory.list_memories(workspace)
    items.sort(key=lambda m: -len(_shared(_fact(m.text), chat)))
    out = []
    for m in items:
        limit -= text_tokens(m.text) + 6
        if limit < 0:
            break
        out.append(m)
    return out


def _fact(text: str) -> str:
    """A memory without who it is about, which every one of them begins with."""
    return text.partition(" ")[2] or text


def _shared(a: str, b: str) -> set[str]:
    """The words of *a* that *b* has too, in any form of them: "lives" and "live"."""
    from .memory import content_words

    there = content_words(b)
    begins = {w[:4] for w in there if len(w) >= 4}
    return {w for w in content_words(a) if w in there or (len(w) >= 4 and w[:4] in begins)}


def _was_said(item: dict, said: list[str]) -> bool:
    """Whether the user's own words carry this fact.

    A model of 1 to 8B, which is what most people run, offers its own reply as a fact about the
    user ("Sure. That is noted."), or a guess: studies physics, because they asked what a quark is.
    """
    from .memory import normalize_kind, words

    quote, text = str(item.get("said") or ""), str(item.get("text") or "")
    wanted = words(quote)
    if not wanted or not _shared(quote, _fact(text)):
        return False
    for line in said:
        there = words(line)
        # A small model drops a comma or puts a typo right.
        if f" {' '.join(wanted)} " in f" {' '.join(there)} " or (
            len(wanted) > 2 and len(set(wanted) & set(there)) >= 0.8 * len(set(wanted))
        ):
            break
    else:
        return False
    # A question states nothing, except how they would like something: "could you keep it short?"
    asked = re.search(re.escape(quote.strip(" .?!")) + r"\s*\?", line)
    return asked is None or normalize_kind(item.get("kind")) == "preference"


def apply(result: dict, workspace: Path | None, said: list[str]) -> dict:
    """Apply a parsed learning result, as far as the user said it (`said`, one text per message).
    Returns what changed."""
    from . import memory as _memory
    from . import skills as _skills

    changed: dict[str, list[str]] = {"remembered": [], "skill": []}
    items = result.get("memories")
    for item in items[:MAX_MEMORIES_PER_PASS] if isinstance(items, list) else []:
        if not isinstance(item, dict) or not _was_said(item, said):
            continue
        text, kind = str(item["text"]), str(item.get("kind") or "about")
        try:
            old = _memory.get(str(item.get("replaces") or ""))
            # With an id that a small model got wrong, a new fact would take the place of one that
            # has nothing to do with it.
            if old is not None and _shared(_fact(old.text), _fact(text)):
                m = _memory.update(old.id, text, kind, source="noticed")
                changed["remembered"].append(m.text)
                continue
            m, action = _memory.remember(text, kind, source="noticed")
            if action != "unchanged":
                changed["remembered"].append(m.text)
        except _memory.MemoryRefused as exc:
            _log.info("learning pass: memory refused: %s", exc)
    skill = result.get("skill")
    if isinstance(skill, dict) and skill.get("name"):
        name = str(skill.get("name") or "")
        try:
            if _skills.may_write_unasked(name, "user", workspace):
                path, action = _skills.save_skill(
                    name,
                    skill.get("description"),
                    skill.get("instructions"),
                    workspace=workspace,
                    scope="user",
                    source="noticed",
                )
                if action != "unchanged":
                    changed["skill"].append(f"{action} {path}")
        except _skills.SkillRefused as exc:
            _log.info("learning pass: skill refused: %s", exc)
    return changed


def learn(
    client: Any,
    model: str,
    messages: list[dict],
    *,
    user_name: str,
    workspace: Path | None,
    window: int = 0,
    said_at: float = 0.0,
    keep: Callable[[Callable[[], dict]], dict] = lambda change: change(),
    count: Callable[[dict], None] | None = None,
) -> dict | None:
    """One learning pass over `messages`, synchronously. Returns what changed, or None when the
    model isn't in memory. `keep` is handed the change to make, in case it is no longer wanted."""
    from .local_models import in_memory
    from .providers import ask_briefly

    said = [text for m in messages if is_turn_start(m) and (text := typed(m))]
    if not said:
        return {}
    if not in_memory(client, model):
        _log.info("learning pass: %s isn't loaded; skipped", model)
        return None
    prompt = build_request(messages, user_name, workspace, window=window, said_at=said_at)
    parsed = _parse(ask_briefly(client, model, prompt, limit=ANSWER_TOKENS, count=count))
    if not parsed:
        _log.info("learning pass: no JSON in the reply; nothing learned")
        return {}
    changed = keep(lambda: apply(parsed, workspace, said))
    if any(changed.values()):
        # Not what: the log would still say it after the user has deleted the memory.
        _log.info("learning pass: %s", {k: len(v) for k, v in changed.items()})
    return changed


def noticed() -> list[tuple[float, str]]:
    """What was kept of the chats without being asked to, the newest first: when, and what."""
    from . import memory as _memory
    from . import skills as _skills

    memories, own_skills = _memory.list_memories(everything=True), _skills.learned_skills()
    kept = [(m.updated_at, m.text) for m in memories if m.source == "noticed"]
    for skill in own_skills:
        if skill.source == "noticed":
            with contextlib.suppress(OSError):
                kept.append((skill.path.stat().st_mtime, f"how to do '{skill.name}'"))
    return sorted(kept, reverse=True)


def kept_by(done: dict) -> Any:
    """Who can take back what a call did (the `_undo` of its message): memory or skills."""
    from . import memory as _memory
    from . import skills as _skills

    return _skills if "skill" in done else _memory


def undo_last(messages: list[dict]) -> str:
    """Take back the last thing a chat did to a memory or a skill. Returns what that was, or
    nothing when there is none that still holds."""
    for done in (m["_undo"] for m in reversed(messages) if m.get("_undo")):
        if kept_by(done).still_holds(done):
            kept_by(done).undo(done)
            if "skill" in done:
                return f"the skill '{done['skill']}' is as it was before"
            before = done.get("before")
            return f"back to: {before['text']}" if before else f"forgot: {done['now']}"
    return ""


class Learner:
    """Which part of an engine's chat still has to be learned from.

    Kept in the database, by the ids of the user's messages. A pass comes minutes later: the app
    may have been restarted by then, and a message or a chat that was deleted isn't there to read.
    """

    def __init__(self) -> None:
        self.restart()

    def restart(self, _messages: object = None) -> None:
        """Another chat, or another model: what is said from here on is a part of its own."""
        self.part = uuid.uuid4().hex

    def note_turn(self, chat: str, message: str, model: str, tool_calls: int) -> None:
        now = time.time()
        row = storage.get(NAMESPACE, self.part) or {"messages": [], "calls": 0, "tries": 0}
        row["messages"].append(message)
        row["calls"] += tool_calls
        row.update(chat=chat, model=model, at=now)
        storage.put(NAMESPACE, self.part, row, updated_at=now)


def _next_part(model: str, current: str) -> tuple[str, dict, list[dict]] | None:
    """The newest part of a chat with *model* that is worth a pass, and its messages."""
    from . import sessions

    for part, stored in storage.texts(NAMESPACE):
        row = json.loads(stored)
        turns = len(row["messages"])
        enough = LEARN_EVERY_TURNS if part == current else MIN_TURNS_ON_END
        if row["tries"] >= MAX_TRIES or time.time() - row["at"] > KEEP_SECONDS:
            storage.delete(NAMESPACE, part)
        elif row["model"] == model and (turns >= enough or row["calls"] >= SKILL_TOOL_CALLS):
            chat = sessions.load(row["chat"]) or {}
            messages = _turns(chat.get("messages") or [], set(row["messages"]))
            if messages:
                return part, row, messages
            storage.delete(NAMESPACE, part)  # deleted since
    return None


def _turns(messages: list[dict], ids: set[str]) -> list[dict]:
    """Those of the user's messages, each with what came after it."""
    out: list[dict] = []
    wanted = False
    for m in messages:
        if is_turn_start(m):
            wanted = m.get("_id") in ids
        if wanted:
            out.append(m)
    return out


class _Passes:
    """The one thread that learns, for every chat of this process, when nobody needs the model."""

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._replies = 0  # being written right now
        self._quiet_since = time.monotonic()
        self._asked = False
        self._call: hang_up.Call | None = None
        self._stopped = False
        self._engine: Any = None
        self._with: tuple[Any, str, str] = (None, "", "")
        self.thread: threading.Thread | None = None

    def reply_begins(self) -> None:
        with self._changed:
            self._replies += 1
            self._end_pass()

    def reply_ended(self) -> None:
        with self._changed:
            self._replies -= 1
            self._quiet_since = time.monotonic()
            self._changed.notify_all()

    def _end_pass(self) -> None:
        if self._call is not None:
            self._call.hang_up()

    def stop(self) -> None:
        """End a pass under way, at once and for now: its model is needed for something else, or
        it has to leave the memory. What was being read waits for the next reply."""
        with self._changed:
            self._quiet_since = time.monotonic()  # somebody is there
            self._stopped = self._call is not None
            self._end_pass()

    def using(self) -> tuple[Any, str] | None:
        """The client and the model of a pass under way. Also of one that is just about to begin,
        because the model is freed right after a reply: that has to wait for it."""
        with self._changed:
            client, model, _ = self._with
            # Not while a reply is being written, though. It waits for quiet then, and that reply can
            # be waiting for this very model to leave the memory: both waited for ever (Dec 2026).
            at_once = self._asked and not self._replies and _patience(client) <= 0
            return (client, model) if self._call is not None or at_once else None

    def drop(self) -> None:
        """Learn nothing from what was said so far, a pass already under way included.

        For what the user just deleted, or learning switched off. A deleted chat used to get a
        last pass like any that ends, so seconds after "Erase all data" Cagentic knew their name.
        """
        with self._changed:
            self._end_pass()
            for part, _ in storage.texts(NAMESPACE):
                storage.delete(NAMESPACE, part)

    def soon(self, engine: Any, spec: str) -> None:
        """Learn from what is waiting, with the model *engine* has now, once it is quiet."""
        with self._changed:
            self._engine = engine
            self._with = (engine.client, engine.model, spec)
            self._asked, self._stopped = True, False
            self._changed.notify_all()
            if self.thread is None:
                self.thread = threading.Thread(target=self._run, name="cagentic-learn", daemon=True)
                self.thread.start()

    def _run(self) -> None:
        passes = 0
        while True:
            with self._changed:
                while self._replies or self._wait() > 0:
                    passes = 0
                    self._changed.wait(None if self._replies else self._wait())
                self._asked = self._stopped = False
                call = self._call = hang_up.Call()
            try:
                more = self._learn_next(call)
            except Exception:
                more = call.ended  # a message came: it wasn't the pass that failed
                if not more:
                    _log.warning("learning pass failed", exc_info=True)
            passes += 1
            with self._changed:
                self._call = None
                over = not more or passes >= PASSES_AT_ONCE
                if self._stopped or (over and not self._asked):
                    self.thread = None
                    return

    def _wait(self) -> float:
        return self._quiet_since + _patience(self._with[0]) - time.monotonic()

    def _learn_next(self, call: hang_up.Call) -> bool:
        """One pass. Returns whether to look for another part of a chat afterwards."""
        engine, (client, model, spec) = self._engine, self._with
        if not engine.learning_allowed() or not _still_wanted():
            return False
        if self._talked_elsewhere(client):
            return True
        found = _next_part(spec, engine.learner.part)
        if found is None:
            return False
        part, row, messages = found

        def keep(change: Callable[[], dict]) -> dict:
            with self._changed:
                # Another window or the terminal may have deleted it while the model was reading.
                there = storage.text(NAMESPACE, part) and storage.text("sessions", row["chat"])
                return change() if there and not call.ended else {}

        changed: dict | None = {}
        done = False
        try:
            with hang_up.on(call), _while_loaded(client, model, call):
                changed = learn(
                    client,
                    model,
                    messages,
                    user_name=engine.state.user_name,
                    workspace=engine.state.workspace,
                    window=engine.context_window(ask=False),
                    said_at=row["at"],
                    keep=keep,
                    count=lambda usage: engine.count_cost(usage, spec),
                )
            done = not call.ended
        finally:
            with self._changed:
                if done and changed is not None:
                    storage.delete(NAMESPACE, part)
                elif not done and (row := storage.get(NAMESPACE, part)):
                    tried = {**row, "tries": row["tries"] + 1}
                    storage.put(NAMESPACE, part, tried, updated_at=row["at"])
        return changed is not None

    def _talked_elsewhere(self, client: Any) -> bool:
        """Whether it is not quiet after all: the app and the terminal share the engine, and this
        thread only hears of the replies in its own process."""
        newest = next((json.loads(stored) for _, stored in storage.texts(NAMESPACE)), None)
        ago = max(0.0, time.time() - newest["at"]) if newest else QUIET_SECONDS
        if ago >= _patience(client):
            return False
        with self._changed:
            self._quiet_since = time.monotonic() - ago
        return True


def _patience(client: Any) -> float:
    """How long to wait for quiet. Less when the model would be gone by then, as it is five
    minutes after the last reply for somebody who set that."""
    stays = getattr(client, "keep_alive", None)
    if isinstance(stays, str):
        units = {"ms": 0.001, "s": 1, "m": 60, "h": 3600}
        parts = re.findall(r"([\d.]+)(ms|[smh])", stays)
        stays = -1 if stays.startswith("-") else sum(float(n) * units[unit] for n, unit in parts)
    if stays is None or stays < 0:  # for ever
        return QUIET_SECONDS
    return min(QUIET_SECONDS, stays * 2 / 3)


@contextlib.contextmanager
def _while_loaded(client: Any, model: str, call: hang_up.Call) -> Iterator[None]:
    """End the pass when Unload is pressed: Ollama frees a model only when nobody is using it."""
    from .local_models import in_memory

    done = threading.Event()

    def watch() -> None:
        while not done.wait(GLANCE_SECONDS):
            if not in_memory(client, model):
                call.hang_up()
                return

    threading.Thread(target=watch, name="cagentic-learn-watch", daemon=True).start()
    try:
        yield
    finally:
        done.set()


passes = _Passes()
