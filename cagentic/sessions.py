"""Saved conversation sessions on disk.

Each session is JSON at ~/.config/cagentic/sessions/<id>.json with:
    {id, title, model, project, created_at, updated_at, messages: [...]}

The copy in state.sqlite3 is the one that is read; the file is there for an older version.

The app, the terminal and a second window can all have the same chat open, each with its own copy
in memory. So nothing here may assume that its copy is the latest: `save` compares what is stored
with what this copy was read from, and joins the two when somebody else has written in between.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
import re
import stat
import tempfile
import threading
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Any, NamedTuple

from . import cards, processes, projects, reasoning, storage
from .config import _patiently, config_dir
from .fmt import fmt_ago
from .services import transcript
from .services.compact import is_summary, is_turn_start

logger = logging.getLogger(__name__)

# Serializes concurrent saves (gateway thread + REPL autosave) so the
# write-temp-then-replace dance can't interleave and corrupt a session file.
_SAVE_LOCK = threading.Lock()

# Kept with a session in memory, never stored: the text it was read from or last saved as. It
# tells a save whether anyone else has written the chat since, and what they started from.
_BASE = "_stored"

# Stored with a chat for as long as a reply is written in it: which program writes it.
_ANSWERING = "answering"

_TITLE_CHARS = 60
MENTION_RX = re.compile(r'(?<!\S)@(?:"([^"]+)"|(\S*[\\/]\S+))')


def sessions_dir() -> Path:
    d = config_dir() / "sessions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _path(session_id: str) -> Path:
    if not isinstance(session_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", session_id):
        raise ValueError("invalid session id")
    return sessions_dir() / f"{session_id}.json"


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def make(
    model: str,
    title: str | None = None,
    project_id: str | None = None,
    project: dict | None = None,
) -> dict[str, Any]:
    now = int(time.time())
    return {
        "id": new_id(),
        "title": title or "untitled",
        "model": model,
        "project_id": project_id or "",
        "project": project,
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }


def plain_words(text: str) -> str:
    """What was typed, on one line. An attached or mentioned file is written as its path; its name
    says enough."""
    text = re.sub(r"^\s*/research\s+", "", text, flags=re.IGNORECASE)  # how it is to be answered
    text = MENTION_RX.sub(lambda at: re.split(r"[\\/]", at[1] or at[2])[-1], text)
    return re.sub(r"\s+", " ", text).strip()


def derive_title(messages: list[dict]) -> str:
    """The first words of a chat: its name until a model gives it one, or for good when none does."""
    asked = [m for m in messages if m.get("role") == "user"]
    # "/skill" in the terminal puts the steps of a skill in front of the first question.
    m = next((m for m in asked if is_turn_start(m)), asked[0] if asked else {})
    # What the person wrote, without the text of attached files.
    shown = m.get("_display_content")
    raw = shown if isinstance(shown, str) else m.get("content")
    # Content may be a list (tool/assistant payloads), not a str —
    # coerce so re.sub / slicing don't blow up.
    text = plain_words("" if raw is None else str(raw))
    if len(text) > _TITLE_CHARS:
        cut = text[:_TITLE_CHARS]
        if text[_TITLE_CHARS] != " " and " " in cut[_TITLE_CHARS // 2 :]:
            cut = cut.rsplit(" ", 1)[0]
        text = cut.rstrip() + "…"
    return text or "untitled"


def save(session: dict, *, touch: bool = True) -> Path:
    """Store a chat, together with whatever somebody else added to it in the meantime.

    `session` is left holding what was stored, so a caller that keeps the messages elsewhere (the
    engine) must take them back from it.

    `touch=False` is for changes that aren't conversation, like a new name: the list is ordered
    and grouped by when something was last said, and renaming an old chat moved it to today.
    """
    # Sub-second precision: `list_all` orders by this, and whole seconds made
    # two saves in the same second tie — which left `--continue` picking an
    # arbitrary one of them rather than the newest. Older int values still
    # compare correctly against floats.
    if touch or not session.get("updated_at"):
        session["updated_at"] = time.time()
    if session.get("title") in (None, "", "untitled"):
        session["title"] = derive_title(session.get("messages") or [])
    p = _path(session["id"])
    written: list[dict] = []
    rows: list[tuple[str, str, float]] = []

    def change(stored: str | None) -> list[tuple[str, str, float]]:
        written.clear()  # it is asked twice when the database had to be repaired first
        rows.clear()
        base = session.get(_BASE)
        if stored is not None and base is not None and stored != base:
            theirs, before = _read(session["id"], stored), _read(session["id"], base)
            if theirs is not None and before is not None:
                beside = _join(session, before, theirs)
                if beside is not None:
                    written.append(beside)
        written.append(session)
        rows.extend((s["id"], _dump(s), _as_time(s.get("updated_at"))) for s in written)
        return rows

    with _SAVE_LOCK:
        # The database first: it is the copy that is read. The file used to come first, so when
        # another program held that open for a moment (a virus scanner, on Windows) the save
        # failed there and the reply was in neither.
        storage.edit("sessions", session["id"], change)
        session[_BASE] = rows[-1][1]
        for item in written:
            _write_file(_path(item["id"]), item)
    return p


def note(session: dict, **fields: Any) -> None:
    """Change what stands beside the messages of a chat, such as its name, and nothing else of what
    is stored.

    `save` stores the messages of this copy with it, and those are not always the ones to keep:
    while a message is answered again the old answer is only in the store. A new name for the chat
    wrote over it, and was the end of it when the app was closed before the new answer was there.
    """
    session.update(fields)
    noted: list[tuple[dict, str, bool]] = []

    def change(stored: str | None) -> list[tuple[str, str, float]]:
        noted.clear()
        theirs = _read(session["id"], stored) if stored is not None else None
        if theirs is None:
            return []  # nothing is stored of it yet: the first save has all of it
        item = {**theirs, **fields}
        noted.append((item, _dump(item), stored == session.get(_BASE)))
        return [(item["id"], text, _as_time(item["updated_at"])) for item, text, _ in noted]

    with _SAVE_LOCK:
        storage.edit("sessions", session["id"], change)
        for item, text, only_ours in noted:
            if only_ours:  # or the next save takes this for somebody else's change
                session[_BASE] = text
            _write_file(_path(item["id"]), item)


def keep_checklist(session: dict, todos: list[dict]) -> None:
    """Store the checklist of a chat with it: `/todo` was empty when the chat was opened again."""
    if todos:
        session["todos"] = [dict(todo) for todo in todos]
    else:
        session.pop("todos", None)


def checklist_of(session: dict) -> list[dict]:
    todos = session.get("todos")
    lines = todos if isinstance(todos, list) else []
    return [dict(todo) for todo in lines if isinstance(todo, dict) and todo.get("text")]


def answering(session: dict, now: bool) -> None:
    """Note beside a chat that this program is writing a reply in it, or that it has stopped to."""
    if now:
        session[_ANSWERING] = _this_program()
    else:
        session.pop(_ANSWERING, None)


def was_cut_off(session: dict) -> bool:
    """Whether a chat was stored in the middle of a reply by a program that is gone: a crash, or a
    computer that went off. The question stood there without an answer, and without a word about
    why. A reply that the terminal is writing at this moment is not cut off."""
    who = session.pop(_ANSWERING, None)
    if not isinstance(who, list) or len(who) != 2 or not who[1] or who == _this_program():
        return False
    return isinstance(who[0], int) and processes.born(who[0]) != who[1]


@functools.cache
def _this_program() -> list:
    return [os.getpid(), processes.born(os.getpid())]


def _dump(session: dict) -> str:
    kept = {k: v for k, v in session.items() if k != _BASE}
    text = json.dumps(kept, ensure_ascii=False, default=str)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        # Half of an emoji, from a paste or a stream cut in the middle of one. SQLite refuses it,
        # and then nothing said in that chat was saved again.
        text = json.dumps(kept, default=str)
    return text


def _write_file(p: Path, session: dict) -> None:
    data = json.dumps({k: v for k, v in session.items() if k != _BASE}, indent=2, default=str)
    # Unique temp name so concurrent savers can't clobber each other's temp file or race the
    # replace. Session files don't hold secrets, so the default temp perms are fine; the atomic
    # replace is what matters.
    try:
        fd, tmp_name = tempfile.mkstemp(dir=str(p.parent), prefix=f".{p.stem}.", suffix=".tmp")
    except OSError:
        logger.warning("session file not written: %s", p, exc_info=True)
        return
    try:
        # fchmod is POSIX-only; on Windows it raises AttributeError (not
        # OSError), which the handler below wouldn't catch — leaking the fd
        # and temp file. Session files hold no secrets anyway.
        if hasattr(os, "fchmod"):
            os.fchmod(fd, stat.S_IRUSR | stat.S_IWUSR)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        _patiently(lambda: os.replace(tmp_name, p))
    except OSError:
        logger.warning("session file not written: %s", p, exc_info=True)
        try:
            os.unlink(tmp_name)
        except OSError:
            logger.warning("could not clean up temp file %s", tmp_name, exc_info=True)


def _join(ours: dict, before: dict, theirs: dict) -> dict | None:
    """Bring into `ours` what somebody else saved in this chat since we read it as `before`.

    Two copies of a chat used to be written over each other whole: a reply from the terminal, or
    from a second window, was gone as soon as the app saved its older copy.

    Returns a second chat to keep beside this one in the case that can't be joined: both went on
    and one of them also rewrote what the other built on (an edited message, a compaction).
    """
    for key in theirs.keys() - {"id", "messages", "updated_at", _ANSWERING, _BASE}:
        if ours.get(key) == before.get(key):
            ours[key] = theirs[key]
    mine, old, other = (said(s.get("messages") or []) for s in (ours, before, theirs))
    if other in (old, mine):
        return None
    messages, their_messages = list(ours.get("messages") or []), theirs["messages"]
    ours["updated_at"] = max(_as_time(ours.get("updated_at")), theirs["updated_at"])
    if mine == old:
        ours["messages"] = their_messages
        return None
    if mine[: len(old)] == old and other[: len(old)] == old:
        # Both only added. What they agree on is there once: a question stored while its reply
        # was still being written must not come back beside itself.
        agreed = len(old)
        while agreed < min(len(mine), len(other)) and mine[agreed] == other[agreed]:
            agreed += 1
        added, theirs_added = messages[agreed:], their_messages[agreed:]
        # Whichever carries on with the message that is already there belongs right behind it: a
        # tool result, or a reply that was still being written when the other one was stored.
        ours_first = bool(added) and added[0].get("role") != "user"
        tail = added + theirs_added if ours_first else theirs_added + added
        ours["messages"] = their_messages[:agreed] + tail
        return None
    beside = {k: v for k, v in theirs.items() if k != _BASE}
    beside.update(id=new_id(), title=f"{theirs['title']} (other version)")
    return beside


def said(messages: list[dict]) -> list[str]:
    """What was said in a chat, to tell whether two copies of it say the same."""
    return [_key(m) for m in messages]


def _key(message: dict) -> str:
    """What makes two messages the same one. Reasoning is left out: chats saved before it had its
    own field are changed when they are read, and that isn't somebody else's edit."""
    content = message.get("content")
    if message.get("role") == "assistant" and isinstance(content, str):
        content = reasoning.answer_of(content)
    kept = (message.get("role"), content, message.get("tool_calls") or None, message.get("name"))
    return json.dumps(kept, sort_keys=True, default=str)


def _as_time(value: object) -> float:
    try:
        return float(value or 0)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0


def _read(session_id: str, stored: str) -> dict | None:
    """A stored chat with every field in the shape the rest of the app relies on.

    One record that wasn't (`"messages": null`, from a file edited by hand or written by another
    version) made the list raise, and the app can't open without the list.
    """
    try:
        data = json.loads(stored)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    data["id"] = str(data.get("id") or session_id)
    title = data.get("title")
    data["title"] = title if isinstance(title, str) and title.strip() else "untitled"
    messages = data.get("messages")
    data["messages"] = [
        {**m, "content": _flat(m["content"])} if isinstance(m.get("content"), list) else m
        for m in (messages if isinstance(messages, list) else [])
        if isinstance(m, dict)
    ]
    if not isinstance(data.get("updated_at"), (int, float)):
        data["updated_at"] = _as_time(data.get("updated_at"))
    data.setdefault("project", None)
    data[_BASE] = stored
    return _whole_again(data)


def _flat(parts: list) -> str:
    """The text of a message stored as a list of parts, the way the cloud APIs shape it."""
    texts = [p.get("text") if isinstance(p, dict) else p for p in parts]
    return "\n".join(t for t in texts if isinstance(t, str))


def _whole_again(session: dict) -> dict:
    """*session* with the messages that 0.7.0 and older took out of it to make it shorter.

    They put a summary in their place, so a long chat opened in the middle of it, without a word.
    Every message was written to the chat's transcript as well. It goes back above the summary,
    which is what a chat condensed today looks like: shown whole, and the model reads the summary.
    """
    messages = session["messages"]
    if not messages or not is_summary(messages[0]):
        return session
    lines = transcript.read(session["id"])
    kept = [str(m.get("_display_content") or m["content"]) for m in messages if is_turn_start(m)]
    asked = [i for i, line in enumerate(lines) if line.get("role") == "user"]
    # The last place from where on everything was asked that the chat still has. "Go on" may have
    # been said ten times before, and a message that was edited is in the transcript twice.
    for start in reversed(asked if kept else []):
        rest = iter(lines[i]["content"] for i in asked if i >= start)
        if lines[start]["content"] == kept[0] and all(text in rest for text in kept):
            session["messages"] = _from_transcript(lines[:start]) + messages
            break
    return session


def _from_transcript(lines: list[dict]) -> list[dict]:
    """Recorded lines as messages. Every call gets one result, or a provider refuses the chat."""
    out: list[dict] = []
    waiting: list[dict] = []  # calls whose result hasn't come

    def close() -> None:
        while waiting:
            out.append(_result(waiting.pop(0), "(not run)"))

    for line in lines:
        role, content = line.get("role"), line["content"]
        if role == "tool":
            name = str(line.get("name") or "")
            if waiting:
                out.append(_result(waiting.pop(0), content))
            else:  # of a model that calls tools in words
                out.append({"role": "user", "content": f"Tool result for {name}:\n{content}"})
            continue
        if role not in ("user", "assistant"):
            continue
        close()
        if role == "assistant":
            calls = line.get("tool_calls")
            waiting = [c for c in calls if isinstance(c, dict)] if isinstance(calls, list) else []
            if content or waiting:
                out.append({"role": role, "content": content})
                if waiting:
                    out[-1]["tool_calls"] = list(waiting)
            continue
        # Also what Regenerate had replaced: that looks the same as "go on", said twice.
        out.append({"role": role, "content": content})
    close()
    return out


def _result(call: dict, content: str) -> dict:
    function = call.get("function")
    name = function.get("name") if isinstance(function, dict) else call.get("name")
    result = {"role": "tool", "name": str(name or ""), "content": content}
    return {**result, "tool_call_id": call["id"]} if call.get("id") else result


def load(session_id: str) -> dict | None:
    try:
        p = _path(session_id)
    except ValueError:
        return None
    storage.migrate_json_files("sessions", sessions_dir().glob("*.json"))
    stored = storage.text("sessions", session_id)
    session = _read(session_id, stored) if stored is not None else None
    if session is not None:
        return session
    try:
        session = _read(session_id, p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        return None
    if session is not None:
        # Read from the file, so compare the next save with what the database has, if anything.
        session[_BASE] = stored
    return session


def newer(session: dict) -> dict | None:
    """The stored copy of this chat, if somebody else has saved it since we read or saved it."""
    stored = storage.text("sessions", str(session.get("id") or ""))
    if stored is None or stored == session.get(_BASE):
        return None
    return _read(session["id"], stored)


def delete(session_id: str) -> bool:
    try:
        p = _path(session_id)
    except ValueError:
        return False
    # The file first: were it left behind (Windows won't delete one that is open elsewhere), the
    # next start would import it again and the deleted chat would be back.
    existed = p.exists()
    _patiently(lambda: p.unlink(missing_ok=True))
    # The engine's own log of the chat holds every word of it.
    transcript.forget(session_id)
    return storage.delete("sessions", session_id) or existed


def _entry(session_id: str, stored: str) -> dict | None:
    """What the list says about a chat. None when it can't be read."""
    data = _read(session_id, stored)
    if data is None:
        return None
    return {
        "id": data["id"],
        "title": data["title"],
        "model": data.get("model", "?"),
        "project_id": data.get("project_id", ""),
        "project": data.get("project"),
        "workspace": str(data.get("workspace") or ""),
        "updated_at": data["updated_at"],
        "turns": sum(1 for m in data["messages"] if m.get("role") == "user"),
        "stamp": hashlib.blake2b(stored.encode(), digest_size=8).hexdigest(),  # for the search
    }


# Something else in it is another shape: see `storage.summaries`.
_ENTRY_SHAPE = ",".join(_entry("", "{}") or ())


def list_all() -> list[dict]:
    """Every chat with its name and its dates, newest first. What is said in them isn't read."""
    out = [entry for _, entry in _entries()]
    for entry in out:
        del entry["stamp"]
    out.sort(key=lambda s: s["updated_at"], reverse=True)
    return out


def _entries() -> list[tuple[str, dict]]:
    storage.migrate_json_files("sessions", sessions_dir().glob("*.json"))
    rows = storage.summaries("sessions", _ENTRY_SHAPE, _entry)
    return [(key, entry) for key, entry in rows if entry]


# A chart or a question with buttons, as the model writes it into its answer.
_PANEL_RX = re.compile(r"```hud\s*(.*?)(?:```|\Z)", re.DOTALL)
_PANEL_LOOKS_RX = re.compile(r'"(?:panel|type|color|accent|level|trend|url)"\s*:\s*"[^"]*"')
# The last quote may be missing: a panel that was cut off.
_PANEL_SAID_RX = re.compile(r'("(?:[^"\\]|\\.)*"?)(\s*:)?|-?\d[\d.]*')


def _panel_words(panel: re.Match) -> str:
    """The words on a card, without the JSON around them. "title" found every chat with a chart, and
    what was found stood between brackets and quotes."""
    words = []
    for said in _PANEL_SAID_RX.finditer(_PANEL_LOOKS_RX.sub("", panel[1])):
        if said[2]:
            continue  # the name of a field
        try:
            words.append(str(json.loads(said[0], strict=False)))
        except ValueError:
            words.append(said[0].strip('"'))
    return " ".join(words)


def spoken(messages: list[dict]) -> list[tuple[str, str]]:
    """What a person sees when they open this chat, as (role, text).

    Without the text of attached files, tool output, reasoning, and what the app tells the model
    in the user's name.
    """
    # The page's own rules, so that what can be found is what can be seen. Imported here because
    # the gateway imports this module.
    from .gateway import _display_user_content, _visible_user_indices

    visible = set(_visible_user_indices(messages))
    out = []
    for i, m in enumerate(messages):
        if i in visible:
            text = _display_user_content(m)
        elif m.get("role") == "assistant":
            text = reasoning.answer_of(str(m.get("content") or ""))
            text = cards.MARKED_RX.sub("```hud\n", text)
            text = _PANEL_RX.sub(_panel_words, text).strip()
        else:
            continue
        if text:
            out.append((m["role"], text))
    return out


_MARKS_RX = re.compile("[\u0300-\u036f]")


def fold(text: str) -> str:
    """Text as search compares it: capitals, accents and the dot on an i make no difference.
    Lower-casing "İstanbul" leaves a dot behind that no keyboard types, so it was never found."""
    if text.isascii():
        return text.lower()
    flat = unicodedata.normalize("NFKD", text.casefold()).replace("ı", "i")
    return _MARKS_RX.sub("", flat)


class _Chat(NamedTuple):
    entry: dict  # as the list has it, with the stamp of the stored text this was read from
    said: list[tuple[str, str]]  # what `spoken` gives, for the excerpt
    title: str  # the rest is folded
    text: str


# What each chat says. Every key that is pressed is a search, and each one read all the chats again:
# with pictures in sixty of three hundred that was 300 MB, half a second, and as much memory. Now
# only what changed since the last search is read, one chat after the other.
_KNOWN: dict[str, _Chat] = {}
_KNOWING = threading.Lock()  # the next key's search goes on from what this one's has read


def _library() -> list[tuple[str, _Chat, str]]:
    """Every chat, newest first: (id, what it says, the folded name of its project)."""
    names = {p["id"]: " ".join(fold(p["name"]).split()) for p in projects.list_all()}
    out = []
    with _KNOWING:
        rows = _entries()
        for key, entry in rows:
            chat = _KNOWN.get(key)
            if chat is None or chat.entry["stamp"] != entry["stamp"]:
                data = _read(key, storage.text("sessions", key) or "")
                said = spoken(data["messages"]) if data else []
                text = " ".join(fold(" ".join(t for _, t in said)).split())
                chat = _KNOWN[key] = _Chat(
                    entry, said, " ".join(fold(entry["title"]).split()), text
                )
            out.append((key, chat, names.get(str(entry.get("project_id") or ""), "")))
        for gone in _KNOWN.keys() - {key for key, _ in rows}:
            del _KNOWN[gone]
    return out


def search(query: str, limit: int = 50) -> list[dict]:
    """The chats that have every word of *query* in their title, in what was said or in the name
    of their project, those with the words together first, then the newest. Each as `list_all` has
    it, with `said` for `snippets`.

    It used to look for the query in the stored record. So "user" or "content" found every chat,
    a chat was found by what the model had only thought, and a quote or two lines found nothing.
    """
    phrase = " ".join(fold(query).split())
    if not phrase:
        return []
    found = []
    for at, (_, chat, project) in enumerate(_library()):
        if all(w in chat.title or w in chat.text or w in project for w in phrase.split()):
            rank = 0 if phrase in chat.title else 1 if phrase in chat.text else 2
            found.append((rank, at, chat))
    found.sort(key=lambda hit: hit[:2])
    return [{**chat.entry, "said": chat.said} for _, _, chat in found[: max(1, limit)]]


# Every word the chats have, for finding one that was typed with a slip. It only grows, and the
# texts themselves decide what is found, so a word that is gone does no harm.
_WORDS: set[str] = set()
_WORDS_OF: dict[str, str] = {}
_LETTERS_RX = re.compile(r"[^\W\d_]+")


def search_close(query: str, limit: int = 50) -> list[tuple[dict, str]]:
    """What `search` would find had each word been typed without a slip, as (chat, the words it
    has). For when `search` finds nothing: "landlrd" found nothing at all."""
    typed = fold(query).split()
    library = _library()
    for key, chat, project in library:
        if _WORDS_OF.get(key) != chat.entry["stamp"]:
            _WORDS.update(_LETTERS_RX.findall(f"{chat.title} {chat.text} {project}"))
            _WORDS_OF[key] = chat.entry["stamp"]
    words = list(_WORDS)
    options = []
    for word in typed:
        close = [w for w in words if one_slip(word, w)] if len(word) > 3 and word.isalpha() else []
        # The one that starts most like it first: "gitar" is a guitar before it is a sitar.
        close.sort(key=lambda w: (-len(os.path.commonprefix([word, w])), w))
        options.append([word, *close])
    found = []
    for _, chat, project in library:
        texts = (chat.title, chat.text, project)
        meant = [next((w for w in some if any(w in t for t in texts)), "") for some in options]
        if meant and all(meant):
            found.append(({**chat.entry, "said": chat.said}, " ".join(meant)))
        if len(found) >= max(1, limit):
            break
    return found


def one_slip(typed: str, word: str) -> bool:
    """Whether *typed* is *word* with one letter wrong, missing, too many, or swapped with the next.
    The start of a longer word counts too, once enough of it is there to mean it."""

    def same(rest: str, of: str) -> bool:
        return rest == of or (len(typed) > 5 and len(rest) > 2 and of.startswith(rest))

    if len(typed) > len(word) + 1 or (len(typed) < 6 and len(typed) < len(word) - 1):
        return False
    at = 0
    for a, b in zip(typed, word):
        if a != b:
            break
        at += 1
    left, right = typed[at:], word[at:]
    return (
        same(left[1:], right[1:])
        or same(left, right[1:])
        or same(left[1:], right)
        or (left[:2] == right[1::-1] and len(left) > 1 and same(left[2:], right[2:]))
    )


def snippets(
    said: list[tuple[str, str]],
    query: str,
    before: int = 30,
    after: int = 60,
    most: int = 1,
    title: str = "",
) -> list[tuple[str, str]]:
    """Where *query* is said in what `spoken` gave: up to *most* pairs of (role, the words around
    it). Empty when only the title has it.

    From the first message that has all the words, or else from the one with most of them. The
    longest word used to decide alone: "garden week 12" led to week 1, the first to say "garden",
    which the chat's title says too. So what is not in *title* counts first.
    """
    words = fold(query).split()
    known = fold(title)
    said_here = [(role, " ".join(text.split())) for role, text in said]
    fits = [_fit(fold(text), words, known) for _, text in said_here]
    best = max(fits, default=())
    return [
        (role, _excerpt(text, words, before, after))
        for (role, text), fit in zip(said_here, fits)
        if fit and fit == best
    ][:most]


def _fit(text: str, words: list[str], known: str) -> tuple[int, ...]:
    """How well a folded text answers a search: how many of the words it has, those nobody knows
    from the title first, then how many of them stand together. The page does it the same way when
    it opens a chat at what was found (`foundFit`)."""
    here = [w for w in words if w in text]
    if not here:
        return ()
    n = len(words)
    together = next(
        size
        for size in range(n, 0, -1)
        if any(" ".join(words[i : i + size]) in text for i in range(n - size + 1))
    )
    return (sum(w not in known for w in here), len(here), together)


def _excerpt(text: str, words: list[str], before: int, after: int) -> str:
    """The place in *text* where most of the words stand closest together, cut between words."""
    # Folding can make a text longer or shorter ("ß", "é" typed as two characters), so a place in
    # the folded text is not one in the text.
    letters = [text.lower()] if text.isascii() else [fold(char) for char in text]
    flat = "".join(letters)
    places = range(len(text)) if text.isascii() else [i for i, f in enumerate(letters) for _ in f]
    hits = sorted(
        (m.start(), m.end(), word)
        for word in set(words)
        for m in re.finditer(re.escape(word), flat)
    )
    if not hits:
        return ""
    best, place = (0, 0), (0, 0)
    for i, (start, end, _) in enumerate(hits):
        seen: set[str] = set()
        for j in range(i, len(hits)):
            at, to, word = hits[j]
            if at - start > before + after:
                break
            if word not in seen:
                seen.add(word)
                end = max(end, to)
                if (len(seen), start - end) > best:
                    best, place = (len(seen), start - end), (start, end)
    first, last = places[place[0]], places[place[1] - 1] + 1
    start, end = max(0, first - before), min(len(text), last + after)
    if start and text[start - 1] != " ":
        start = text.find(" ", start, first) + 1 or start
    if end < len(text) and text[end] != " ":
        space = text.rfind(" ", last, end)
        end = space if space >= 0 else end
    return ("…" if start else "") + text[start:end].strip() + ("…" if end < len(text) else "")


def fmt_time(ts: int) -> str:
    """Relative time for the /sessions table. Kept as the module's own name
    since callers import it from here; the ladder itself lives in storage."""
    return fmt_ago(ts)
