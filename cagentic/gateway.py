"""The gateway — the desktop app's server, and the way in for everything else.

It runs inside the Cagentic desktop app, whether its window is open or it is
sitting in the tray (`desktop.py`, `desktop_background.py`). There is no
standalone gateway any more: no `--serve`, no login service, no container, and
the terminal never hosts one. The desktop app *is* the gateway.

From that one process it serves:

- the app's own window (pywebview pointed at this server);
- the Chrome extension's side panel, which frames the same page;
- the person's own phone in a browser over Tailscale, opt-in (``gateway.tailscale``,
  Settings > Devices, `tailnet.py`), paired with a short code;
- phones and other devices on the LAN, opt-in (``gateway.lan``), found over
  mDNS (`discovery.py`) and paired the same way (``/token``). Paused, see LAN_PAUSED.

It runs the full agent behind a polished chat UI: the same tools, notes,
reminders, MCP servers and browser control as the terminal REPL, over the same
shared AppState. Each turn streams token-by-token, and tools that need approval
surface an Approve / Deny prompt in the page. Loopback only unless LAN mode is
switched on, and every /api/* request needs the secret token either way.
"""

from __future__ import annotations

import base64
import contextlib
import copy
import errno
import functools
import hashlib
import itertools
import json
import logging
import math
import os
import re
import secrets
import select
import shutil
import socket
import threading
import time
import unicodedata
from collections import deque
from collections.abc import Callable, Collection, Iterable, Iterator
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlparse

from . import (
    background,
    calls_in_words,
    command_utils,
    connections,
    documents,
    hang_up,
    hardware,
    image_engine,
    image_files,
    inbox,
    integrations,
    local_models,
    loopback,
    magnitude,
    magnitude_builds,
    magnitude_verdicts,
    mcp_auth,
    mcp_catalog,
    mcp_config,
    model_hub,
    model_memory,
    model_names,
    ollama_env,
    ollama_log,
    ollama_support,
    paired_devices,
    permissions,
    picture_part,
    plans,
    proactive,
    projects,
    reasoning,
    reminders,
    routines,
    search_services,
    sessions,
    steps,
    storage,
    tailnet,
    tuning,
    versions,
    voice,
    web,
    when,
)
from . import config as _config
from . import learn as _learn
from .browser import bridge_of, extension_origin
from .fmt import fmt_bytes
from .github import whose_token
from .mcp_client import KNOWN, MCPError, MCPManager
from .ollama_client import (
    OllamaError,
    OllamaUnreachableError,
    can_chat,
    known_facts,
    names_of,
    sees_pictures,
)
from .picture_part import loads_size
from .project_scope import command_summaries
from .providers import (
    ACCESS,
    CLOUD,
    OPENAI_URL,
    MissingKeyError,
    WrongKeyError,
    ask_briefly,
    check_cloud,
    cloud_address,
    cloud_key,
    cloud_status,
    connected,
    env_key,
    is_paid,
    is_public,
    look_again,
    looks_like_a_key,
    new_key,
    ollama_host,
    pasted_key,
    save_cloud,
    service_name,
    takes_tools,
)
from .providers import (
    build_client as _build_client,
)
from .providers import (
    list_all_models as _all_models,
)
from .providers import (
    on_this_computer as _on_this_computer,
)
from .providers import (
    parse_model as _parse_model,
)
from .providers import (
    sent_to as _sent_to,
)
from .providers import (
    warm_model_cache as _warm_model_cache,
)
from .read_ahead import ReadAhead
from .replies import Reply
from .services import transcript as _transcript
from .services.compact import (
    SUMMARY_MARKER,
    chat_before,
    digest,
    is_turn_start,
    manage_context,
    summarised_turn,
)
from .state import ChatState
from .token_count import count_messages
from .tool_labels import FOLDED_GROUPS, GROUP_LABELS
from .tools import (
    DEFAULT_GROUPS,
    TOOL_GROUPS,
    active_groups,
    resolve_groups,
    revert_edits,
    widget_call,
)
from .workspaces import WorkspaceError, WorkspacePolicy, in_words

if TYPE_CHECKING:
    from .discovery import ServiceAdvertiser
    from .providers import OnThisComputer

_log = logging.getLogger(__name__)


def _sandbox_windows_enabled(config: object) -> bool:
    from . import sandbox as _sandbox

    return _sandbox.windows_sandbox_enabled(config)


# Why network access can't be switched on from the app for now. Shared by the
# settings page, the web /token and the terminal's /token so they say one thing.
LAN_PAUSED = (
    "Pairing over Wi-Fi is paused: those connections aren't encrypted yet, so anyone on "
    "the same network could read the key. Your phone can open Cagentic over Tailscale, which "
    "is encrypted: turn that on in Settings > Devices."
)

# What comes while the model is still answering. Everything else says that it is done with that.
_WHILE_ASKED = {"delta", "thinking", "plan", "writing", "warn", "model"}
# What works in the background gets the model that replies use when a step of a reply takes longer
# than this many seconds, a command for instance. And after so many in any case: a reply can go on
# asking whether that has come to an end.
LONG_STEP = 2.0
HELD_BACK = 30.0
STILL_WORKING = "Cagentic is still working on the previous message."
# How many seconds a finished reply can still be read, by a page that was told that it is written.
REPLY_KEPT = 60.0
# How many chats that were left still have their to-dos when they are opened again.
LEFT_KEPT = 30
# After how many seconds nobody is expected to sit and wait for a reply any more.
LONG_REPLY = 30.0
# How often a page that hears nothing for a while is sent a sign of life, in seconds.
QUIET = 15.0
# A routine leaves a model on this computer alone until nothing was said for so many seconds.
ROUTINE_QUIET = 180.0
# What a message gets after the last model on this computer was deleted.
NO_MODEL = "No model is selected. Choose or download one first."
# How many seconds a new chat's first reply waits for the chat's name.
TITLE_PATIENCE = 5.0
# And how many a cloud model may go on thinking of one when its reply has ended.
LATE_NAME = 60.0
# A page that shows a chat asks every two seconds while something runs beside it. When none has
# asked for so many after that has ended, the bell says it.
LOOKING = 4.0
# And a routine for a model somebody is using to leave the memory.
ROUTINE_PATIENCE = 2 * 3600.0

# What a message gets that waited for a reply, in a chat that was left.
NOT_ANSWERED = "The reply before this message was stopped or didn't work."
# What Edit, Regenerate and the arrows between versions get for a message that the page still shows
# and the chat no longer has. The page draws the chat again and says this under it.
NOT_IN_CHAT = (
    "This chat was changed in another window. This is how it looks now, so try again here."
)

# Said under a reply that is on the screen and in no file.
NOT_SAVED = (
    "This chat can't be saved right now, so closing Cagentic would lose it. Check that your disk "
    "isn't full, and copy what you want to keep."
)

# What a request gets that isn't carried out. The page shows these as they are.
UNREADABLE = "This didn't arrive complete, so nothing was changed. Try again."
TOO_LONG = "This text is too long to send. Put it in a file and add that instead."
NO_SUCH_ROUTE = "This version of Cagentic can't do that."
REPLY_GONE = "This reply is done. Open the chat again to see it."

# Hostnames we treat as the loopback interface for Host/Origin checks.
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", ""})

# The public site that may ask a visitor's local gateway whether it is running.
# See Gateway.site_origins for what that does and does not grant.
DEFAULT_SITE_ORIGINS = ("https://cagentic.vercel.app",)
_PRESENCE_MAX_MODELS = 50


def _site_origins(raw: object) -> frozenset[str]:
    """Normalise config gateway.site_origins to a set of exact https origins.

    Exact scheme://host[:port] strings only: a wildcard or a path would make
    the allowlist mean something other than what it says, and plain http is
    refused because anyone on the visitor's network could impersonate it.
    """
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return frozenset()
    out: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            continue
        try:
            parsed = urlparse(item.strip())
        except ValueError:
            continue
        if parsed.scheme != "https" or not parsed.hostname or "*" in item:
            continue
        if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
            continue
        port = f":{parsed.port}" if parsed.port else ""
        out.add(f"https://{parsed.hostname.lower()}{port}")
    return frozenset(out)


# The web command catalog is intentionally smaller than the terminal catalog:
# chat save/delete/resend already have dedicated controls, and terminal-only
# Terminal-only commands such as /login have no honest web equivalent.
GATEWAY_COMMANDS: tuple[tuple[str, str, str], ...] = (
    # The hints are read by people in the app's "/" menu, so they say what a
    # command does for the user, in sentence case, not what it toggles inside.
    ("help", "", "Show every command"),
    ("new", "[title]", "Start a new chat"),
    ("clear", "", "Clear this chat"),
    ("retry", "", "Regenerate the last reply"),
    ("model", "[name]", "Show or switch the model"),
    ("models", "", "List the models you can use"),
    ("effort", "[low|medium|high]", "Set how hard the model thinks"),
    ("stream", "[on|off]", "Show replies as they are written"),
    ("tools", "", "List the tools that are on"),
    ("groups", "[enable|disable <name>]", "Turn groups of tools on or off"),
    ("plan", "[on|off]", "Plan first, without changing anything"),
    ("yolo", "[on|off]", "Act without asking you first"),
    ("notes", "[name]", "List your notes, or show one"),
    ("mcp", "[name]", "List connected services, or one's tools"),
    ("name", "[name]", "Show or set your name"),
    ("host", "[url]", "Show or change the Ollama address"),
    ("token", "[off]", "Pair a phone with this computer"),
    ("config", "", "Show the configuration, with secrets hidden"),
    ("set", "<key> <value>", "Change one configuration value"),
    ("diag", "", "Show diagnostics for troubleshooting"),
)


def _newest_first(name: str) -> tuple:
    """GPT-5.5 before GPT-5.2. The alphabet put the oldest first, which is the one Enter picks."""
    parts = re.split(r"(\d+(?:\.\d+)?)", name)  # words at the even places, numbers at the odd ones
    return tuple(-float(part) if at % 2 else part for at, part in enumerate(parts))


_MODEL_GROUPS = ("local", "openai", "anthropic")
_HF_PREFIXES = ("hf.co/", "huggingface.co/")


def ollama_address(typed: str) -> str:
    """The address an Ollama is reached at, from what somebody typed or pasted.

    Raises ValueError for one nothing can connect to, such as a port above 65535. Ollama's own
    pages (".../api/tags", ".../v1") stand for the server they are on. Any other path stays,
    because a proxy may serve Ollama under one.
    """
    from .ollama_client import OllamaClient

    text = typed.strip().strip("\"'").strip()
    if not text:
        return "http://localhost:11434"
    parts = urlparse(text if "://" in text else f"http://{text}")
    if parts.scheme not in ("http", "https") or not parts.hostname or re.search(r"\s", text):
        raise ValueError(text)
    netloc = parts.netloc.rstrip(":")
    path = re.sub(r"/(?:api|v1)(?:/.*)?$", "", parts.path).rstrip("/")
    if parts.scheme == "https" and parts.port is None and not path:
        netloc += ":443"  # The client would add Ollama's 11434, where no https is served.
    return OllamaClient(f"{parts.scheme}://{netloc}{path}").host


_CHAT_GONE = "This chat isn't there any more. Was it deleted in another window?"
# For what needs every reply in its way to be over, when one doesn't end at once.
_NOT_STOPPED = "A reply is still being written and has not stopped yet. Try again in a moment."
# Settings > Personalization > Response style. Like the effort dial, it steers a
# model with no native knob by adding a short section to the system prompt;
# "default" adds nothing, so an untouched install sends the prompt it always did.
RESPONSE_STYLES = ("default", "concise", "detailed")
_RESPONSE_STYLE_PROMPTS = {
    "concise": (
        "Response style: concise. Lead with the answer. Skip preamble, restating the "
        "question, and closing summaries. Keep replies as short as the question allows."
    ),
    "detailed": (
        "Response style: detailed. Explain the reasoning behind the answer, include the "
        "context and examples that help, and give longer answers clear structure."
    ),
}

GATEWAY_COMMAND_NAMES = frozenset(name for name, _args, _hint in GATEWAY_COMMANDS)
_GATEWAY_ARGUMENTS = {name: args for name, args, _hint in GATEWAY_COMMANDS}


def _gateway_help_text(commands: list[dict]) -> str:
    usages = [f"/{c['name']} {c['args']}".rstrip() for c in commands]
    width = max(len(usage) for usage in usages) + 2
    lines = ["Commands:"]
    for usage, command in zip(usages, commands):
        lines.append(f"  {usage:<{width}}{command['hint']}")
    return "\n".join(lines)


def _gateway_usage(name: str) -> str:
    args = _GATEWAY_ARGUMENTS.get(name, "")
    return f"usage: /{name}{f' {args}' if args else ''}"


def _visible_user_indices(messages: list[dict]) -> list[int]:
    """Indices whose user messages are actually rendered in the web chat."""
    return [index for index, message in enumerate(messages) if is_turn_start(message)]


def _name_user_messages(messages: list[dict]) -> None:
    """Give the user's messages ids in a chat saved before the engine did.

    Worked out from the message, so a page that is still open after the app restarted
    asks for the same ones.
    """
    for n, index in enumerate(_visible_user_indices(messages)):
        message = messages[index]
        if not message.get("_id"):
            seed = f"{n}\n{message.get('content')}".encode("utf-8", "replace")
            message["_id"] = hashlib.sha256(seed).hexdigest()[:32]


def _load(engine, messages: list[dict]) -> None:
    """Go on from a saved chat, with a name for each of the user's messages."""
    engine.load_messages(messages)
    _name_user_messages(engine.messages)


def _open_stored(chat: _Chat) -> None:
    """The messages of a chat that was read from the store, for its engine."""
    cut_off = sessions.was_cut_off(chat.session)
    if chat.session.get("messages"):
        _load(chat.engine, chat.session["messages"])
        if cut_off:
            chat.engine.settle_cut_off()


def _last_asked(messages: list[dict]) -> str:
    """The id of the person's last message, "" in a chat without one."""
    visible = _visible_user_indices(messages)
    return str(messages[visible[-1]].get("_id") or "") if visible else ""


def _asked_so_far(messages: list[dict], reply: Reply) -> list[dict]:
    """A chat up to and with the message that *reply* answers. That one may not be in it yet."""
    visible = _visible_user_indices(messages)
    if reply.before is not None:
        known = [messages[i].get("_id") for i in visible]
        after = known.index(reply.before) + 1 if reply.before in known else 0
        if after < len(visible) and (after or not reply.before):
            return messages[: visible[after] + 1]
    return [*messages, {"role": "user", "content": reply.message}]


def _shown_title(session: dict) -> str:
    title = session.get("title")
    return title if title not in (None, "", "untitled") else "New chat"


def _goes_on(messages: list[dict]) -> bool:
    """Whether a message that waited for the last reply can follow it. It was written for a reply
    that comes to its end, and not for one that was stopped or failed."""
    last = messages[-1] if messages else {}
    how = (last.get("ending") or {}).get("how")
    return last.get("role") == "assistant" and how not in ("stopped", "failed")


def _find_user_message(messages: list[dict], index: int, message_id: str = "") -> int | None:
    """Where the message a client means sits, or None when the chat no longer has it.

    By id, which names one message whatever the page shows. Only a client that has no
    ids is answered by position among the visible user messages.
    """
    if message_id:
        return next((i for i, m in enumerate(messages) if m.get("_id") == message_id), None)
    visible = _visible_user_indices(messages)
    return visible[index] if 0 <= index < len(visible) else None


class _GatewayHTTPServer(loopback.Server):
    # Connections that may wait to be answered. It was five: with two windows opening at once some
    # waited a whole second, and Windows turns away what doesn't fit.
    request_queue_size = 128
    on_tailnet = False  # the second one, for the person's phone (see tailnet.Door)


class _Chat:
    """A chat that is in memory: the open one, and every other one that is being answered.

    A reply has all it works with in here, so whatever is opened meanwhile can't get in its way.
    There used to be one engine, for whichever chat was open, and opening another one had to end
    the reply first.
    """

    def __init__(self, session: dict, engine: Any, spec: str) -> None:
        self.session, self.engine = session, engine
        # Held for as long as a reply is written, and by all else that changes the messages.
        self.lock = threading.Lock()
        # The model that was chosen for it. A reply keeps the one it began with, and that is the one
        # it `asked` first: see Gateway._use_chosen_model.
        self.spec, self.client, self.model = spec, engine.client, engine.model
        self.asked = False
        self.emit: Any = None  # what its reply is written to, while there is one
        self.waiting = False  # for its model to be loaded, so nothing is asked yet
        # Replies by models on this computer take turns: see Gateway._ahead_of. `place` says since
        # when this one is at work, 0 while there is none, and it `rests` while it waits for the
        # person. `behind` is the chat that comes first, for as long as this one waits for it, and
        # `held_up` is when that began.
        self.place = 0
        self.rests = False
        self.behind: _Chat | None = None
        self.held_up = 0.0
        self.drawing = False  # a step makes a picture, for which its model left the graphics card
        self.drew = False  # and it has to come back before it is asked again
        self.free = 0.0  # since when a step of its reply is at work, 0 while its model is needed
        self.saved_mark: tuple[list[str], str, str] = ([], "", "")  # as it was last stored
        # Where it began, to see that it was moved, and the folder it should have.
        self.opened_in: Path = engine.state.workspace
        self.missing_folder = ""
        self.deleted = False
        self.naming: _Naming | None = None  # beside its reply
        # What it is called while no model has named it: its first words. "" when it needs no name,
        # has one, or the model has used up its tries (see `_name_later`).
        self.unnamed = ""
        self.name_tries = 0
        # The name it got while only something short was said, which a longer message may change.
        self.named_early = ""
        self.spoken = False  # the message being answered was said aloud: see voice.py

    @property
    def id(self) -> str:
        return str(self.session.get("id") or "")


class _Naming(threading.Thread):
    """A model on its way to a name for a new chat. *give* is handed it as soon as it is there."""

    late = False  # the reply has ended: whoever took this over gives the name (`_name_later`)

    def __init__(
        self, ask: Callable[[], str], give: Callable[[str, _Naming], None] | None = None
    ) -> None:
        super().__init__(name="cagentic-chat-title", daemon=True)
        self._ask, self._give = ask, give
        self.title = ""
        self.call = hang_up.Call()
        self.until = time.monotonic() + TITLE_PATIENCE
        self.start()

    def run(self) -> None:
        with hang_up.on(self.call):
            self.title = self._ask()
        if self._give is not None:
            self._give(self.title, self)


class _Stream:
    """Server-sent events for one page: call it to send one."""

    def __init__(self, handler: _Handler) -> None:
        self._handler = handler

    def __call__(self, kind: str, data: dict) -> None:
        self.send(json.dumps({"kind": kind, "data": data}))

    def send(self, event: str) -> None:
        self._write(f"data: {event}\n\n")

    def ping(self) -> None:
        """An SSE comment, which every client skips. Only something that is sent finds out that a
        computer on the network is gone, when it went without a word."""
        self._write(": waiting\n\n")

    def _write(self, text: str) -> None:
        try:
            self._handler.wfile.write(text.encode("utf-8"))
            self._handler.wfile.flush()
        except OSError:
            raise _ClientGone()

    def gone(self) -> bool:
        """Whether the page has closed the connection. It sends nothing after its request, so
        whatever there is to read is the end of it."""
        connection = self._handler.connection
        try:
            readable, _, _ = select.select([connection], [], [], 0)
            return bool(readable) and not connection.recv(1, socket.MSG_PEEK)
        except OSError:
            return True
        except ValueError:  # select() takes no more than so many connections
            return False


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


class _ClientGone(Exception):
    """Raised when the browser hangs up mid-stream."""


class _NoReply(OllamaError):
    """There won't be an answer to this message, and why, in words for the person."""

    def __init__(self, text: str, code: str = "other") -> None:
        super().__init__(text, retry=False)
        self.code = code


class _Refused(Exception):
    """A request that isn't carried out. The text is what the person reads, and *code* tells the
    page about one that it can deal with itself."""

    def __init__(self, status: int, text: str, code: str = "") -> None:
        super().__init__(text)
        self.status, self.code = status, code


def _in_plain_words(exc: Exception) -> str:
    """What the person reads when something failed that nobody had foreseen."""
    if cannot_save := storage.cannot_save(exc):
        return cannot_save
    if isinstance(exc, storage.InUse):
        return str(exc)
    return (
        "Something went wrong in Cagentic. Try again. If it keeps happening, close Cagentic and "
        "open it again."
    )


from .engine import (
    _MAX_IMAGE_BYTES,
    SENT_IN_PART,
    SMALL_WINDOW,
    _calls_of,
    _extract_plan,
    normalize_messages_for_api,
    without_plans,
)

_STEP_RX = re.compile(r"<step\s+\d+(?:\s*/\s*\d+)?\s*>", re.IGNORECASE)

# Browser attachments live inside the workspace so the existing @path mention
# pipeline can read them back; see Gateway.save_upload.
UPLOAD_DIR = ".cagentic/uploads"
_UPLOAD_FOLDERS = "upload_folders"  # in the store: every folder that has one of those
_WORKED_IN = "worked_in"  # in the store: the folders Cagentic worked in before this one
_UNSEEN = "chats_unseen"  # in the store: the chats with a reply that no window has shown yet
MAX_UPLOAD_BYTES = 16 * 1024 * 1024
_PICTURE_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}
_IMAGE_SUFFIXES = set(_PICTURE_TYPES)
# Letters of every alphabet stay: "ödev şeması.xlsx" came back from a reload as "_dev_emas_.xlsx".
_UNSAFE_NAME_RX = re.compile(r"[^\w .()&,+-]+")
# Names that Windows keeps for devices, with any extension.
_DEVICE_NAME_RX = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)(\.|$)", re.I)
# An @path in a message, quoted when it holds spaces: the pattern the page writes and reads.
_MENTION_RX = re.compile(r'(?<!\S)@(?:"([^"]+)"|(\S+))')


def _safe_upload_name(name: str) -> str:
    """Reduce a browser-supplied filename to something safe to join onto a path.

    Deliberately strict rather than clever: strip every directory component,
    collapse anything but letters, digits and a few harmless marks, and refuse
    names that are only dots. `_resolve_contained` is still the real boundary —
    this just means a hostile name never gets that far.
    """
    base = str(name or "").replace("\\", "/").split("/")[-1].strip()
    # A Mac spells "ö" as "o" and two dots, which are not a letter.
    base = _UNSAFE_NAME_RX.sub("_", unicodedata.normalize("NFC", base)).strip("._ ")
    if _DEVICE_NAME_RX.match(base):
        base = "_" + base
    # Cut from the middle: the end says what kind of file it is.
    return base if len(base) <= 120 else base[:100].rstrip() + base[-20:]


def _percent(row: dict) -> int:
    """How much of a download is here; 100 only when it is ready."""
    return min(99, 100 * int(row["completed"]) // int(row["total"])) if row["total"] else 0


def _upload_kind(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in _IMAGE_SUFFIXES:
        return "image"
    if documents.is_document(path):
        return "document"
    return "text"


_NAME_IT = (
    "Give this conversation a short title: 3-6 plain words, no quotes, no trailing punctuation. "
    "Reply with the title only, in the same language as the conversation."
)
# A chat that begins with "hi" is named by a later message, up to the sixth.
_STILL_NEW = 6
# After how many replies a model that never finds a name is no longer asked for one.
NAME_TRIES = 3


def _says_little(message: str) -> bool:
    """Whether a message is too short to name a chat after: "hi", "you there?", only a file."""
    without_files = sessions.MENTION_RX.sub("", message).strip()
    # Chinese and Japanese put no spaces between their words.
    signs = len(re.findall(r"[\u3040-\u30ff\u3400-\u9fff]", message))
    return not without_files or (
        len(message.split()) <= 3 and len(without_files) <= 24 and signs <= 5
    )


def _same_words(one: str, other: str) -> bool:
    return re.findall(r"\w+", one.casefold()) == re.findall(r"\w+", other.casefold())


def _first_words(message: str) -> str:
    return sessions.derive_title([{"role": "user", "content": message}])


_EMPHASIS = re.compile(
    r"(^|[^\w*/\\])(\*{1,3}|_)(?=[^\W_]|[\"'“(])([^*]*?[^\s*])\2(?![\w*/])",
)


# What a small model puts in front of the title it was asked for.
_HERE_IT_IS = re.compile(
    r"^(?:(?:sure[,!.]?|here['’]?s|here is|an?|the|your|short|chat|conversation|suggested)\s+)*"
    r"(?:title|titel|titre|título|titolo|başlık)"
    r"(?:\s+for\s+(?:this|the|your|our)\s+(?:chat|conversation))?\s*[:：]\s*",
    re.IGNORECASE,
)


def _as_title(text: str) -> str:
    """The chat title in a model's reply; "" when what it wrote isn't one."""
    line = ""
    for line in text.splitlines():
        # A model often answers in Markdown even when asked for plain words, and
        # "**Binary search**" then sat in the sidebar with its asterisks. Only marks go, though:
        # "Fix my_file_name.py" was called "Fix myfilename.py" (the page's `plainTitle` is the same).
        line = re.sub(r"^\s*(?:#{1,6}|[-*+>])\s+|`+", "", line).strip()
        # "Title: A lighthouse", or "Title:" on a line of its own, which was the name then.
        line = _HERE_IT_IS.sub("", _EMPHASIS.sub(r"\1\3", line)).rstrip(".,;:").strip()
        if line:
            break
    if not re.search('["“”]', line[1:-1]):  # around all of it, not around its first word
        line = line.strip("\"'“”").rstrip(".,;:").strip()
    # Asked for 3-6 words. A template that ignores "don't think" answers with the start of its
    # reasoning, unmarked: "Okay, the user is asking for the capital of France. I need t".
    return line if len(line.split()) <= 10 and len(line) <= 80 else ""


class _ReplyRecord:
    """What a reply put on screen beside the model's own words, kept with the chat.

    Notes and the time spent thinking were drawn from the stream and lived only in the open page,
    so a chat opened again had lost them. They are stored on the message they followed, under
    keys normalize_messages_for_api drops: no model reads them.
    """

    def __init__(self, engine) -> None:
        self._engine = engine
        self._arriving = False  # part of a message is on screen, and not in the chat yet
        self._held: list[dict] = []
        self._before = self._last()
        self._before_text = (self._before or {}).get("content")

    def _last(self) -> dict | None:
        # System messages are not saved with the chat, so nothing can be kept on one.
        return next((m for m in reversed(self._engine.messages) if m.get("role") != "system"), None)

    def _keep(self, *notes: dict) -> None:
        last = self._last()
        if last is self._before and (last or {}).get("content") == self._before_text:
            return  # a hook refused the message: a note must not land on the reply before it
        if notes and last is not None:
            last.setdefault("_notes", []).extend(notes)

    def note(self, kind: str, data: dict) -> None:
        """Take one event of the turn, before the page gets it."""
        if kind in ("info", "warn"):
            if data["text"] == SENT_IN_PART or data.get("topic") == "attached" or "wait" in data:
                # The message itself shows it: read in part, or the files it came with. Or it is
                # about the moment: a pause that is over by the time anybody reads this.
                return
            note = {key: data[key] for key in ("text", "topic") if data.get(key)}
            if self._arriving and not data.get("restart"):
                self._held.append(note)  # it belongs below what is arriving
            else:
                self._keep(note)
        elif kind in ("user", "delta") or (kind == "thinking" and data.get("delta")):
            self._arriving = True
        else:
            self.close()
            if kind == "done":
                messages = self._engine.messages
                asked = next(iter(_visible_user_indices(messages)[-1:]), 0)
                data["thinking_ms"] = sum(m.get("thinking_ms") or 0 for m in messages[asked:])

    def close(self) -> None:
        """What was arriving is in the chat now, and so are the notes about it."""
        self._arriving, held, self._held = False, self._held, []
        self._keep(*held)


def _clean(text: str) -> str:
    text = without_plans(reasoning.answer_of(text))
    text = _STEP_RX.sub("", text)
    return text.strip()


def _display_user_content(message: dict) -> str:
    """Return user-authored text without provider-only attachment expansion.

    New turns retain ``_display_content``. The fallback also protects sessions
    saved before that metadata existed by trimming the generated ``--- @file``
    blocks that ``process_user_input`` appended after the original prompt.
    """
    display = message.get("_display_content")
    if isinstance(display, str):
        return display.strip()
    content = str(message.get("content") or "").strip()
    for match in re.finditer(r"\n\n--- @[^\n]+---(?:\n|$)", content):
        header = match.group(0)
        if (
            " lines total)" in header
            or "(image attached)" in header
            or "(image too large or unreadable)" in header
            or "(read failed:" in header
        ):
            return content[: match.start()].strip()
    return content


def _attachments(text: str, uploads: dict) -> list[dict]:
    """The files a message was sent with, by the names and sizes they had when it was sent.

    The path holds only a name that is safe on disk: "Ödev taslağı.docx" came back from a
    reload as "_dev_tasla__.docx".
    """
    found = []
    for match in _MENTION_RX.finditer(text):
        path = match.group(1) or match.group(2)
        if f"{UPLOAD_DIR}/" in path:
            upload = uploads.get(path) or {"name": path.rsplit("/", 1)[-1]}
            found.append({"path": path, "size": 0, "kind": "file", **upload})
    return found


def _tool_details(
    tool_calls: list[dict], messages: list[dict], start: int, edits: Collection[str] = ()
) -> list[dict]:
    """Pair an assistant message's stored tool_calls with the result
    messages recorded right after it, in call order.

    Results are stored as {"role": "tool", "name": ..., "content": ...} or
    user messages of the form "Tool result for <name>:\\n<result>". Returns
    one {name, summary, ok, first_line} dict per call; ok is None when no
    result was found (e.g. the turn was aborted mid-call). A call the loop
    guard dropped is left out: it never ran, and the live page never showed it.
    One that Stop came before did stand there, and it says so. *edits* are the
    changes to files that can still be undone.
    """
    from . import tool_labels
    from .engine import _summarize_args
    from .tools import canonical_name, tidy_arguments

    # Tool name, result text, whether it ran, and what it did to a memory or a skill, or a file.
    results: list[tuple[str, str, bool, dict | None, str]] = []
    for m in messages[start : start + len(tool_calls) * 2]:
        role = m.get("role")
        content = m.get("content") or ""
        ran = not m.get("_unrun") or content.endswith(steps.STOPPED)
        if role == "tool":
            results.append((m.get("name", "?"), content, ran, m.get("_undo"), m.get("_edit", "")))
        elif role == "user" and content.startswith("Tool result for "):
            header, _, rest = content.partition("\n")
            called = header[len("Tool result for ") :].rstrip(":")
            results.append((called, rest, ran, m.get("_undo"), m.get("_edit", "")))
        elif role == "system":
            continue  # loop-steering notes interleave with results
        else:
            break  # next conversation turn — stop pairing

    details = []
    for tc in tool_calls:
        fn = tc.get("function") or {}
        name = fn.get("name", "?")
        args = fn.get("arguments") or {}
        if isinstance(args, str):  # OpenAI-style JSON-encoded arguments
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        ok = None
        first_line = result = ""
        ran, undo, edit = True, None, ""
        for j, (rname, result, ran, undo, edit) in enumerate(results):
            if rname == name:
                ok = not result.startswith("ERROR")
                first_line = result.splitlines()[0][:300] if result else ""
                results.pop(j)
                break
        else:
            undo, edit = None, ""
        if ok is not None and not ran:
            continue
        # Under the names the live row had: "Ran command" for a call to `bash` too, and the file
        # that was read for a call that had `file` instead of `path`.
        tool, args = canonical_name(name), tidy_arguments(name, args)
        about = _summarize_args(tool, args)
        detail: dict[str, Any] = {
            "name": name,
            **tool_labels.words(tool),
            "summary": about,
            "ok": ok,
            "first_line": first_line,
        }
        if ok is not None:
            detail |= steps.told(tool, args, result, about)
        if undo:
            # False once the memory or the skill has been changed again since.
            detail["undo"] = undo if _learn.kept_by(undo).still_holds(undo) else False
        if edit in edits:
            detail["edit"] = edit
        # What these two put on the page besides their row. The stream sends it as an event of
        # its own; a chat opened again has only the call to rebuild it from.
        if name == "show_widget" and ok and first_line.startswith("OK: displayed"):
            detail["widget"] = dict(zip(("type", "title", "data"), widget_call(args)))
        elif name == "ask_user_question" and not first_line.startswith("ERROR: no terminal"):
            detail["question"] = {
                "question": str(args.get("question") or args.get("prompt") or args.get("q") or ""),
                "answer": result if ok else "",
            }
        elif name == "exit_plan_mode" and args.get("plan"):
            detail["plan"] = {"text": str(args["plan"]), "approved": bool(ok)}
        details.append(detail)
    return details


def _written_call(messages: list[dict], start: int, content: str) -> tuple[list[dict], str]:
    """The tool call a model without tool support wrote into its text, and the rest of the text.

    Only when the next message is a result: the same JSON in an answer is part of the answer.
    """
    following = next((m for m in messages[start:] if m.get("role") != "system"), {})
    if following.get("role") == "user" and str(following.get("content") or "").startswith(
        "Tool result for "
    ):
        found, rest = calls_in_words.find(content, native=False)
        if found:
            return [{"function": {"name": n, "arguments": a}} for n, a in found], rest
    return [], content


# Taught to the gateway's engine only — lets the model draw a card by writing a
# fenced ```hud block of JSON. The page draws it in the reply, where the block
# stands, and strips the block from the text. Purely optional sugar — plain
# replies still work — but it makes the interface feel alive.
_HUD_INSTRUCTIONS = """=== Cards in your reply ===
Besides your normal reply, you MAY draw cards by writing one or more
fenced code blocks with the language tag `hud`, each containing a single JSON
object. Begin each with ```hud, not with ```json.
A card appears in your reply at the place where you write its block.
Use them when a visual would help — comparisons, status, search hits,
images, locations, key numbers, charts. A card takes the place of that part of
the text: never say the same in words as well.

Card schemas (pick the type that fits; all fields optional except shown):
  {"panel":"stats","title":"...","items":[{"label":"...","value":"..."}]}
  {"panel":"metric","title":"...","value":"42","unit":"%","sub":"...","trend":"up|down|flat"}
  {"panel":"list","title":"...","items":["...","..."]}
  {"panel":"table","title":"...","columns":["A","B"],"rows":[["1","2"],["3","4"]]}
  {"panel":"image","title":"...","url":"https://...","caption":"..."}
  {"panel":"web","title":"...","results":[{"title":"...","url":"https://...","snippet":"..."}]}
  {"panel":"alert","level":"info|warn|critical","title":"...","text":"..."}
  {"panel":"progress","title":"...","items":[{"label":"...","pct":75}]}
  {"panel":"map","title":"...","lat":34.05,"lon":-118.24,"label":"..."}
  {"panel":"bar","title":"...","unit":"...","labels":["Jan","Feb"],"values":[42,87]}
  {"panel":"line","title":"...","unit":"...","labels":["Mon","Tue"],"datasets":[{"label":"CPU","values":[30,80]}]}
  {"panel":"pie","title":"...","labels":["A","B","C"],"values":[40,35,25]}

Interactive cards let the user answer with a click; their choice is sent
back to you as a reply:
  {"panel":"actions","title":"...","buttons":[{"label":"Yes, proceed","prompt":"Yes, go ahead"},{"label":"Cancel","prompt":"Cancel that"}]}
  {"panel":"choices","title":"...","prompt":"I choose ","options":["Red","Green","Blue"]}
  {"panel":"form","title":"...","fields":[{"name":"city","label":"City","placeholder":"e.g. Paris"}],"submit":"What's the weather in {city}?","button":"Check"}
  {"panel":"checklist","title":"...","items":["First step","Second step","Third step"]}

Rules:
- Write `hud` blocks ONLY for things worth visualizing. Most replies need none, and
  small talk never does.
- Each block = exactly one JSON object, valid JSON, double quotes.
- Use charts (bar/line/pie) for numeric comparisons, trends, and distributions.
  They are drawn in shades of grey; add "color":"#rrggbb" only if the user asks for one.
- Use interactive cards when you want the user to pick, confirm, or fill in
  something — clicking a button/choice or submitting a form sends that text
  back to you as their next message, so phrase prompts as the user would reply.
- For `form`, the `submit` string is a template; {name} placeholders are filled
  with the matching field values when the user submits.
- After tool calls that return structured data, a matching card is a nice touch.
- Still write a brief natural-language reply alongside the cards.
"""


# Long enough for any real procedure; a runaway file is cut rather than shipped
# whole to the Settings page on every open.
_SKILL_STEPS_CHARS = 6000


_URL_SIGN_IN = re.compile(r"://[^/\s@]+@")


def _without_keys(value: object, kind: str) -> object:
    """An MCP server's or a hook's command or address, for a file that promises to hold no keys.

    A key can be any argument or any part of an address, so only the program and the host are
    named.
    """
    if kind == "url":
        try:
            return urlparse(str(value)).hostname or "(left out)"
        except ValueError:  # not an address: written by hand
            return "(left out)"
    words = value if isinstance(value, list) else str(value or "").split()
    if kind == "args" or not words:
        return "(left out)" if words else value
    return str(words[0]) + (" (the rest is left out)" if len(words) > 1 else "")


def _changed_at(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _skill_steps(path: object) -> str:
    """The instructions of a skill file, without its front matter."""
    from . import skills as _skills

    try:
        text = Path(str(path)).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    _fields, body = _skills.parse_front_matter(text)
    body = body.strip()
    return body if len(body) <= _SKILL_STEPS_CHARS else body[:_SKILL_STEPS_CHARS].rstrip() + "\n\n…"


def _spec_for(client: Any, model: str) -> str:
    """A local model as it is chosen, from the client that talks to its engine."""
    from .magnitude_client import MagnitudeClient

    return f"{local_models.PREFIX}{model}" if isinstance(client, MagnitudeClient) else model


def _model_on_file() -> str | None:
    """The chosen model as config.json has it now, "" for none, None when that can't be read."""
    try:
        stored = json.loads(_config.config_path().read_bytes())
    except (OSError, ValueError):
        return None
    return str(stored.get("model") or "").strip() if isinstance(stored, dict) else None


def client_problem(provider: str, exc: Exception, cfg: dict) -> str:
    """Why no model of *provider* can be used, as a sentence for the page."""
    if isinstance(exc, MissingKeyError):
        return f"{service_name(cfg, provider)} needs an API key. Add it in Settings > Models."
    return str(exc)


class Gateway:
    def __init__(self, agent, config: dict, port: int = 8700) -> None:
        self.agent = agent
        self.config = config
        self.port = port
        self.requested_port = port
        self.port_fallback = False
        self.start_notice: str | None = None
        # What is wrong with the settings this run started with, as a sentence. The window shows it.
        self.start_problem = ""
        self._server: _GatewayHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.error: str | None = None
        configured_model = str(config.get("model") or "").strip()
        _, configured_name = _parse_model(configured_model)
        # The model that answers next in the open chat. What new chats begin with is another
        # thing: the person's own last choice, which is `default_model`.
        model_spec = (
            agent.state.active_model_spec
            or (configured_model if configured_name and configured_name == agent.model else None)
            or agent.model
        )
        if model_spec and not configured_model:
            _config.set_for_this_run(config, "model", model_spec)
        self._model_seen_on_file = _model_on_file()
        self._answered_by: dict[str, tuple[float, str]] = {}  # by chat: see _models_used
        _warm_model_cache(config)

        # Per-process secret required on every /api/* request. Bound to
        # localhost only, but this token defends against other local users
        # and (with the Host/Origin checks) against DNS-rebinding / CSRF.
        # A stable token can be pinned via config gateway.token so paired
        # clients survive gateway restarts.
        raw_gw_cfg = config.get("gateway")
        gw_cfg = raw_gw_cfg if isinstance(raw_gw_cfg, dict) else {}
        raw_token = gw_cfg.get("token")
        pinned = raw_token.strip() if isinstance(raw_token, str) else ""
        self.token = pinned or secrets.token_urlsafe(32)
        # Set by the desktop app on a Mac and on Linux: its window's page may use eval (see
        # _CSP_DESKTOP_EVAL).
        self.desktop_shell_eval = False

        # A pairing window is opened deliberately (/token) and closes on the
        # first success, after five wrong codes, or on expiry — whichever comes
        # first. The code is only ever a bearer of the real token, never a
        # credential in its own right.
        self._pair_lock = threading.Lock()
        self._pair_code: str | None = None
        self._pair_expires_at = 0.0
        self._pair_attempts = 0
        # Wrong guesses per client address. Five from one address used to close
        # the window for everyone, so anyone else on the Wi-Fi could burn a
        # pairing the person had just opened (checklist audit, gap 10). Now an
        # address is cut off after five and the window survives, up to a total
        # that still keeps the six-digit space out of reach.
        self._pair_attempts_by_client: dict[str, int] = {}
        self.advertiser: ServiceAdvertiser | None = None

        # Opt-in LAN exposure (config gateway.lan=true): binds all interfaces
        # so other machines on the network can connect. Every /api/* request
        # still requires the secret token — set gateway.token and enter it on
        # the device. Off by default: loopback only.
        raw_lan = gw_cfg.get("lan", False)
        self.lan = raw_lan if isinstance(raw_lan, bool) else False

        # The interface follows `lan` and nothing else. A separate bind override
        # existed only for the container image, which is gone; leaving it would
        # be a way to listen on every interface without the LAN opt-in.
        self.bind = "0.0.0.0" if self.lan else "127.0.0.1"

        # The one other address it may listen on, while that is switched on.
        self._computers_lock = threading.Lock()
        self._computers: tuple[float, list[dict[str, str]]] = (-60.0, [])  # when asked, and found
        self.tailnet = tailnet.Door(
            self._listen_on_tailnet,
            lambda address: tailnet.leads_here(address, self.port),
            self._listen_for_tickets,
        )
        self._tickets: dict[str, tuple[str, float]] = {}  # see _TicketHandler
        self._tickets_lock = threading.Lock()

        # Websites allowed to ask "is Cagentic running here?" (GET /api/presence)
        # from a visitor's browser — the cagentic.vercel.app page uses it to hand a
        # visitor who already has Cagentic straight to this local UI. They get
        # that one read-only answer and nothing else: every other route keeps
        # the localhost-only Origin check and the secret token, so an allowed
        # site can never drive the assistant. An empty list turns it off.
        self.site_origins = _site_origins(gw_cfg.get("site_origins", DEFAULT_SITE_ORIGINS))

        # Restore the persisted effort dial (set live via /api/effort).
        effort = str(config.get("effort") or "").strip().lower()
        if effort in ("low", "medium", "high"):
            agent.state.update(effort=effort)

        self._errands: set[hang_up.Errand] = set()  # what makes way for replies, see `_errand`
        self._places = itertools.count(1)  # see _Chat.place
        # The chats that have asked a model on this computer and wait for all of its answer.
        self._line: list[_Chat] = []
        self._line_lock = threading.Lock()
        # Models that aren't asked for a chat's name before the reply, but after it.
        self._slow_to_name: set[str] = set()
        self._naming_late: set[str] = set()  # the chats that are being named after their reply
        self._named_late = 0  # how many have been, for the page: see `beside`
        self._last_reply = 0.0  # when one ended, whichever chat it was in
        self._quitting = False
        # Held while a scheduled routine runs; separate from the turn lock so a
        # routine never makes chat answer "still working" (see
        # _run_proactive_routine), but still visible to is_busy.
        self._routine_lock = threading.Lock()
        self._routine_waits: dict[str, float] = {}  # since when, by id: see _routine_may_load
        self._routine_id = ""  # which one is running
        self._routine_stop = threading.Event()  # set to end it, and its call hung up
        self._routine_call = hang_up.Call()
        # The last reply of each chat, by the chat's id: the one being written, and for a little
        # while the one that is done, because a page can have asked for it just before.
        self._replies: dict[str, Reply] = {}
        self._replies_lock = threading.Lock()
        # What a page has shown to a person: finished replies and cards that wait, by their ids.
        self._noticed: set[str] = set()
        # Replies that were stopped before their message got here, see `abort_generation`.
        self._stopped: deque[str] = deque(maxlen=50)
        self._names: deque[str] = deque(maxlen=500)  # of the replies that were begun
        self._github_refused = ""  # why the account on this computer couldn't be used
        self._search_said: str | None = None  # "" worked, or why not; None is not asked yet
        self._github_said: dict[str, str] = {}  # about the token saved last: see _use_github_token
        self._connecting: list[hang_up.Call] = []  # calendars and mailboxes: see change_account
        self._late_dials: set[str] = set()  # changed during a reply, and used from its end on
        # Holds a chosen model together with its client, and with the start and end of a reply.
        self._model_lock = threading.RLock()
        self._default_workspace = agent.state.workspace.resolve()
        self.workspace_policy = WorkspacePolicy.from_config(config, self._default_workspace)
        self.proactive_monitor = proactive.ProactiveMonitor(
            config,
            browser_connected=self._browser_connected,
            on_routine=self._run_proactive_routine,
        )
        # Model downloads (the model browser). They run on their own threads so
        # a pull survives the dialog — and the browser tab — that started it.
        self.pulls = model_hub.ollama_downloads(
            lambda: _build_client(self.config, "ollama"),
            on_change=self._refresh_model_list,
            on_ready=self._choose_if_first,
            ensure_ollama=self._ensure_ollama_running,
            unused=self._memory_unused,
            first=lambda: not self._model_spec,
            closes="Cagentic",
        )
        self._restarting_ollama = threading.Lock()
        self.pulls.recall()
        self.images = image_files.Files()
        self.images.clean_up()
        self.voice = voice.Voice()
        self.voice.files.clean_up()
        self.model_memory = model_memory.ModelMemory(
            self._ollama_client,
            make_room=lambda hold, turn: self._make_room("ollama", hold, turn),
            answering=self._in_use,
            start_ollama=self.start_ollama,
        )
        # The same two for the models Magnitude runs. The page sees one of each: see local_models.
        # What is installed, for pages that only mark it and don't wait for a slow engine.
        self._here = model_memory.Latest(lambda: _on_this_computer(self.config, hurry=True))
        # What Ollama has said about kinds of model, for lists that must not wait for it, and
        # whoever asks it about the others.
        self._kinds = model_memory.Latest(
            lambda: ollama_support.known_kinds(_build_client(self.config, "ollama"))
        )
        self._asking = ollama_support.Asking(
            lambda: _build_client(self.config, "ollama"), self._ollama_rests
        )
        self._listings = model_hub.Listings()  # the same for how big the files of a search are
        self.big_pulls = local_models.Downloads(
            on_change=self._refresh_model_list,
            on_ready=self._choose_if_first,
            fallback=self._pull_with_ollama,
            closes="Cagentic",
        )
        self.big_pulls.recall()
        self.big_memory = local_models.Memory(
            make_room=lambda hold, turn: self._make_room("magnitude", hold, turn),
            answering=self._in_use,
        )
        self._what_runs = model_memory.Latest(self._ask_what_runs)
        self._ahead = ReadAhead()

        # Permission prompt bridge. Each prompt gets a unique id; the client
        # must echo that id back when answering, so a stale/duplicate answer
        # can't resolve a different prompt (avoids the old set-before-clear
        # race on a single process-global answer).
        self._perm_cv = threading.Condition()
        # prompt_id -> the engine whose turn is waiting on it. Two chats can each have one
        # open, and stopping the one must not answer for the other.
        self._perm_pending: dict[str, object] = {}
        self._perm_answers: dict[str, str] = {}  # prompt_id -> answer
        # prompt_id -> the rule that prompt offered, so an answer can only
        # install a rule the user was actually shown.
        self._perm_rules: dict[str, str] = {}
        # `ask_user_question` needs an answer from whoever is watching. Kept apart from the
        # permission prompts above: a question is not an approval, it can be outstanding at the
        # same time as one, and answering the wrong kind must not satisfy the other.
        self._ask_cv = threading.Condition()
        self._ask_pending: dict[str, object] = {}
        self._ask_answers: dict[str, str] = {}

        # The user's custom system prompt (if any) is kept separate from the HUD
        # instructions so the settings UI can edit one without clobbering the
        # other — both are composed into system_suffix by _rebuild_suffix().
        configured_prompt = config.get("system_prompt")
        self._user_system_prompt = (
            configured_prompt.strip() if isinstance(configured_prompt, str) else ""
        )
        configured_style = str(config.get("response_style") or "").strip().lower()
        self._response_style = (
            configured_style if configured_style in RESPONSE_STYLES else "default"
        )
        # The chats of which a page has shown what ended there in the background last.
        self._looked_at: set[str] = set()
        # The chats whose helper has just ended, until it is known whether anybody saw it.
        self._just_back: list[str] = []
        # Held for a moment by whoever stores a chat, or changes which one is open or in memory.
        # A lock of a chat is taken before this one, or without waiting for it.
        self._chat_lock = threading.RLock()
        agent.state.update(panels_enabled=self.panels_enabled)
        # The chats in memory, by id. The open one is what a window shows that has just been
        # opened, and what a client means that doesn't say which. All others are being answered.
        self._chats: dict[str, _Chat] = {}
        # The to-dos, the plan mode and the files read of chats that were left, for coming back.
        self._left: dict[str, ChatState] = {}
        self._unseen = {chat for chat, _ in storage.texts(_UNSEEN)}
        self._open = self._bring_in_chat(
            sessions.make(model_spec), (model_spec, agent.client, agent.model)
        )
        self._chats[self._open.id] = self._open

    # The open chat, for all that works in that one.

    @property
    def engine(self) -> Any:
        return self._open.engine

    @property
    def session(self) -> dict:
        return self._open.session

    @property
    def _turn_lock(self) -> threading.Lock:
        return self._open.lock

    @property
    def _model_spec(self) -> str:
        return self._open.spec

    @_model_spec.setter
    def _model_spec(self, spec: str) -> None:
        self._open.spec = spec

    @property
    def _active_emit(self) -> Any:
        return self._open.emit

    @_active_emit.setter
    def _active_emit(self, emit: Any) -> None:
        self._open.emit = emit

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> bool:
        if self._server is not None:
            return True
        if (
            isinstance(self.requested_port, bool)
            or not isinstance(self.requested_port, int)
            or not 1 <= self.requested_port <= 65535
        ):
            self.error = (
                f"The port in Cagentic's settings, {self.requested_port!r}, isn't one: "
                "it has to be a number from 1 to 65535."
            )
            return False
        # Loopback by default — the gateway exposes the full assistant
        # (shell, files, browser, MCP). LAN binding is an explicit opt-in
        # (config gateway.lan=true) and keeps the token requirement.
        bind = self.bind
        raw_gw_cfg = self.config.get("gateway")
        gw_cfg = raw_gw_cfg if isinstance(raw_gw_cfg, dict) else {}
        raw_auto_port = gw_cfg.get("auto_port", True)
        auto_port = raw_auto_port if isinstance(raw_auto_port, bool) else True
        ports = [self.requested_port]
        if auto_port:
            ports.extend(range(self.requested_port + 1, min(65535, self.requested_port + 20) + 1))
            # Then the usual ones, then whatever is free. The port is a setting inside the app, so
            # one that can't be used must never be what keeps the app from opening. And Windows
            # sets whole ranges aside for Hyper-V and WSL, other ones after a restart.
            ports.extend(port for port in range(8700, 8721) if port not in ports)
            ports.append(0)
        server = None
        taken = False
        for candidate in ports:
            try:
                server = _GatewayHTTPServer((bind, candidate), _Handler)
                self.port = int(server.server_address[1])
                break
            except OSError as e:
                _log.info("port %s can't be used: %s", candidate, e)
                if candidate == self.requested_port:
                    # Anything else is a port nobody may have ("access denied"): one of those
                    # ranges, or a low one that takes an administrator.
                    taken = e.errno in (errno.EADDRINUSE, 48, 98, 10048)
        if server is None:
            self.error = (
                f"Another program on this computer uses port {self.requested_port}, the only one "
                "Cagentic may take by its settings. Close that program, then try again."
                if taken
                else "Cagentic couldn't open a connection to its own window. A security program "
                "on this computer may be blocking it. The log file has the details."
            )
            return False
        self.error = None
        self.port_fallback = self.port != self.requested_port
        if self.port_fallback:
            why = "was already in use" if taken else "can't be used on this computer"
            self.start_notice = f"port {self.requested_port} {why}; started on {self.port} instead"
        else:
            self.start_notice = None
        server.gateway = self  # type: ignore[attr-defined]
        server.daemon_threads = True
        self._server = server
        self._thread = threading.Thread(target=server.serve_forever, daemon=True)
        self._thread.start()
        self.proactive_monitor.start()
        self._start_backups()
        self._start_advertising()
        if gw_cfg.get("tailscale") is True:
            self.tailnet.open()
        return True

    def _listen_on_tailnet(self, address: str) -> _GatewayHTTPServer:
        server = _GatewayHTTPServer((address, self.port), _Handler)
        server.gateway = self  # type: ignore[attr-defined]
        server.daemon_threads = True
        server.on_tailnet = True
        return server

    def _listen_for_tickets(self, address: str) -> _GatewayHTTPServer:
        server = _GatewayHTTPServer((address, 0), _TicketHandler)
        server.gateway = self  # type: ignore[attr-defined]
        server.daemon_threads = True
        return server

    def new_ticket(self, address: str) -> str:
        now, ticket = time.monotonic(), secrets.token_urlsafe(24)
        with self._tickets_lock:
            live = [(t, v) for t, v in self._tickets.items() if v[1] > now]
            self._tickets = dict(live[-50:])
            self._tickets[ticket] = (address, now + 60)
        return ticket

    def _device_calling(self, client: str, ticket: object) -> str:
        """Who Tailscale says is calling: by its address, or by the ticket that address got."""
        with self._tickets_lock:
            address, until = self._tickets.pop(str(ticket or ""), ("", 0.0))
        if address and time.monotonic() < until:
            client = address
        return tailnet.phone_at(client) if tailnet.in_range(client) else ""

    def come_back(self, key: object, client: str, ticket: object) -> str | None:
        """The key for a device that was paired once and lost the cookie with it."""
        if key and paired_devices.token_is_paired(str(key)):
            return str(key)
        if not paired_devices.any_known_by_node():
            return None
        return paired_devices.known_again(self._device_calling(client, ticket))

    def _start_advertising(self) -> None:
        """Announce this gateway on the LAN so devices can find it by name.

        Only in LAN mode: a loopback-only gateway is unreachable from anywhere
        else, and advertising it would put an entry in every browser's list that
        can never be connected to.
        """
        if not self.lan:
            return
        try:
            from .discovery import ServiceAdvertiser

            advertiser = ServiceAdvertiser(
                port=self.port,
                txt={
                    "v": str(__import__("cagentic").__version__),
                    "path": "/api",
                    "auth": "token",
                },
            )
            if advertiser.start():
                self.advertiser = advertiser
        except Exception:
            # Discovery is a convenience; the gateway still works without it.
            _log.warning("could not advertise the gateway over mDNS", exc_info=True)

    def stop(self) -> None:
        image_engine.close_all()
        self.images.download.cancel()
        self.voice.close()
        background.close_all()  # before the errands: a helper is one, and has its own way to end
        self._ahead.stop()
        self._stop_learning()
        for errand in list(self._errands):  # a routine that isn't done is due at the next start
            errand.hang_up()
        self.proactive_monitor.stop()
        backup_stop = getattr(self, "_backup_stop", None)
        if backup_stop is not None:
            backup_stop.set()
        for pulls in (self.pulls, self.big_pulls):
            pulls.stop(0)
        self.tailnet.close()
        if self.advertiser is not None:
            try:
                self.advertiser.stop()
            except Exception:
                _log.debug("error stopping mDNS advertiser", exc_info=True)
            self.advertiser = None
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                _log.warning("error shutting down gateway server", exc_info=True)
            self._server = None
        deadline = time.monotonic() + 8
        for pulls in (self.pulls, self.big_pulls):
            pulls.stop(max(0.0, deadline - time.monotonic()))
        self.images.download.cancel(max(0.5, deadline - time.monotonic()))
        # Only the copy this process started: it is holding a model's worth of memory.
        magnitude.engine.stop()

    @property
    def running(self) -> bool:
        return self._server is not None

    def url(self) -> str:
        return f"http://localhost:{self.port}"

    def _browser_connected(self) -> bool:
        browser = getattr(self.agent.state, "browser", None)
        try:
            return bool(browser and browser.is_connected())
        except Exception:
            return False

    # -- permission bridge --------------------------------------------------

    def _resolve(self, name: str, args: dict, state) -> str:
        # Whose call this is, its state says: tools can run on threads of their own.
        chat = next((c for c in self._all_chats() if c.engine.state is state), None)
        emit = chat.emit if chat is not None else None
        if chat is None or emit is None:
            return "unanswered"
        import uuid

        from .engine import _summarize_args
        from .tool_labels import always_label, ask_title, permission_label

        prompt_id = str(uuid.uuid4())
        payload: dict[str, object] = {
            "id": prompt_id,
            "tool": name,
            "summary": _summarize_args(name, args),
        }
        # The card's heading ("Run this command?"), and the name of the request without the
        # question ("Run a command"); `tool` stays as it was, because the extension reads it.
        payload["title"] = ask_title(name)
        payload["label"] = permission_label(name)
        payload.update(permissions.change_target(name, args, state.workspace))
        # Same patch the REPL shows before a y/n — plain text, since ANSI
        # escapes would be rendered literally in the browser.
        patch = permissions.describe_change(name, args, state, colorize=False)
        if patch:
            payload["diff"] = patch
        else:
            # All of it: the summary is one cut line, and for a dozen tools nothing at all.
            payload["request"] = permissions.describe_request(name, args, state)
        rule = ""
        if permissions.asks_every_time(name, args, state):
            # No "always" for a call that hands out permission itself; the gate
            # would not honour one, so the page must not offer it.
            payload["once"] = True
            if name == "exit_plan_mode":
                payload["plan"] = payload.pop("request", "")
            else:
                payload["note"] = permissions.EVERY_TIME_NOTE
        else:
            # The narrow standing approval the terminal already offers. Without it
            # the browser's only durable choice is "always allow this whole tool",
            # which is exactly the coarse grant Phase 1d set out to replace.
            rule = permissions.suggest_rule(name, args, state.workspace)
        if rule:
            payload["rule"] = rule
            payload["rule_label"] = permissions.rule_title(rule)
        payload["any_label"] = always_label(name)
        if name in permissions.SHELL_TOOLS:
            payload["any_label"] = "any command"
            payload.update(self._confinement(name, args))
        if name in permissions.FETCH_TOOLS:
            # It only reaches the prompt when the address is new (see
            # permissions.fetch_is_novel), so say why it is being asked.
            payload["note"] = permissions.NOVEL_FETCH_NOTE
        with self._perm_cv:
            self._perm_pending[prompt_id] = chat.engine
            if rule:
                self._perm_rules[prompt_id] = rule
        answer: str | None = None
        try:
            emit("permission", payload)
            answer = self._await_answer(self._perm_cv, self._perm_answers, prompt_id, chat)
            return answer or "unanswered"
        finally:
            if isinstance(emit, Reply):
                emit.answered(prompt_id, answer or "")
            with self._perm_cv:
                self._perm_pending.pop(prompt_id, None)
                self._perm_answers.pop(prompt_id, None)
                self._perm_rules.pop(prompt_id, None)

    def _confinement(self, name: str, args: dict) -> dict[str, object]:
        """What a shell command could reach if it is approved, for its prompt.

        "Approve this command" means something different with the sandbox off."""
        from . import sandbox as _sandbox

        shell_cfg = self.config.get("shell") if isinstance(self.config, dict) else None
        shell_cfg = shell_cfg if isinstance(shell_cfg, dict) else {}
        backend = _sandbox.backend(self.config)
        if name == "powershell" and backend != "appcontainer":
            backend = "none"  # never wrapped elsewhere, see t_powershell
        if backend == "none" or str(shell_cfg.get("sandbox", "auto")).lower() == "off":
            # Without a sandbox there is nothing to say "no network" about: it
            # used to say so anyway, next to "none".
            return {
                "sandbox": "It can change any of your files, not only the ones in Cagentic's folder.",
                "unconfined": True,
            }
        network = bool(args.get("network")) or (
            str(shell_cfg.get("network", "deny")).lower() == "allow"
        )
        return {
            "sandbox": "It can only change files in Cagentic's folder"
            + ("." if network else ", and has no internet."),
            "network": bool(args.get("network")),
        }

    def _commands_confined(self) -> bool:
        """Whether every command that can run on this computer is held to the workspace."""
        shells = ["run_bash"]
        if shutil.which("pwsh") or shutil.which("powershell"):
            shells.append("powershell")
        return not any(self._confinement(name, {}).get("unconfined") for name in shells)

    def _await_answer(
        self, cv: threading.Condition, answers: dict[str, str], prompt_id: str, chat: _Chat
    ) -> str | None:
        """Park the turn until its prompt is answered. None: nobody is going to.

        A reply that a page can come back to has no deadline. It used to be five
        minutes, after which the call counted as "user denied" while the card
        still offered to approve it: come back from lunch, press Approve, and
        nothing ran. Then it was for as long as the page was open, and closing
        the window answered for the person. What ends the wait is an answer, Stop,
        deleting the chat, or quitting. Another caller keeps the five minutes, or
        a turn that nobody can answer would hold the chat for good.
        """
        emit = chat.emit
        deadline = time.monotonic() + 300
        chat.rests = True
        try:
            while True:
                with cv:
                    if prompt_id not in answers:
                        cv.wait(1.0)
                    if prompt_id in answers:
                        return answers.pop(prompt_id)
                if chat.engine.stopping():
                    return None  # the Stop came just before the prompt, and found nothing to wake
                if not isinstance(emit, Reply) and time.monotonic() >= deadline:
                    return None
        finally:
            chat.place, chat.rests = next(self._places), False

    def _drop_prompts(self, engine: object) -> None:
        """Wake a stopped turn that is waiting on the person, unanswered."""
        for cv, pending, answers in (
            (self._perm_cv, self._perm_pending, self._perm_answers),
            (self._ask_cv, self._ask_pending, self._ask_answers),
        ):
            with cv:
                for prompt_id, owner in pending.items():
                    if owner is engine:
                        answers[prompt_id] = ""
                cv.notify_all()

    def ask_user(
        self, question: str, options: list[str] | None = None, chat: _Chat | None = None
    ) -> str:
        """Put a question to whoever is watching this turn and block until they answer.

        The same shape as `_resolve`: emit, park the turn thread on a condition variable, and let
        an HTTP handler wake it. `ask_user_question` used to be terminal-only — it reads stdin,
        which belongs to the REPL, so on the gateway it returned an error telling the model to ask
        in its reply instead. That works, but it turns a question with defined options into free
        text somebody has to parse back out of a sentence.
        """
        chat = chat or self._open
        emit = chat.emit
        if emit is None:
            return "ERROR: nobody is watching this turn to answer."
        import uuid

        choices = [str(o) for o in (options or []) if str(o).strip()]
        prompt_id = str(uuid.uuid4())
        with self._ask_cv:
            self._ask_pending[prompt_id] = chat.engine
        answer: str | None = None
        try:
            emit("question", {"id": prompt_id, "question": question, "options": choices})
            answer = self._await_answer(self._ask_cv, self._ask_answers, prompt_id, chat)
            if answer:
                return answer
            if chat.engine.stopping():
                return "ERROR: not answered, because the reply was stopped."
            return "ERROR: nobody answered the question."
        finally:
            if isinstance(emit, Reply):
                emit.answered(prompt_id, answer or "")
            with self._ask_cv:
                self._ask_pending.pop(prompt_id, None)
                self._ask_answers.pop(prompt_id, None)

    def deliver_answer(self, answer: str, prompt_id: str) -> bool:
        """Hand an answer to the turn waiting on that question. False when none is.

        A stale id is refused rather than applied to whatever is pending now: answering a
        question that has already gone away must not silently answer the next one.
        """
        with self._ask_cv:
            engine = self._ask_pending.pop(prompt_id, None)
            if engine is None:
                return False
            self._ask_answers[prompt_id] = str(answer)
            self._ask_cv.notify_all()
        self._tell_answered(engine, prompt_id, str(answer))
        return True

    def deliver_permission(self, answer: str, prompt_id: str, rule: str | None = None) -> bool:
        """Hand an answer to the turn waiting on that prompt. False when none is.

        `answer == "rule"` means "allow, and remember this narrow pattern" —
        the browser's equivalent of the terminal resolver's `rule` choice. The
        gate files it with the chat the prompt belongs to (see can_use_tool);
        it lasts until the app closes, and persisting it stays an explicit
        /rules call so a single click can't silently edit config on disk.
        """
        with self._perm_cv:
            engine = self._perm_pending.pop(prompt_id, None)
            if engine is None:
                _log.warning("ignoring permission answer for stale/unknown prompt id")
                return False
            if answer == "rule" and rule != self._perm_rules.get(prompt_id):
                # Only the rule this prompt offered, so a crafted request can't
                # inject an arbitrary standing approval.
                _log.warning("ignoring permission rule that was not offered for this prompt")
                answer = "yes"
            if answer not in ("yes", "no", "always", "rule", "never"):
                answer = "no"
            self._perm_answers[prompt_id] = answer
            self._perm_cv.notify_all()
        self._tell_answered(engine, prompt_id, answer)
        return True

    def _tell_answered(self, engine: object, prompt_id: str, answer: str) -> None:
        """Have it known before the page that answered hears that it has. The turn said so once it
        was awake: until then a second window could answer as well, and one that was just opened
        asked again."""
        emit = next((chat.emit for chat in self._all_chats() if chat.engine is engine), None)
        if isinstance(emit, Reply):
            emit.answered(prompt_id, answer)

    @property
    def panels_enabled(self) -> bool:
        """Whether the model is invited to draw charts and tables in the page.

        Off means the instructions never reach the prompt, so the model stops
        producing them at all rather than producing them for nobody: only the web
        page renders panels, and the phone strips them out of the reply.

        One answer for the setting and the "Charts and tables" tool group. They were two
        switches: with the group off the model was still told to draw, and with the setting
        off the group went on saying "on" while its tool was held back.
        """
        raw_gw = self.config.get("gateway") if isinstance(self.config, dict) else None
        gw_cfg = raw_gw if isinstance(raw_gw, dict) else {}
        groups = self.agent.state.tool_groups
        return command_utils.boolean_value(
            gw_cfg.get("panels", True), True
        ) and "widgets" in active_groups(groups)

    def _composed_suffix(
        self,
        *,
        system_prompt: str | None = None,
        panels: bool | None = None,
        engine=None,
    ) -> str:
        """Build the live gateway prompt without a per-turn device tail.

        `system_prompt` replaces the user's standing one for a single turn, which is how a chat
        profile takes effect. Passed in rather than assigned onto `self` because saved-session
        turns run concurrently under their own locks — a shared field would let one chat's persona
        leak into another's.
        """
        engine = engine or self.engine
        if engine.plans is None:
            # Not a part of this text: it is kept for as long as a chat is open (plans.py).
            engine.plans = plans.Plans()
        parts: list[str] = []
        prompt = self._user_system_prompt if system_prompt is None else system_prompt
        if prompt:
            parts.append(prompt)
        style = _RESPONSE_STYLE_PROMPTS.get(self._response_style)
        if style:
            parts.append(style)
        # A thousand tokens about panels are more than a small model has to spare for looks. And one
        # that has to write its calls down made a card of the reminder it was asked for, and no
        # reminder.
        window = engine.context_window(ask=False)
        spare = engine.state.tools_enabled and not 0 < window < SMALL_WINDOW
        if (self.panels_enabled if panels is None else panels) and spare:
            parts.append(_HUD_INSTRUCTIONS)
        return "\n\n".join(part for part in parts if part)

    @staticmethod
    def _own_mode(session: dict | None) -> str | None:
        """The approval mode this chat was given, or None when it has none of its own."""
        raw = (session or {}).get("chat_config")
        mode = raw.get("mode") if isinstance(raw, dict) else None
        return permissions.normalize_mode(mode) if mode else None

    def _shared_mode(self) -> str:
        """What the app-wide approval switches amount to."""
        state = self.agent.state
        flags = {name: getattr(state, name, False) for name in permissions.CHAT_MODES["restricted"]}
        return next(
            (name for name, stands_for in permissions.CHAT_MODES.items() if stands_for == flags),
            permissions.DEFAULT_CHAT_MODE,
        )

    def chat_config(self, session: dict | None) -> dict:
        """A chat's own profile and approval mode, normalised.

        Stored on the session so it travels with the chat: reopening it on the phone, the web page
        or the terminal all find the same setting, and it survives a restart. A chat nobody gave a
        mode follows the app-wide switch, and reports that.
        """
        data = session if isinstance(session, dict) else {}
        raw = data.get("chat_config")
        raw = raw if isinstance(raw, dict) else {}
        profile = raw.get("profile")
        profile = profile if isinstance(profile, dict) else {}
        temperature = profile.get("temperature")
        try:
            temperature = None if temperature is None else float(temperature)
        except (TypeError, ValueError):
            temperature = None
        if temperature is not None and not 0.0 <= temperature <= 2.0:
            temperature = None
        effort = str(profile.get("effort") or "").strip().lower()
        from .engine import EFFORT_LEVELS

        return {
            "mode": self._own_mode(data) or self._shared_mode(),
            "profile": {
                "name": str(profile.get("name") or "").strip(),
                "system_prompt": str(profile.get("system_prompt") or "").strip(),
                "temperature": temperature,
                "effort": effort if effort in EFFORT_LEVELS else "",
            },
        }

    @contextlib.contextmanager
    def _chat_settings_applied(self, chat: _Chat, *, panels: bool | None = None):
        """Have a chat go by its own profile and mode for one turn.

        They are this chat's alone (see `ChatState.own`): one that runs unrestricted must not
        disarm the approvals of anything else that talks to this gateway. A chat without a mode
        of its own runs under the app-wide switches. It used to be put in "restricted" here, so
        Auto-approve was on in Settings and every tool still asked.
        """
        config = self.chat_config(chat.session)
        profile, engine = config["profile"], chat.engine
        own: dict[str, Any] = {}
        # Panels are a property of the *client*, not the chat: only the web page draws them, and
        # the phone strips them out of the reply. A client that says it cannot render them gets a
        # model that is never told about them and is not offered the tool, rather than one that
        # produces charts for nobody.
        if panels is not None:
            own["panels_enabled"] = panels
        if profile["effort"]:
            own["effort"] = profile["effort"]
        if self._own_mode(chat.session) is not None:
            own.update(permissions.mode_flags(config["mode"]))
        # Asks a model that is used for the first time how much it can read, before the prompt
        # is written for it. Not when the list of models has told: an Ollama that hangs kept the
        # message out of its own chat for five seconds.
        if not known_facts(getattr(engine.client, "host", ""), engine.model)["context"]:
            engine.context_window()
        engine.system_suffix = self._chat_suffix(chat, panels)
        if profile["temperature"] is not None:
            engine.temperature = profile["temperature"]
        with engine.state.own(**own):
            # In here, so the effort dial reaches the prompt it is injected into.
            engine.refresh_system_prompt()
            try:
                yield config
            finally:
                engine.temperature = self.agent.engine.temperature

    def _chat_suffix(self, chat: _Chat, panels: bool | None) -> str:
        """`_composed_suffix` for one turn of a chat, with its own instructions."""
        own = self.chat_config(chat.session)["profile"]["system_prompt"]
        return self._composed_suffix(system_prompt=own or None, panels=panels, engine=chat.engine)

    def set_chat_config(self, chat_id: str, mode=None, profile=None) -> dict:
        """Pin a profile and/or approval mode to one chat."""
        target = self._known(chat_id or self._open.id)
        data = sessions.load(chat_id) if target is None else target.session
        if not data:
            return {"error": f"chat {chat_id} not found"}

        existing = self.chat_config(data)
        # None while the chat has no mode of its own: giving it a profile must not also pin it to
        # whatever the app-wide switch says today.
        own_mode = self._own_mode(data) if mode is None else permissions.normalize_mode(mode)
        data["chat_config"] = {
            "mode": own_mode,
            "profile": existing["profile"] if profile is None else profile,
        }
        normalised = self.chat_config(data)
        self._note_in_chat(data["id"], chat_config={**normalised, "mode": own_mode})
        return {"ok": True, "chat_config": normalised}

    def _rebuild_suffix(self, chat: _Chat | None = None) -> None:
        """Refresh a chat's live, device-neutral context; the open one's when none is named."""
        # The same setting decides both halves: the instructions in the prompt and
        # whether the tool is offered at all.
        self.agent.state.update(panels_enabled=self.panels_enabled)
        engine = (chat or self._open).engine
        engine.system_suffix = self._composed_suffix(engine=engine)
        engine.refresh_system_prompt()

    def _refresh_shared_prompts(self) -> None:
        """Refresh every engine after changing what they have in common."""
        for chat in self._all_chats():
            self._rebuild_suffix(chat)  # turning charts off takes their instructions out as well
        self.agent.engine.refresh_system_prompt()

    def _apply_shared_runtime_setting(self, key: str, value) -> bool:
        """Apply one global setting to every chat that is in memory."""
        applied = False
        name, chats = key.rpartition(".")[2], self._all_chats()
        # With another context length between two steps of a reply, Ollama loaded the model again in
        # the middle of the answer: minutes for a big one, spent on "Thinking" (Dec 2026).
        kept = [c.engine.client for c in chats if c.emit is not None]
        kept = kept if name in tuning.LOADS_AGAIN else []
        # The app's own engine answers nobody. It keeps what the next chat starts with.
        engines: list[Any] = [self.agent.engine, *(chat.engine for chat in chats)]
        if key.startswith("ollama."):
            # And a model that was chosen during a reply is only waiting for its end.
            engines += [
                SimpleNamespace(client=chat.client)
                for chat in chats
                if chat.client is not chat.engine.client
            ]
        for engine in engines:
            if any(engine.client is client for client in kept):
                self._late_dials.add(name)
                continue
            applied |= command_utils.apply_runtime_setting(self.agent.state, engine, key, value)
        if key == "proactive.enabled":
            self.proactive_monitor.enabled = value
            if value and self.running:
                self.proactive_monitor.start()
            elif not value:
                self.proactive_monitor.stop()
            return True
        if key == "proactive.desktop_notifications":
            self.proactive_monitor.desktop_notifications = value
            return True
        if key == "proactive.interval":
            self.proactive_monitor.interval = value
            return True
        return applied

    def _act_without_asking(self, enabled: bool) -> None:
        """Turn "Act without asking" on or off, for every chat without a mode of its own.

        On is never saved. It ends when the app quits, like everything that is allowed on an
        approval card: the app stays in the tray for weeks, and a switch turned on for one job in
        March was still on in June. Off is saved, because the file may say on, from the terminal
        or an older version.
        """
        self._apply_shared_runtime_setting("yolo", enabled)
        if not enabled:
            self.config["yolo"] = False

    def _follow_settings_file(self) -> None:
        """Take over what a terminal has set since: the name, the tools, whether to learn, the rules.

        The app read the file when it started, and it stays in the tray for weeks. "Learning from
        chats is off", said a terminal, and the app went on learning. After "/rules deny …" the app
        went on doing it, and a /login there never reached it.
        """
        keys = (
            *("user_name", "tool_groups", "memory", "system_prompt", "response_style"),
            *("permissions", "github", "insecure_ssl"),
        )
        before = {key: copy.deepcopy(self.config.get(key)) for key in keys}
        _config.reread(self.config, *keys)
        new = {key: self.config.get(key) for key in keys if self.config.get(key) != before[key]}
        if not new:
            return
        if "user_name" in new:
            self._apply_shared_runtime_setting("user_name", new["user_name"])
        if "tool_groups" in new:
            groups = new["tool_groups"]
            named = [g for g in groups if isinstance(g, str)] if isinstance(groups, list) else []
            known = resolve_groups(named) & set(TOOL_GROUPS)
            if known or not groups:  # none by a known name: a slip in a file edited by hand
                self._apply_shared_runtime_setting("tool_groups", None if groups is None else known)
        if "permissions" in new:
            rules = new["permissions"] if isinstance(new["permissions"], dict) else {}
            self.engine.state.update(permission_rules=copy.deepcopy(rules))
        if "github" in new:
            self._apply_shared_runtime_setting(
                "github.token", _config.get_value(self.config, "github.token")
            )
            self._github_said = {}  # that was about the one before
        if "insecure_ssl" in new:
            self._apply_shared_runtime_setting(
                "insecure_ssl", command_utils.boolean_value(new["insecure_ssl"], False)
            )
        if "system_prompt" in new:
            self._user_system_prompt = str(new["system_prompt"] or "").strip()
        if new.get("response_style") in RESPONSE_STYLES:
            self._response_style = str(new["response_style"])
        self._refresh_shared_prompts()

    def _persist_command_config(self) -> str | None:
        """Save the settings. Returns what to tell the person when that fails."""
        try:
            _config.save(self.config)
            return None
        except (OSError, TypeError, ValueError) as exc:
            _log.warning("could not save the settings", exc_info=True)
            reason = getattr(exc, "strerror", None) or str(exc)
            return f"Not saved ({reason}). The change lasts until you close Cagentic."

    # -- chats --------------------------------------------------------------

    @staticmethod
    def _stored_messages(engine, messages: list[dict] | None = None) -> list[dict]:
        """An engine's conversation without the system prompt, which is built anew each time."""
        return [
            m
            for m in (engine.messages if messages is None else messages)
            if m.get("role") != "system" or SUMMARY_MARKER in str(m.get("content") or "")
        ]

    # Which chats are in memory. A reply holds the lock of its chat from its first moment to its
    # last, and works on that chat alone. Opening a chat stops nothing; it only says which one a
    # window that has just been opened shows.

    def _all_chats(self) -> list[_Chat]:
        with self._chat_lock:
            return list(self._chats.values())

    def _known(self, chat_id: str) -> _Chat | None:
        """That chat, if it is in memory."""
        with self._chat_lock:
            return self._chats.get(chat_id)

    def _find_chat(self, chat_id: str, needed: bool = False) -> _Chat | None:
        """That chat, from the store if it has to be. None when it is in neither.

        `needed` is for a client that names the folder too: see _activate_session_project.
        """
        chat = self._known(chat_id)
        if chat is not None:
            return chat
        stored = sessions.load(chat_id)
        if stored is None:
            return None
        chat = self._bring_in_chat(stored, needed=needed)
        with self._chat_lock:  # another window may have asked for it as well
            return self._chats.setdefault(chat_id, chat)

    def _bring_in_chat(
        self, session: dict, chosen: tuple[str, Any, str] | None = None, needed: bool = False
    ) -> _Chat:
        """A chat that can be answered: with an engine of its own, its model, its folder and what
        was said in it. *chosen* is the model, where that isn't for the chat to say."""
        from .engine import QueryEngine

        spec, client, model = chosen or self._model_of(session)
        if session.get("project") is not None:
            with contextlib.suppress(WorkspaceError):  # see _activate_session_project
                session["project"] = self.validate_project(session["project"])
        beside = next((other.engine for other in self._all_chats()), None)
        state = self._left.pop(session["id"], None)
        if state is None:
            state = ChatState(self.agent.state, self._default_workspace)
            state.todos = sessions.checklist_of(session)
        state.active_model_spec = spec
        engine = QueryEngine(
            client=client,
            state=state,
            model=model,
            temperature=self.agent.engine.temperature,
            config=self.config,
            permission_resolver=self._resolve,
            stream=self.agent.engine.stream,
            beside=beside,
        )
        engine.session_id = session["id"]
        chat = _Chat(session, engine, spec)

        def draw(widget_type: str, title: str, data: dict) -> str | None:
            """The show_widget tool. Without a page there is a text for the model instead."""
            if chat.emit is None:
                return None
            chat.emit("widget", {"type": widget_type, "title": title, "data": data})
            return "emitted"

        engine.executor.widget_action = draw
        engine.executor.ask_user = lambda question, options=None: self.ask_user(
            question, options, chat
        )
        engine.executor.progress = lambda call, text: self._tell_progress(chat, call, text)
        engine.executor.picture_room = functools.partial(self._picture_room, chat)
        # What a chat has running in the background makes way for a message, in whichever chat, and
        # what ends there is told to its chat.
        engine.background.errand = self._background_errand
        engine.background.reported = self._hear
        if beside is not None:
            engine.learning = beside.learning
            self._fit_to_model(engine, ask=False)
        engine.system_suffix = self._composed_suffix(engine=engine)
        self._activate_session_project(chat, needed)
        _open_stored(chat)
        chat.saved_mark = self._chat_mark(chat)
        return chat

    @staticmethod
    def _tell_progress(chat: _Chat, call_id: str, text: str) -> None:
        """What a helper is at, for the line at the end of the reply."""
        emit = chat.emit
        if emit is not None:
            emit("tool_progress", {"id": call_id, "text": text})

    def _background_errand(self, chat_id: str) -> Any:
        """How a helper in the background asks its model: when no reply needs that.

        It only waited for a reply's first word. So its request came in between two steps, and the
        reply stood still for as long as the helper's whole answer took, at every step (Dec 2026).
        """
        chat = self._known(chat_id) or self._open
        since = 0.0

        def busy() -> bool:
            nonlocal since
            now = time.monotonic()
            if not self._needed_by_a_reply() or (since and now - since > HELD_BACK):
                since = 0.0
                return False
            since = since or now
            return True

        return self._errand(chat.engine, busy)

    def _needed_by_a_reply(self) -> bool:
        """Is there a reply that asks a model on this computer something, now or in a moment?"""
        now = time.monotonic()
        return any(
            chat.emit is not None
            and not (chat.rests or chat.behind or (chat.free and now - chat.free > LONG_STEP))
            and self._runs_here(chat.engine)
            for chat in self._all_chats()
        )

    def _model_of(self, session: dict) -> tuple[str, Any, str]:
        """The model a chat goes on with, its client and its name there."""
        now = self._open
        spec = self._model_for_chat(local_models.as_run(session.get("model") or ""))
        if spec != now.spec or getattr(now.client, "_session", None) is not None:
            # A connection to a cloud model isn't made for two replies at once.
            provider, name = _parse_model(spec)
            try:
                return spec, _build_client(self.config, provider), name
            except RuntimeError as exc:
                # Its provider has no key any more. The selected model stays, as for a chat whose
                # model was deleted: refusing here locked every chat ever made with that provider.
                _log.warning("chat %s goes on with the selected model: %s", session["id"], exc)
        return now.spec, now.client, now.model

    def _take(self, chat: _Chat, timeout: float) -> _Chat | None:
        """Take a chat's lock; None when that isn't possible within *timeout* seconds.

        Returns the chat to go on with. It is another one when this one had been put away and
        asked for again: two at once for one chat would each know half of what is said in it.
        """
        deadline = time.monotonic() + timeout
        while chat.lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            with self._chat_lock:
                current = chat if chat.deleted else self._chats.setdefault(chat.id, chat)
            if current is chat:
                return chat
            chat.lock.release()
            chat = current
        return None

    def _claim(self, chat: _Chat, timeout: float = 20.0) -> _Chat | None:
        """Take a chat's lock for a new message; None while a reply is being written in it.

        A reply that was stopped is waited for: a model still reading the prompt only notices
        at its first word, and the message sent right after Stop was refused until then. So is
        whoever only looks for a moment whether the chat has changed. Returns what `_take` does.
        """
        began = time.monotonic()
        while not self._quitting:
            chat = self._known(chat.id) or chat
            taken = self._take(chat, 0.05)
            if taken is not None:
                if taken.deleted:
                    taken.lock.release()
                    raise _Refused(409, _CHAT_GONE, "gone")
                return taken
            waited = time.monotonic() - began
            if waited > (timeout if chat.engine._abort_turn else 0 if chat.emit else 1):
                break
        return None

    def _show(self, chat: _Chat) -> _Chat:
        """Make this the open chat. The one that was goes on with what it is doing. Returns the
        copy that is in memory, like `_take`."""
        with self._model_lock:
            with self._chat_lock:
                if chat.deleted:
                    raise _Refused(409, _CHAT_GONE, "gone")
                chat = self._chats.setdefault(chat.id, chat)
                before, self._open = self._open, chat
            self.agent.client = self.agent.engine.client = chat.client
            self.agent.model = chat.model
        if before is not chat:
            self._let_go(before)
        return chat

    def _let_go(self, chat: _Chat) -> None:
        """Take a chat out of memory that is neither open nor being answered. One that can't be
        stored stays: what is here is all there is of it."""
        if chat is self._open or not chat.lock.acquire(blocking=False):
            return
        try:
            self._save_current(chat)
            with self._chat_lock:
                unsaved = self._stored_messages(chat.engine) and (
                    self._chat_mark(chat) != chat.saved_mark
                )
                if chat is self._open or unsaved or self._chats.get(chat.id) is not chat:
                    return
                del self._chats[chat.id]
                self._left[chat.id] = chat.engine.state
                for oldest in list(self._left)[:-LEFT_KEPT]:
                    del self._left[oldest]
            chat.engine.maybe_learn(ending=True)
        except Exception:
            _log.warning("could not put chat %s away", chat.id, exc_info=True)
        finally:
            chat.lock.release()

    def _chat_mark(self, chat: _Chat) -> tuple[list[str], str, str]:
        """What was said in a chat, all there is to those messages, and what is stored beside them."""
        messages = self._stored_messages(chat.engine)
        whole = json.dumps(messages, default=str)
        return sessions.said(messages), whole, self._setup_mark(chat.session)

    @staticmethod
    def _setup_mark(session: dict) -> str:
        kept = (
            *("model", "title", "project_id", "project", "chat_config", "uploads", "todos"),
            "answering",
        )
        return json.dumps([session.get(key) for key in kept], default=str)

    def _save_current(
        self,
        chat: _Chat | None = None,
        *,
        allow_empty: bool = False,
        touch: bool = True,
        replaces: tuple[list[dict], int] | None = None,
    ) -> None:
        """Store a chat if anything in it has changed; the open one when none is named.

        Every switch and every refresh of the list comes through here. Writing it each time gave
        an old chat today's date for being looked at, brought back one that had been deleted in
        the terminal, and put this copy over what the terminal had added.

        During a turn the engine is in the middle of that list of messages, so what somebody else
        added to the chat has to wait until the turn is over.
        """
        chat = chat or self._open
        session, engine = chat.session, chat.engine
        with self._chat_lock:
            sessions.keep_checklist(session, engine.state.todos)
            sessions.answering(session, chat.emit is not None)
            # Before it is stored, and before the list is taken that will be. A chat can be named by
            # another thread while its reply is written: what that reply added in those milliseconds
            # counted as stored, and never was.
            mark = self._chat_mark(chat)
            messages = self._stored_messages(engine)
            if replaces:  # in the middle of an edit, see `_reply_in`
                messages = self._stored_messages(engine, engine.edit_so_far(*replaces) or [])
            if not messages and not allow_empty:
                return  # don't persist empty chats
            if mark == chat.saved_mark or (chat.emit is not None and sessions.newer(session)):
                return
            session["messages"] = messages
            self._note_folder(chat)
            sessions.save(session, touch=touch and mark[0] != chat.saved_mark[0])
            if session["messages"] is not messages:
                _load(engine, session["messages"])  # somebody else added to it
                mark = self._chat_mark(chat)
            # The rest as it is now: a chat without a name has just been given one.
            chat.saved_mark = (*mark[:2], self._setup_mark(session))

    def _note_folder(self, chat: _Chat) -> None:
        """Keep where a chat was moved to ("use my site folder"), for when it is opened again.

        It was forgotten as soon as another chat was opened: the next "make the header blue" was
        done in the usual folder, where the file isn't."""
        at = chat.engine.state.workspace
        if at != chat.opened_in:
            # What it made before that is still in the chat, to be opened from there.
            storage.put(_WORKED_IN, str(chat.opened_in), str(chat.opened_in))
            chat.opened_in, chat.missing_folder = at, ""
            chat.session["workspace"] = "" if at == self._default_workspace else str(at)

    def _save_step(self, chat: _Chat, replaces: tuple[list[dict], int] | None = None) -> None:
        """Store a chat in the middle of a turn.

        A turn can run for many minutes, and what the app is closed or killed in the middle of was
        only stored at its end: the question and all the work so far were gone. A step begins with
        every message complete and every tool call answered."""
        try:
            self._save_current(chat, replaces=replaces)
        except Exception:
            _log.warning("failed to save chat during a turn", exc_info=True)

    def _save_after_turn(self, save: Callable[[], None], emit) -> None:
        """Store a chat at the end of a turn. A reply that can't be kept (a full disk) is on the
        screen all the same, so the person has to hear that it will be gone when it is closed."""
        try:
            save()
        except Exception:
            _log.warning("failed to save chat after turn", exc_info=True)
            emit("warn", {"text": NOT_SAVED})

    def _catch_up(self, chat: _Chat) -> None:
        """Take in what the terminal has done to a chat since."""
        with self._chat_lock:
            try:
                newer = sessions.newer(chat.session)
                if newer is None:
                    return
                if self._chat_mark(chat) != chat.saved_mark:
                    self._save_current(chat)  # joins the two
                    return
            except Exception:
                # A turn starts with this, holding the lock that every later message needs.
                _log.warning("could not read chat %s again", chat.id, exc_info=True)
                return
            chat.session = newer
            _open_stored(chat)
            self._activate_session_project(chat)
            chat.saved_mark = self._chat_mark(chat)

    def _flush(self) -> None:
        """Bring the store and the chats in memory together before something reads the store.

        Not during a turn: that one saves its own steps, and may be halfway through one."""
        for chat in self._all_chats():
            if not chat.lock.acquire(blocking=False):
                continue
            try:
                self._catch_up(chat)
                self._save_current(chat)
            except Exception:
                # The list has to come up all the same; the app doesn't open without it.
                _log.warning("could not save chat %s", chat.id, exc_info=True)
            finally:
                chat.lock.release()
            self._let_go(chat)

    def _interrupt_turn(self, chat: _Chat | None = None, timeout: float = 15.0) -> _Chat | None:
        """End the reply in a chat, the open one when none is named, and wait until what there is
        of it is stored. For whatever changes the messages that the reply is being added to.

        Returns the chat with its lock taken, as `_take` does (the caller must release it)."""
        chat = chat or self._open
        got = self._take(chat, 0)
        if got is not None:
            return got  # no turn running
        deadline = time.monotonic() + timeout
        while got is None and time.monotonic() < deadline:
            # Again and again: a turn that is just beginning has no call to hang up yet, and it
            # clears the engine's flag, which took this Stop with it.
            self._stop(chat.engine)
            got = self._take(chat, 0.25)
        if got is not None:
            # We own the lock now, so the turn is finished; clear the flag so
            # the next turn can run. If we DIDN'T get the lock the turn is
            # still live — leave the abort flag set so it stops ASAP and
            # don't pretend we interrupted it.
            got.engine._abort_turn = False
        return got

    def end_replies(self, timeout: float = 3.0) -> None:
        """Quitting: stop every reply, and wait until what there is of it is in its chat.

        A process that just ended took along a message whose model was still loading. The locks
        are kept, because nothing may begin any more: a reply's next step would have the model
        loaded again for nobody.
        """
        self._quitting = True
        deadline = time.monotonic() + timeout
        chats = self._all_chats()
        for chat in chats:
            self._stop(chat.engine)
        for chat in chats:
            self._interrupt_turn(chat, max(0.0, deadline - time.monotonic()))

    def _stop(self, engine) -> None:
        """End *engine*'s turn now, also while the model hasn't said anything yet.

        The engine looks at its flag when a word arrives. A model that is being loaded or is
        reading a long prompt sends none for minutes, so until Dec 2026 Stop did nothing then:
        Ollama went on for nobody and every new message was refused as "still working".
        """
        engine._abort_turn = True
        call = hang_up.turns.get(engine)
        if call is not None:
            call.hang_up()
        # One that waits for the person has to be woken to see that. It was done for approvals
        # only: with a question open, opening another chat hung for 15 seconds and then refused.
        self._drop_prompts(engine)

    @contextlib.contextmanager
    def _stoppable(self, engine, emit) -> Iterator[hang_up.Call]:
        """Everything *engine*'s turn asks a model goes over one call, which `_stop` hangs up."""
        call = hang_up.turns[engine] = hang_up.Call()
        # A Stop left over from the last turn would end this one unseen.
        engine._abort_turn = False
        if getattr(emit, "stop_asked", False):  # and one for this turn may have come before it
            self._stop(engine)
        try:
            with hang_up.on(call):
                yield call
        finally:
            hang_up.turns.pop(engine, None)

    def _write_reply(self, reply: Reply, turn: Callable[[Reply], None]) -> None:
        """Have *turn* write *reply*, on a thread of its own that no page can end by leaving."""

        def write() -> None:
            try:
                turn(reply)
            except Exception as exc:
                _log.exception("a reply failed")
                reply("error", {"text": _in_plain_words(exc), "code": "other"})
            finally:
                unseen = all(page.gone() for page in list(reply.pages))
                if unseen:
                    self._unseen.add(reply.chat)
                reply.end()
                if unseen:
                    self._keep_unseen(reply.chat)
                reply.notice = self._reply_notice(reply)

        with self._replies_lock:
            self._names.append(reply.id)
            reply.stop_asked = reply.id in self._stopped
            now = time.monotonic()
            last = self._replies.get(reply.chat)
            if last is not None and last.over and now - last.ended < 2:
                reply.since = last.since
            for chat, done in list(self._replies.items()):
                if done.over and now - done.ended > REPLY_KEPT:
                    del self._replies[chat]
            self._replies[reply.chat] = reply
        try:
            threading.Thread(target=write, name="cagentic-reply", daemon=True).start()
        except RuntimeError:  # no thread to be had: the page gets it when it is done
            write()

    def _seen(self, chat_id: str) -> None:
        """A window shows the reply that had ended while none did."""
        if chat_id in self._unseen:
            self._unseen.discard(chat_id)
            self._keep_unseen(chat_id)

    def _keep_unseen(self, chat_id: str) -> None:
        """Store the mark of a chat: a night with the computer off would be enough to lose it."""
        try:
            if chat_id in self._unseen:
                storage.put(_UNSEEN, chat_id, True)
            else:
                storage.delete(_UNSEEN, chat_id)
        except Exception:
            _log.warning("could not keep that chat %s has a new reply", chat_id, exc_info=True)

    def chat_marks(self) -> dict[str, str]:
        """What the list of chats says beside one: a reply is being written there ("answering"),
        it waits for the person ("waiting"), it has come and no window has shown it ("new"), or a
        helper is still at work for it ("helping")."""
        with self._perm_cv:
            asking = list(self._perm_pending.values())
        with self._ask_cv:
            asking += self._ask_pending.values()
        with self._replies_lock:  # before `_unseen`: a reply is in there by the time it is over
            written = [reply.chat for reply in self._replies.values() if not reply.over]
        # A command isn't one: a server would turn there all day.
        helped = [job.chat for job in background.running() if job.kind != "bash"]
        helped += self._just_back  # or it said nothing for seconds, and the page asked no more
        marks = dict.fromkeys(helped, "helping") | dict.fromkeys(list(self._unseen), "new")
        marks |= dict.fromkeys(written, "answering")
        for chat in self._all_chats():
            if any(engine is chat.engine for engine in asking):
                marks[chat.id] = "waiting"
        return marks

    def is_named(self, reply_id: str) -> bool:
        with self._replies_lock:
            return reply_id in self._names

    def reply_in(self, chat_id: str, reply_id: str = "") -> Reply | None:
        """The reply being written in a chat, or the one that was just finished there."""
        with self._replies_lock:
            reply = self._replies.get(chat_id or self._open.id)
        return reply if reply is not None and reply_id in ("", reply.id) else None

    def is_busy(self) -> bool:
        """Is a turn in flight, in whichever chat?

        What anything that would restart the app (an update, say) should ask
        first. Non-blocking and best-effort: a false negative costs at most one
        dropped reply.
        """
        # A restart would kill a model download mid-stream. Ollama keeps the
        # layers, but the user would see their progress bar silently vanish.
        downloading = self.images.download.running() or self.voice.files.running()
        if self.pulls.active() or self.big_pulls.active() or downloading:
            return True
        return self._answering() or bool(background.running())

    def waiting(self) -> dict[str, dict]:
        """What stands still until the person answers, and in which chat, by the id of its card."""
        with self._perm_cv:
            asking = [(prompt, engine, True) for prompt, engine in self._perm_pending.items()]
        with self._ask_cv:
            asking += [(prompt, engine, False) for prompt, engine in self._ask_pending.items()]
        waits = {}
        for prompt, engine, approval in asking:
            chat = next((c for c in self._all_chats() if c.engine is engine), self._open)
            where = f"in “{_shown_title(chat.session)}”."
            waits[prompt] = {
                "title": "Waiting for your OK" if approval else "Waiting for your answer",
                "body": f"Cagentic {'asks before it goes on' if approval else 'has a question'} {where}",
                "chat": chat.id,
            }
        return waits

    def _reply_notice(self, reply: Reply) -> dict | None:
        """What to tell somebody who did something else while a long reply was written; None about
        a short one, and one that they stopped."""
        if time.monotonic() - reply.since < LONG_REPLY:
            return None
        try:
            known = self._known(reply.chat)
            session = known.session if known else sessions.load(reply.chat)
            messages = known.engine.messages if known else (session or {}).get("messages")
            if not session or not messages:  # it was deleted
                return None
            ending, problem = messages[-1].get("ending") or {}, reply.problem
            if not problem and ending.get("how") == "failed":
                problem = ending["text"]
            # An edit that was stopped is "undone": the chat is as it was before.
            if not problem and (ending.get("how") == "stopped" or reply.outcome.get("undone")):
                return None
            last = self.render_messages(messages[-1:])
            text = "".join(m["content"] for m in last if m["role"] == "assistant")
            return proactive.reply_done(reply.chat, _shown_title(session), text, problem)
        except Exception:
            _log.warning("could not say that a reply is done", exc_info=True)
            return None

    def unnoticed(self) -> dict[str, dict]:
        """What somebody who does something else should hear, by ids: what waits for them, and
        each long reply that is done. Not what a page has shown them: the app's window isn't the
        only one, there are the browser and its side panel, and a page says so (see `beside`)."""
        news = self.waiting()
        with self._replies_lock:
            news |= {r.id: r.notice for r in self._replies.values() if r.notice}
        return {key: item for key, item in news.items() if key not in self._noticed}

    def _notice(self, chat_id: str) -> None:
        """A person has this chat before them."""
        self._noticed.update(key for key, p in self.waiting().items() if p["chat"] == chat_id)
        reply = self.reply_in(chat_id) if chat_id else None
        if reply is not None and reply.over:
            self._noticed.add(reply.id)

    def works_alone(self) -> bool:
        """Is something going on that needs nobody, only a computer that stays awake?

        Not a reply that waits for an answer, nor a download that nothing arrives for: both can
        take all night.
        """
        if any(p["state"] == "running" and not p["waiting"] for p in self.list_pulls()):
            return True
        # A command may be a server, which has no end to stay awake for.
        if any(job.kind != "bash" for job in background.running()):
            return True
        return self._routine_lock.locked() or "answering" in self.chat_marks().values()

    def _answering(self) -> bool:
        return self._routine_lock.locked() or self._replying()

    def _replying(self) -> bool:
        """Is somebody waiting for a reply, in whichever chat?"""
        return any(chat.lock.locked() for chat in self._all_chats())

    def _at_work(self, spec: str, but: _Chat | None = None) -> bool:
        """Is this very model needed right now, for a reply (*but* the one in that chat) or for an
        errand?"""
        # The one the reply began with; another can have been chosen for the next message.
        chats = [c for c in self._all_chats() if c.emit is not None and c is not but]
        needed = [self._spec_of(c.engine) for c in chats if not (c.rests or c.behind or c.drawing)]
        needed += [errand.model for errand in list(self._errands) if not errand.ended]
        return any(self._model_id(model) in self._ids(spec) for model in needed if model)

    def _in_use(self, spec: str) -> bool:
        """At work, or learning from the reply it has just written? Then it isn't freed yet."""
        if self._at_work(spec):
            return True
        learning = _learn.passes.using()
        return learning is not None and self._model_id(_spec_for(*learning)) in self._ids(spec)

    def _stop_learning(self) -> None:
        """What a model learns from a chat never keeps anybody waiting for the model."""
        _learn.passes.stop()

    @contextlib.contextmanager
    def _errand(self, engine, busy: Callable[[], bool]) -> Iterator[hang_up.Call]:
        """What *engine* asks its model on this thread is something nobody sits waiting for.

        *busy* says when it has to wait itself: see `hang_up.Errand`. A cloud model answers
        everybody at once, and there it is an ordinary call.
        """
        spec = self._spec_of(engine)

        def ready() -> bool:
            row, known = self._in_memory(spec)
            return not known or model_memory.answers(row)

        if not self._runs_here(engine):
            with hang_up.on(call := hang_up.Call()):
                yield call
            return
        errand = hang_up.Errand(spec, busy, ready)
        self._errands.add(errand)
        try:
            with hang_up.on(errand):
                yield errand
        finally:
            self._errands.discard(errand)
            self.model_memory.reply_over()

    def _go_first(self, spec: str) -> None:
        """A message for a local model is next, before everything that nobody waits for."""
        self._ahead.stop()
        self._stop_learning()
        for errand in list(self._errands):
            if self._model_id(errand.model) == self._model_id(spec):
                errand.make_way()
            else:
                errand.hang_up()  # its next request would push this model out again

    def _end_errands(self, why: str, only: str = "", but: str = "") -> None:
        """Somebody has decided about the memory, so what goes on unseen there is over: all of it,
        what *only* one model does, or all *but* what that one does."""
        self._ahead.stop()
        self._stop_learning()
        for errand in list(self._errands):
            same = self._model_id(errand.model) == self._model_id(only or but)
            if (only and not same) or (but and same):
                continue
            errand.why = why
            errand.hang_up()

    def read_ahead(self, chat: _Chat) -> None:
        """Have the model of *chat* read what comes with the next message there, if it is in memory
        and nobody needs it (read_ahead.py). Asked for by the page: when the model has come in, and
        when somebody begins to write."""
        self._ahead.begin((chat, chat.spec), lambda: self._read_ahead(chat))

    def _read_ahead(self, chat: _Chat) -> None:
        engine = chat.engine
        read = getattr(engine.client, "read_ahead", None)
        if read is None or not self._runs_here(engine):
            return
        row, _ = self._in_memory(self._spec_of(engine))
        if row.get("state") != "loaded" or row.get("reload"):
            return
        # These may ask Ollama, and a message must not wait for that.
        engine.context_window()
        takes_tools(self._spec_of(engine), engine.config or {})
        # Not between two steps of a reply either: a model keeps what it has read of one chat, and
        # the next step would find the other one there.
        replies = any(c.emit is not None and self._runs_here(c.engine) for c in self._all_chats())
        errands = any(not errand.ended for errand in list(self._errands))
        if replies or errands or _learn.passes.using() or not self._put_away(chat):
            return
        try:
            if chat.deleted:
                return
            self._fit_to_model(engine, ask=False)
            self._rebuild_suffix(chat)
            with self._chat_settings_applied(chat):
                request = engine.next_request()
        finally:
            chat.lock.release()
        if request is not None:
            read(**request)

    def _put_away(self, chat: _Chat) -> bool:
        """Take the lock of a chat in which nobody is answered, once its last reply is saved.

        The page hears that a reply has ended a moment before that and asks at once. It was told no
        for good then, and the next message was read from its first word (Jan 2027).
        """
        until = time.monotonic() + 5
        while chat.emit is None and not hang_up.stopped() and time.monotonic() < until:
            if chat.lock.acquire(timeout=0.05):
                return True
        return False

    # -- in the background ----------------------------------------------------

    def _hear(self, chat_id: str) -> None:
        """Put what has ended in the background into its chat, as soon as no reply is written there.

        It waited for the next message: nothing said that it was done, and what a helper had found
        was gone when Cagentic was closed before that. A reply that is being written takes up what
        ends meanwhile, except during its last step.
        """
        ended = self.engine.background.untold(chat_id)
        # Only a helper has a mark while it works. It stays until the news is there.
        marked = [chat_id] if any(note["kind"] != "bash" for note in ended) else []
        self._just_back += marked
        try:
            news = self._put_into(chat_id)
        finally:
            for chat in marked:
                self._just_back.remove(chat)
        if news:
            self._keep_unseen(chat_id)
            self._ring(chat_id, news, True)

    def _put_into(self, chat_id: str) -> list[dict]:
        """What of it has become news: nobody is looking at the chat."""
        while (told := self._take_in(chat_id)) is None:
            if self._quitting:
                return []  # the next start says it: see `background.catch_up`
            time.sleep(0.1)
        # Nobody sees by looking at the chat what stands in another version of it.
        self._ring(chat_id, [message for message, on_show in told if not on_show], False)
        ended = [message for message, on_show in told if on_show]
        until = time.monotonic() + LOOKING
        while ended and chat_id not in self._looked_at and time.monotonic() < until:
            time.sleep(0.1)
        with self._chat_lock:
            if not ended or chat_id in self._looked_at:
                return []
            self._unseen.add(chat_id)
        return ended

    def _ring(self, chat_id: str, ended: list[dict], on_show: bool) -> None:
        with self._chat_lock:  # not while the page says that it is looking
            if not self.proactive_monitor.enabled or (on_show and chat_id in self._looked_at):
                return
            notices = [background.notice(chat_id, message, on_show) for message in ended]
        for notice in notices:
            self.proactive_monitor._show(notice)

    def _take_in(self, chat_id: str) -> list[tuple[dict, bool]] | None:
        """Add what has ended to a chat, and say of each whether it is on show there. None while a
        reply is written there. A reply can't begin meanwhile: between the calls of its tools and
        their results nothing else may stand."""
        work = self.engine.background
        found = self._find_chat(chat_id) if work.untold(chat_id) else None
        if found is None:
            return []  # told already, or deleted
        chat = self._take(found, 0)
        if chat is None:
            return None
        try:
            if chat.deleted:
                return []
            self._catch_up(chat)
            with self._chat_lock:
                self._looked_at.discard(chat_id)
                notes = work.drain_notifications(chat_id)
                ended = [background.message(note, apart=True) for note in notes]
                told = [(one, background.tell(chat.engine.messages, one)) for one in ended]
                self._save_current(chat)
            return told
        finally:
            chat.lock.release()
            self._let_go(chat)

    def beside(self, chat: str, looking: bool = False) -> dict:
        """What goes on in the background of a chat, and what has ended there since the person's
        last message, for the page that shows it. *looking*: the person has it before them."""
        if looking:
            self._notice(chat)
        with self._chat_lock:
            now, jobs = time.time(), background.jobs_of(chat)
            running = [
                {
                    "id": job.id,
                    "title": job.label,
                    "command": job.kind == "bash",
                    "now": job.now,
                    "seconds": int(now - job.started_at),
                }
                for job in jobs
                if job.status == "running"
            ]
            ended: list[dict] = []
            if len(running) < len(jobs):
                known = self._known(chat)
                stored = None if known else sessions.load(chat)
                messages = known.engine.messages if known else (stored or {}).get("messages") or []
                asked = next(iter(_visible_user_indices(messages)[-1:]), -1)
                ended = [m for m in self.render_messages(messages[asked + 1 :]) if m.get("apart")]
            # `more`: something has ended, and isn't in the chat yet.
            more = any(work.untold(chat) for work in background.executors())
            if looking and chat not in self._looked_at:
                self._looked_at.add(chat)
                self._seen(chat)
                proactive.dismiss_about("background", chat)
            # A chat gets its name after the reply when its model is slow (`_name_later`): whether
            # one is on its way, in whichever chat, and how many have come.
            waits = any(c.unnamed and c.lock.locked() for c in self._chats.values())
            naming = waits or bool(self._naming_late)
        return {
            "running": running,
            "ended": ended,
            "more": more,
            "naming": naming,
            "named": self._named_late,
        }

    def _end_beside(self, unwanted: Callable[[background.BackgroundJob], bool]) -> None:
        """End work in the background whose chat, or the message that asked for it, goes away."""
        background.end_quietly(unwanted)
        with self._chat_lock:
            pass  # a result on its way into the chat (`_take_in`) is in there now, not after it

    def stop_beside(self, data: dict) -> dict:
        """The person ends something in the background of a chat."""
        for work in background.executors():
            work.stop(str(data.get("stop") or ""), quiet=False)
        return self.beside(str(data.get("chat") or ""), looking=True)

    def list_chats(self) -> list[dict]:
        self._flush()
        out, marks = [], self.chat_marks()
        for s in [*self._never_stored(), *sessions.list_all()]:
            out.append(
                {
                    "id": s["id"],
                    "title": _shown_title(s),
                    "updated_at": s["updated_at"],
                    "turns": s["turns"],
                    "project_id": s.get("project_id", ""),
                    "project": s.get("project"),
                    "mark": marks.pop(s["id"], ""),
                }
            )
        for chat_id, mark in marks.items():
            if mark == "new":  # and deleted, in the terminal
                self._seen(chat_id)
        return out

    def _never_stored(self) -> list[dict]:
        """Chats that are only in memory, because the disk is full. They stood in no list, so
        another click and there was no way back to them, although nothing was lost yet."""
        with self._chat_lock:
            kept = [
                (chat.session, self._stored_messages(chat.engine))
                for chat in self._chats.values()
                if not (chat.saved_mark[0] or chat.emit or chat.deleted)
            ]
        return [
            {**session, "turns": len(_visible_user_indices(messages))}
            for session, messages in kept
            if messages
        ]

    def render_messages(
        self, messages: list[dict], uploads: dict | None = None, edits: Collection[dict] = ()
    ) -> list[dict]:
        """Turn stored messages into display items for the web UI. *uploads* is what the chat
        keeps about the files that were attached in it, and *edits* are its changes to files that
        can still be undone."""
        out: list[dict] = []
        visible_users = _visible_user_indices(messages)
        summarised = summarised_turn(messages)
        uploads = uploads or {}
        undoable = {str(entry.get("id")) for entry in list(edits)}
        for i, m in enumerate(messages):
            role = m.get("role")
            if role == "system":
                continue
            content = (m.get("content") or "").strip()
            if role == "user":
                if i in visible_users:
                    text = _display_user_content(m)
                    shown: dict[str, Any] = {"role": "user", "content": text}
                    attachments = _attachments(text, uploads)
                    if m.get("_id"):
                        shown["id"] = m["_id"]
                    if places := versions.places(m, _display_user_content):
                        shown["versions"] = places
                    if attachments:
                        shown["attachments"] = attachments
                    if summarised is not None and visible_users.index(i) == summarised:
                        # The page draws a line above it: what comes before reaches the model
                        # as a summary. On the message, so clients that don't know it lose
                        # nothing.
                        shown["summary_above"] = True
                    if "content" in (m.get("_sent") or {}):
                        # Said when it was sent; the message is still only read in part.
                        shown["note"] = SENT_IN_PART
                    out.append(shown)
                elif m.get("_job"):
                    # Something has ended in the background.
                    step = steps.reported(m)
                    del step["result"]  # the page has it in `body`, as from any other step
                    item: dict[str, Any] = {"role": "assistant", "content": ""}
                    item["tools"] = [step["name"]]
                    if m["_job"].get("apart"):
                        # Between two replies. What a helper found is read like one of them.
                        item["apart"], body = True, step["body"] or {}
                        if step["ok"] and step["name"] == "helper_report":
                            item["content"] = _clean(body.pop("text", ""))
                            step["body"] = body if body.get("note") else None
                    out.append(item | {"tool_details": [step]})
            elif role == "assistant" and not m.get("_retracted"):
                thinking, content = reasoning.split(content, m.get("thinking") or "")
                plan, without_plan = _extract_plan(content)
                tool_calls = _calls_of(m)
                if not tool_calls:
                    tool_calls, content = _written_call(messages, i + 1, without_plan)
                tools = [(tc.get("function") or {}).get("name", "?") for tc in tool_calls]
                cleaned = _clean(str(m.get("_shown", content)))
                if cleaned or tools or thinking or plan or m.get("ending"):
                    msg = {
                        "role": "assistant",
                        "content": cleaned,
                        "tools": tools,
                    }
                    if thinking:
                        msg["thinking"] = [thinking]
                        if m.get("thinking_ms"):
                            msg["thinking_ms"] = m["thinking_ms"]
                    if plan:
                        msg["plan"] = plan
                    if m.get("stats"):
                        msg["stats"] = m["stats"]
                    if m.get("ending"):
                        # Why it ends there: stopped, failed or cut off (see `engine.STOPPED`).
                        msg["ending"] = m["ending"]
                    if tool_calls:
                        # Rich per-call info (args summary + outcome) so
                        # clients can re-render tool chips after a reload.
                        msg["tool_details"] = _tool_details(tool_calls, messages, i + 1, undoable)
                    out.append(msg)
            # What the page said beside the text (see _ReplyRecord). A tool's result has no
            # item of its own, so what followed one goes with the message that called it.
            if out and m.get("_notes"):
                out[-1].setdefault("notes", []).extend(m["_notes"])
        return out

    def undo_edit(self, edit: str, chat: _Chat) -> dict:
        """Take back what one step of a chat did to a file, as /undo does in the terminal."""
        if not chat.lock.acquire(blocking=False):
            return {"error": "A reply is being written. Undo this when it is finished."}
        try:
            self._catch_up(chat)
            state = chat.engine.state
            step = next((m for m in chat.engine.messages if edit and m.get("_edit") == edit), None)
            later = list(state.edit_history)
            while later and later[0].get("id") != edit:
                del later[0]
            if step is None or not later:
                return {"error": "This change can't be undone any more."}
            change = later.pop(0)
            path = change["path"]
            name = Path(path).name
            if any(entry["path"] == path for entry in later):
                return {"error": f"A later step changed {name} as well. Undo that one first."}
            undone, problems = revert_edits([change])
            if not undone:
                return {"error": problems[0].replace(path, name) + "."}
            state.update(edit_history=[e for e in state.edit_history if e is not change])
            gone = change["op"] == "create"
            step["content"] += f"\n{steps.DELETED_AGAIN if gone else steps.UNDONE}"
            step.pop("_sent", None)
            self._save_current(chat, touch=False)
        finally:
            chat.lock.release()
        back = "was deleted again" if gone else "is as it was before"
        return {"ok": True, "said": f"{name} {back}", "gone": gone}

    def add_page(self, page: dict, chat: _Chat | None = None) -> tuple[dict, int]:
        """Keep the page beside the extension's side panel as a file for the next message.

        One like any other that is added: it stands above the message box, and can be taken out
        again. "Add page" used to be refused every time. Had it worked, the page would have waited
        out of sight for the next message, in whichever chat that was.
        """
        try:
            name, text = web.as_file(page)
        except web.WebError as exc:
            return {"error": f"{str(exc)[0].upper()}{str(exc)[1:]}"}, 400
        return self.save_upload(name, base64.b64encode(text.encode("utf-8")).decode("ascii"), chat)

    def search_chats(self, query: str, limit: int = 40) -> dict:
        """The chats a search over everything finds beyond the titles the page has itself.

        Reuses `sessions.search` (the same index behind `/search` and
        `--search`) so the three surfaces can't disagree about what matches.
        With nothing found, a word may have been typed with a slip. Then `close` is true and each
        result has the words that are really in it.
        """
        query = (query or "").strip()
        if not query:
            return {"query": "", "results": [], "close": False}
        try:
            found = [(chat, query) for chat in sessions.search(query, limit=limit)]
            close = not found
            if close:
                found = sessions.search_close(query, limit=limit)
        except Exception:
            _log.warning("chat search failed", exc_info=True)
            return {"error": "Your chats couldn't be searched. Try again."}
        names = {p["id"]: p["name"] for p in projects.list_all()} if found else {}
        results = []
        for data, words in found:
            known = f"{data['title']} {names.get(data.get('project_id'), '')}"
            around = sessions.snippets(data["said"], words, title=known)
            results.append(
                {
                    "id": data["id"],
                    "title": data["title"] if data["title"] != "untitled" else "New chat",
                    "project_id": data.get("project_id"),
                    "snippet": around[0][1] if around else "",
                    "words": words,
                }
            )
        return {"query": query, "results": results, "close": close and bool(results)}

    # -- attachments ---------------------------------------------------------

    def save_upload(self, name: str, data_b64: str, chat: _Chat | None = None) -> tuple[dict, int]:
        """Persist a browser upload inside the workspace; return (payload, status).

        Files land under `.cagentic/uploads/<chat-id>/` so the model can reach
        them through the *existing* `@path` mention pipeline — that already
        extracts PDF/DOCX text and, as of this phase, inlines images for vision
        models. Routing uploads through it means one attachment code path
        serves the terminal and the browser instead of two that drift.
        """
        from .tools import PathEscapeError, _resolve_contained

        safe = _safe_upload_name(name)
        if not safe:
            return {"error": "This file's name can't be used. Rename it and add it again."}, 400
        try:
            raw = base64.b64decode(data_b64 or "", validate=True)
        except (ValueError, TypeError):
            return {"error": "attachment was not valid base64"}, 400
        if not raw:
            return {"error": "This file is empty."}, 400
        picture = Path(safe).suffix.lower() in _IMAGE_SUFFIXES
        most = _MAX_IMAGE_BYTES if picture else MAX_UPLOAD_BYTES
        if len(raw) > most:
            return {"error": f"This file is larger than {most // (1024 * 1024)} MB."}, 413

        chat = chat or self._open
        rel = f"{UPLOAD_DIR}/{_safe_upload_name(chat.id) or 'chat'}/{safe}"
        workspace = chat.engine.state.workspace
        try:
            # The one boundary that matters: an upload must not be able to
            # write outside the workspace via a crafted name.
            target = _resolve_contained(rel, workspace)
        except PathEscapeError:
            return {"error": "attachment path escapes the workspace"}, 400
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            # Never silently clobber a same-named earlier upload.
            stem, suffix = target.stem, target.suffix
            n = 1
            while target.exists():
                target = target.with_name(f"{stem}-{n}{suffix}")
                n += 1
            target.write_bytes(raw)
        except OSError as exc:
            _log.warning("upload failed", exc_info=True)
            return {"error": f"Couldn't save this file: {exc.strerror or exc}."}, 500
        problem, chars = ("", 0) if picture else documents.check(target)
        if problem:
            with contextlib.suppress(OSError):
                target.unlink()
            return {"error": problem}, 415

        try:
            # Compare against the RESOLVED workspace: _resolve_contained hands
            # back a realpath, so on macOS (/tmp -> /private/tmp) and anywhere
            # with a symlinked project root the naive relative_to fails and the
            # chip ends up showing an absolute path.
            mention = str(target.relative_to(workspace.resolve())).replace("\\", "/")
        except ValueError:  # pragma: no cover - _resolve_contained guarantees it
            mention = str(target)
        self._note_upload_folder(workspace)
        kind = _upload_kind(target)
        original = str(name).replace("\\", "/").rsplit("/", 1)[-1].strip()
        chat.session.setdefault("uploads", {})[mention] = {
            "name": original,
            "size": len(raw),
            "kind": kind,
        }
        return {
            "ok": True,
            "name": target.name,
            "path": mention,
            "size": len(raw),
            "kind": kind,
            "chars": chars,
            # Said while there is still time to pick another model.
            "unseen": picture and chat.engine.sees_pictures(chat.model) is False,
        }, 200

    def read_picture(self, path: str) -> tuple[bytes, str] | None:
        """A picture someone sent, for the page to show in their message, or one that was made
        here. Only what save_upload or create_image wrote, and only pictures: this is not a way to
        read the workspace."""
        from .tools import PathEscapeError, _resolve_contained

        kind = _PICTURE_TYPES.get(Path(path).suffix.lower())
        if kind is None:
            return None
        with contextlib.suppress(PathEscapeError, OSError, ValueError):
            return _resolve_contained(path, image_engine.folder()).read_bytes(), kind
        # The chat may have been held while Cagentic worked in another folder, or was moved since.
        here = (
            *(chat.engine.state.workspace for chat in self._all_chats()),
            self._default_workspace,
        )
        for workspace in dict.fromkeys([*here, *self._folders_with_uploads()]):
            with contextlib.suppress(PathEscapeError, OSError, ValueError):
                target = _resolve_contained(path, workspace)
                if target.is_relative_to(_resolve_contained(UPLOAD_DIR, workspace)):
                    return target.read_bytes(), kind
        return None

    def show_file(self, path: str, how: str, chat: _Chat | None = None) -> tuple[dict, int]:
        """Open a file of a chat's folder on this computer, or show where it is.

        An older chat's file is in the folder Cagentic worked in at that time, so those count too."""
        from . import open_file
        from .tools import PathEscapeError, _resolve_contained

        found: Path | None = None
        workspace = (chat or self._open).engine.state.workspace
        places = (workspace, self._default_workspace, *self._remembered(_WORKED_IN))
        for folder in (*places, image_engine.folder()):
            try:
                there = _resolve_contained(path, folder)
                found = there if found is None or there.exists() else found
            except (PathEscapeError, OSError, ValueError):
                continue
            if found.exists():
                break
        if found is None:
            return {"error": "That file isn\u2019t in the folder Cagentic works in."}, 400
        if not path or not found.exists():
            return {"error": f"{found.name} isn\u2019t there any more."}, 404
        try:
            # A script that was sent along isn't opened, because opening one starts it.
            opens = how == "open" and open_file.opens(found)
            (open_file.open_file if opens else open_file.show_in_folder)(found)
        except (OSError, ValueError):
            _log.warning("could not open a file", exc_info=True)
            instead = " You can still show it in its folder." if how == "open" else ""
            return {"error": f"{found.name} couldn\u2019t be opened.{instead}"}, 500
        return {"ok": True}, 200

    def _note_upload_folder(self, workspace: Path) -> None:
        """Remember that chats keep attachments in this folder. Once Cagentic works in another one,
        their pictures still have to be found, and deleted with them."""
        if str(workspace) not in storage.list_values(_UPLOAD_FOLDERS):
            storage.put(_UPLOAD_FOLDERS, str(workspace), str(workspace))

    @staticmethod
    def _remembered(kind: str) -> list[Path]:
        return [Path(folder) for folder in map(str, storage.list_values(kind))]

    def _folders_with_uploads(self) -> list[Path]:
        return self._remembered(_UPLOAD_FOLDERS)

    def context_status(self, chat: _Chat | None = None) -> dict:
        """The context meter for a chat, whether or not a reply is running."""
        chat = chat or self._open
        with self._model_lock:
            if chat.emit is None:  # what Ollama said about the model since it was chosen
                self._fit_to_model(chat.engine, ask=False)
        return {"id": chat.id, **chat.engine.context_usage()}

    def current_chat(self, chat: _Chat | None = None) -> dict:
        """A chat as a window shows it; the open one when none is named."""
        chat = chat or self._open
        _name_user_messages(chat.engine.messages)
        reply = self.reply_in(chat.id)
        if reply is not None:
            reply.settled.wait(5)  # an edit is about to take out what it replaces
            reply = None if reply.over else reply
        if reply is None:
            self._seen(chat.id)
        messages = list(chat.engine.messages)
        current: dict[str, Any] = {
            "id": chat.id,
            "title": chat.session.get("title") or "New chat",
            "model": chat.spec,
            "messages": self.render_messages(
                messages if reply is None else _asked_so_far(messages, reply),
                chat.session.get("uploads"),
                chat.engine.state.edit_history,
            ),
            # A new chat isn't in the list yet, so nothing else says which project it was started in.
            "project_id": chat.session.get("project_id") or "",
        }
        if reply is not None:
            # What has been written of it comes from /api/chat/events, and so does the rest: a
            # page that comes later sees what one that never left has seen.
            for later in ("notes", "ending"):
                current["messages"][-1].pop(later, None)
            current["reply"] = {
                "id": reply.id,
                "age": int(reply.age * 1000),
                "events": reply.written,
            }
        if chat.missing_folder and current["messages"]:
            current["messages"][-1].setdefault("notes", []).append(
                {
                    "kind": "warn",
                    "text": f"This chat belongs to the folder {chat.missing_folder}, which can't "
                    f"be opened. Cagentic works in {chat.engine.state.workspace} instead. To use "
                    "another folder, ask for it here.",
                }
            )
        if chat.session.get("project") is not None:
            current["project"] = chat.session["project"]
        if instead := self._stands_in_for(chat):
            current["stands_in_for"] = instead
        # So a client can show which profile and approval mode this chat is on without
        # having to remember what it last asked for.
        current["chat_config"] = self.chat_config(chat.session)
        return current

    def new_chat(self, project: dict | None = None) -> dict:
        """Open a new chat. It is in no file until something is said in it."""
        return self.current_chat(self._show(self._begin_chat(project)))

    def _begin_chat(self, project: dict | None = None, chat_id: str = "") -> _Chat:
        if project is not None:
            project = self.validate_project(project)
        session = sessions.make(self.default_model, project=project)
        if re.fullmatch(r"[0-9a-f]{12}", chat_id):  # a window goes on under the id it has
            session["id"] = chat_id
            for folder in projects.list_all():
                if chat_id in folder["chats"]:
                    session["project_id"] = folder["id"]
        chat = self._bring_in_chat(session, needed=True)
        session["model"] = chat.spec
        if project is not None:
            sessions.save(session)
        return chat

    def validate_project(self, project) -> dict:
        if not isinstance(project, dict):
            raise WorkspaceError("project must be an object with kind and value")
        kind, value = project.get("kind"), project.get("value")
        if kind == "gatewayFolder":
            return {"kind": kind, "value": str(self.workspace_policy.validate(value))}
        if kind == "repository":
            value = str(value or "").strip()
            if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", value):
                raise WorkspaceError("repository project value must be owner/repository")
            return {"kind": kind, "value": value}
        raise WorkspaceError("project kind must be repository or gatewayFolder")

    def pin_collama_project(self, project, chat: _Chat | None = None) -> dict:
        """Validate and assign once; callers must hold the chat's lock."""
        chat = chat or self._open
        requested = self.validate_project(project)
        existing = chat.session.get("project")
        if existing is not None and existing != requested:
            raise WorkspaceError("session project is immutable", 409)
        if existing is None:
            chat.session["project"] = requested
            try:
                self._activate_session_project(chat, needed=True)
            except Exception:
                chat.session["project"] = None
                raise
            sessions.save(chat.session)
        else:
            self._activate_session_project(chat, needed=True)
        return requested

    def _activate_session_project(self, chat: _Chat, needed: bool = False) -> None:
        """Work where a chat works: in its project's folder, in the one it was moved to, or in the
        usual one.

        `needed` is for a client that names the folder: it must not get another one. The page opens
        the chat all the same and says which folder is missing. It refused to, and nothing in that
        chat could be read any more.
        """
        session, state = chat.session, chat.engine.state
        pinned = session.get("project")
        project = pinned if isinstance(pinned, dict) else {}
        workspace, repository = self._default_workspace, None
        boundary, missing = None, ""
        if project.get("kind") == "gatewayFolder":
            try:
                workspace = boundary = self.workspace_policy.validate(project.get("value"))
            except WorkspaceError:
                if needed:
                    raise
                missing = str(project.get("value") or "")
        elif project.get("kind") == "repository":
            repository = project.get("value")
        moved = str(session.get("workspace") or "")
        if moved and boundary is None:
            if os.path.isdir(moved):
                workspace, missing = Path(moved), ""
            else:
                missing = missing or moved
        chat.opened_in, chat.missing_folder = workspace, missing
        state.update(
            workspace=workspace,
            default_repository=repository,
            workspace_boundary=boundary,
            worktree_stack=[],
        )
        self._apply_project_text(chat.engine, session)

    @staticmethod
    def _apply_project_text(engine, session: dict) -> None:
        """Give the engine that answers in this chat its project's instructions and background.

        Every way in and out of a project goes through here. A chat answered from a phone had
        neither, and a deleted project's instructions went on being sent until another chat was
        opened."""
        project = projects.load(session.get("project_id") or "") or {}
        context = [project.get("context") or ""]
        pinned = session.get("project") or {}
        if pinned.get("kind") == "gatewayFolder" and engine.state.workspace_boundary:
            context.append(
                f"Pinned gateway folder project: {pinned.get('value')}. Use it as the working "
                "directory."
            )
        elif pinned.get("kind") == "repository":
            context.append(
                f"Pinned GitHub repository project: {pinned.get('value')}. Use it as the default "
                "repository for GitHub operations."
            )
        engine.project_system_prompt = project.get("system_prompt") or ""
        engine.project_context = "\n\n".join(text for text in context if text)
        engine.refresh_system_prompt()

    def shown_chat(self, chat_id: str, empty: bool = False) -> _Chat:
        """The chat a window is showing; the open one for a client that doesn't say.

        Every window can show another chat: the desktop app, a browser tab, the side panel in
        Chrome. What was typed in one went into whatever another had opened last, and Regenerate
        there deleted messages from it. `empty` means the window shows a new chat, which is in no
        file yet.
        """
        if not chat_id:
            return self._open
        chat = self._find_chat(chat_id)
        if chat is None and empty:
            chat = self._begin_chat(chat_id=chat_id)
        if chat is None:
            raise _Refused(409, "This chat was deleted in another window.", "gone")
        return chat

    def open_shown_chat(self, chat_id: str, empty: bool = False) -> _Chat:
        """The same, and it is the open chat from here on: something is done in it."""
        return self._show(self.shown_chat(chat_id, empty))

    def load_chat(self, chat_id: str, job: str = "") -> dict:
        """Open a chat. With a *job*, in the version of it that started this one."""
        chat = self._find_chat(chat_id)
        if chat is None:
            return {"error": "It has been deleted."}
        if chat.lock.acquire(blocking=False):  # not while a reply is adding to it
            try:
                self._catch_up(chat)
                if job and (its := versions.reveal(chat.engine.messages, background.started(job))):
                    chat.engine.messages = its
                    self._save_current(chat, touch=False)
            finally:
                chat.lock.release()
        return self.current_chat(self._show(chat))

    def delete_chat(self, chat_id: str, shown: bool = False) -> dict:
        """Delete a chat, and with it the reply that is being written in it, if there is one.

        *shown* says that the window which asks is showing it. That one gets a new chat, and so
        does whoever opens a window next, if it was the open one.
        """
        chat = self._known(chat_id)
        if chat is not None:
            chat = self._interrupt_turn(chat)
            if chat is None:
                return {"error": _NOT_STOPPED}
        try:
            self._end_beside(background.started_for(chat_id))
            proactive.dismiss_about("background", chat_id, gone=True)
            # Asked while the chat is still there to say where it kept them.
            folder = _safe_upload_name(chat_id)
            attachments = [kept / folder for kept in self._upload_folders()] if folder else []
            try:
                sessions.delete(chat_id)
            except OSError as exc:
                # Windows won't delete a file another program has open, a backup for instance.
                _log.warning("could not delete chat %s", chat_id, exc_info=True)
                in_use = "Another program is using its file. Try again in a moment."
                return {"error": storage.cannot_save(exc) or in_use}
            for copies in attachments:
                shutil.rmtree(copies, ignore_errors=True)
            storage.compact(worth=0.25)
            # Remove from any project
            for proj in projects.list_all():
                if chat_id in proj.get("chats", []):
                    projects.remove_chat(proj["id"], chat_id)
            if chat is not None:
                self._forget(chat)
            if shown or chat is self._open:
                # Never another old chat: whatever was typed next went into that one.
                self._show(self._begin_chat())
            return {
                "chats": self.list_chats(),
                "current": self.current_chat(),
                "projects": self.list_projects(),
            }
        finally:
            if chat is not None:
                chat.lock.release()

    def _forget(self, chat: _Chat) -> None:
        """A chat was deleted: nothing that still holds it stores it again."""
        with self._chat_lock:
            chat.deleted = True
            if self._chats.get(chat.id) is chat:
                del self._chats[chat.id]
            self._left.pop(chat.id, None)
        chat.engine.reset()
        with self._replies_lock:
            self._replies.pop(chat.id, None)

    @staticmethod
    def _is_first_message(messages: list[dict]) -> bool:
        return not any(m.get("role") == "user" for m in messages)

    @staticmethod
    def _ask_title(client, model: str, msgs: list[dict], count=None) -> str:
        """Ask *model* for a 3-6 word title; "" when it can't give one. *count* hears what that
        used."""
        convo = "\n".join(f"{m['role']}: {_clean(m.get('content') or '')[:300]}" for m in msgs[:4])
        # What to do comes last. Before the message, the message was often what got done: "what is a
        # comet made of?" was answered, in place of a name (Muse Glimmer 1.5, Dec 2026).
        prompt = f"A chat begins like this:\n\n{convo}\n\n{_NAME_IT}"
        try:
            # A new chat is named before its first reply starts, so this call is time the user
            # waits through: a local model is asked not to reason about five words first.
            title = _as_title(_clean(ask_briefly(client, model, prompt, count=count)))
        except Exception:
            if not hang_up.stopped():
                _log.warning("autotitle: model call failed, falling back", exc_info=True)
            return ""
        # A small model can repeat what it was asked for: a chat was called "3-6 plain words". With a
        # 3 in the message as well, the whole request was taken for a name.
        words, asked, said = (
            set(re.findall(r"\w+", text.casefold())) for text in (title, _NAME_IT, convo)
        )
        if len(words) > 2 and title.casefold() in _NAME_IT.casefold():
            return ""
        # "look around my computer", asked for a name, is often called just that. It has that name
        # already, and the next try has the reply to go by.
        if any(_same_words(title, str(m.get("content") or "")) for m in msgs):
            return ""
        return title if words - asked or words & said else ""

    def _list_chat(self, chat: _Chat, emit, save) -> str:
        """Put a new chat in the sidebar, under its first words. Returns those, for a model to
        find a better name, or "" when it needs none: the person can give it one ("/new My title").
        One that begins with "hi" is called that until a message says what it is about.

        As soon as the message is in it. The model can take minutes to load, and leaving the chat
        in that time, or closing the app, lost the message for good: it was in no list, in no file
        and no longer in the box.
        """
        session = chat.session
        # What the person said, without what tools answered: after "hi" and a reply with a few steps
        # a chat was no longer new, and kept that name.
        said = [text for role, text in sessions.spoken(chat.engine.messages) if role == "user"]
        if len(said) > _STILL_NEW or not said:
            return ""
        *before, asked = said
        called = session.get("title")
        if not before:
            unnamed = called in (None, "", "untitled", "New chat")
        else:
            if _says_little(asked) or not all(map(_says_little, before)):
                return ""
            if called and called == chat.named_early:
                return str(called)
            unnamed = called == _first_words(before[0])
        if unnamed:
            session["title"] = _first_words(asked)
        if unnamed or not before:
            self._show_title(session, emit, save)
        return session["title"] if unnamed and not _says_little(asked) else ""

    @staticmethod
    def _still_unnamed(chat: _Chat) -> None:
        """See whether a chat that isn't new still goes by its first words, for `_name_later`.

        Which chats had no name yet was only known until the app was closed or the first reply was
        asked for again, and those kept the message for good (Dec 2026). So it goes by the title
        itself. "Write a poem" is too short to name a chat after, but its reply says enough.
        """
        if chat.unnamed or chat.name_tries >= NAME_TRIES:
            return
        said = [text for role, text in sessions.spoken(chat.engine.messages) if role == "user"]
        about = [text for text in said if not _says_little(text) or len(text.split()) > 2]
        title = str(chat.session.get("title") or "")
        if about and title in map(_first_words, (said[0], about[0])):
            chat.unnamed = title

    @staticmethod
    def _show_title(session: dict, emit, save) -> None:
        save()
        emit("chat_titled", {k: session.get(k) for k in ("id", "title", "project_id")})

    def _name_chat(self, chat: _Chat, words: str, emit, call, save) -> None:
        """Have the model name a new chat, which has been called *words* so far.

        Mete's call (Dec 21): the title used to be written after the reply, and
        before the stream ended, so on a large local model a finished reply kept
        Stop up for minutes. Now it comes first, from the user's message alone.
        It is no reason to wait long for an answer, though: a model that needs more than
        TITLE_PATIENCE is hung up on, and from then on names its chats after the reply, when
        nobody waits for it (`_name_later`).
        Not every client's request can be hung up on, so it runs on its own thread while
        this waits for Stop: New chat still answers at once.

        A cloud model can do both at once, so there the reply doesn't wait at all.
        Most of them think about any question, and every new chat began a few seconds late.
        """
        from . import subagent

        engine, client, spec = chat.engine, chat.engine.client, self._spec_of(chat.engine)
        model = engine.model
        chat.unnamed = words
        if spec in self._slow_to_name or chat.spoken:  # a pause in a conversation is long
            return
        # An attachment by its name. Its whole path ended up in the sidebar.
        said = [
            {"role": role, "content": sessions.plain_words(text)}
            for role, text in sessions.spoken(engine.messages)[-4:]
        ]

        def ask() -> str:
            return self._ask_title(client, model, said, engine.count_cost)

        def give(title: str, naming: _Naming) -> None:
            with self._chat_lock:
                if not title or naming.late or self._named_by_hand(chat.session, words):
                    return
                chat.session["title"], chat.unnamed = title, ""
            self._show_title(chat.session, emit, save)

        if is_paid(spec, engine.config or {}) or re.search(r"[:-]cloud$", model):
            # From its own thread: a model can think for a minute before the reply has its next event.
            # The reply stores its chat with every step, and the name with it.
            client, save = subagent.own_client(engine), lambda: None
            chat.naming = _Naming(ask, give)
            return
        naming = _Naming(ask)
        while naming.is_alive() and not call.ended:
            if chat.behind is not None:  # it isn't slow, it answers another chat first
                naming.until = time.monotonic() + TITLE_PATIENCE
            elif time.monotonic() > naming.until:
                self._slow_to_name.add(spec)
                break
            naming.join(0.1)
        naming.call.hang_up()
        if not call.ended:
            give(naming.title, naming)

    @staticmethod
    def _wait_for_name(chat: _Chat, call) -> None:
        """The reply is over, and a name was being thought of beside it: that has what is left of
        its time, unless Stop is pressed."""
        naming = chat.naming
        while naming and naming.is_alive() and not call.ended and time.monotonic() < naming.until:
            naming.join(0.1)

    def _name_later(self, chat: _Chat, naming: _Naming | None) -> None:
        """A reply has ended, and its chat still goes by its first words: have the model name it now.

        Only a model that was quick enough before the reply ever named a chat. With one that is
        larger than the graphics card, or that thinks before every answer, each of them was called
        what the person had typed (Mete, Dec 2026). Nobody waits for this one, so it takes as
        long as it takes, and a message goes first. A model that has left the memory isn't loaded
        for it; the next reply is another chance.

        *naming* is a cloud model's that is still thinking: it is paid for already.
        """
        from . import subagent

        engine, chat_id = chat.engine, chat.id
        with self._chat_lock:
            if naming is not None:
                naming.late = True
            words = chat.unnamed
            if not words or self._quitting or chat_id in self._naming_late:
                return
            self._naming_late.add(chat_id)

        def ask() -> str:
            if naming is not None:
                naming.join(LATE_NAME)
                naming.call.hang_up()
                return naming.title
            client, model = subagent.own_client(engine), engine.model
            # With the reply: what a chat is about is often only clear from that.
            said = [
                {"role": role, "content": sessions.plain_words(text)}
                for role, text in sessions.spoken(engine.messages)[-4:]
            ]
            with self._errand(engine, self._replying) as call:
                self._ahead.stop()  # it would only have to wait for that
                title = self._ask_title(client, model, said, engine.count_cost)
                if not call.ended:
                    # One bad answer was the end of it, and the next reply says more.
                    chat.name_tries += not title
                    if title or chat.name_tries >= NAME_TRIES:
                        chat.unnamed = ""
                return title

        def work() -> None:
            try:
                title = ask()
                if title and self._give_late(chat, words, title) and chat is self._open:
                    # The model has just read something else than this chat.
                    self.read_ahead(chat)
            except Exception:
                _log.warning("could not name chat %s after its reply", chat_id, exc_info=True)
            finally:
                self._naming_late.discard(chat_id)

        threading.Thread(target=work, name="cagentic-late-title", daemon=True).start()

    def _give_late(self, chat: _Chat, words: str, title: str) -> bool:
        with self._chat_lock:
            # It can have been put away and opened again meanwhile.
            known = self._known(chat.id)
            session = known.session if known is not None else sessions.load(chat.id)
            if chat.deleted or session is None or self._named_by_hand(session, words):
                return False
            sessions.note(session, title=title)
            for entry in {id(c): c for c in (chat, known) if c is not None}.values():
                entry.unnamed = ""
                said = [
                    text for role, text in sessions.spoken(entry.engine.messages) if role == "user"
                ]
                entry.named_early = title if all(map(_says_little, said)) else ""
            self._named_late += 1
        return True

    @staticmethod
    def _named_by_hand(session: dict, given: str) -> bool:
        """Whether the person has named this chat since it was called *given*, here or elsewhere.
        That name is never replaced by one a model thought of."""
        elsewhere = sessions.newer(session)
        if elsewhere is not None and elsewhere["title"] != given:
            session["title"] = elsewhere["title"]
        return session["title"] != given

    def rename_chat(self, chat_id: str, title: str) -> dict:
        if self._note_in_chat(chat_id, title=(title or "").strip() or "New chat") is None:
            return {"error": _CHAT_GONE}
        return {"chats": self.list_chats()}

    def _note_in_chat(self, chat_id: str, **fields: Any) -> dict | None:
        """Change what stands beside the messages of a chat, open or not, also while a reply is
        written in it. Returns the chat, None when there is no such chat."""
        with self._chat_lock:  # a step of its reply can be on its way to the disk
            chat = self._known(chat_id)
            session = chat.session if chat is not None else sessions.load(chat_id)
            if session is not None:
                sessions.note(session, **fields)
        return session

    # -- projects ------------------------------------------------------------

    def list_projects(self) -> list[dict]:
        return projects.list_all()

    def _name_taken(self, name: str, besides: str = "") -> str:
        """Two projects of one name looked the same everywhere, and which was which was a guess."""
        wanted = " ".join(name.split()).casefold()
        for other in projects.list_all():
            if other["id"] != besides and " ".join(other["name"].split()).casefold() == wanted:
                return f"There is already a project called “{other['name']}”."
        return ""

    def create_project(self, name: str, color: str | None = None) -> dict:
        if taken := self._name_taken(name):
            return {"error": taken}
        proj = projects.create(name, color)
        return {"project": proj, "projects": self.list_projects()}

    def delete_project(self, project_id: str) -> dict:
        try:
            projects.delete(project_id)
        except OSError:
            _log.warning("could not delete project %s", project_id, exc_info=True)
            return {"error": "Another program is using its file. Try again in a moment."}
        self._apply_project_texts()
        return {"projects": self.list_projects()}

    def _apply_project_texts(self) -> None:
        for chat in self._all_chats():
            self._apply_project_text(chat.engine, chat.session)

    def rename_project(self, project_id: str, name: str) -> dict:
        if taken := self._name_taken(name, besides=project_id):
            return {"error": taken}
        proj = projects.rename(project_id, name)
        return {"project": proj, "projects": self.list_projects()}

    def add_chat_to_project(self, project_id: str, chat_id: str) -> dict:
        if self._known(chat_id) is None and sessions.load(chat_id) is None:
            return {"error": _CHAT_GONE}  # "Moved to Garden", it said, and nothing was there
        proj = projects.add_chat(project_id, chat_id)
        if proj is None:
            # Filing into a project that is gone used to stamp the chat with its id anyway,
            # and the chat then vanished from every group in the sidebar but "Chats".
            return {"error": "That project no longer exists."}
        # A chat is in one project. Moving it left it listed in the old one as well, so
        # that project kept counting it.
        for other in projects.list_all():
            if other["id"] != project_id and chat_id in other.get("chats", []):
                projects.remove_chat(other["id"], chat_id)
        # In the chat as well, and in the copy that is in memory: what is there is flushed back to
        # disk (`_save_current`), and filing the open chat did nothing.
        self._note_in_chat(chat_id, project_id=project_id)
        if (chat := self._known(chat_id)) is not None:
            self._apply_project_text(chat.engine, chat.session)
        return {
            "project": proj,
            "projects": self.list_projects(),
            "chats": self.list_chats(),
        }

    def remove_chat_from_project(self, project_id: str, chat_id: str) -> dict:
        proj = projects.remove_chat(project_id, chat_id)
        chat = self._known(chat_id)
        data = sessions.load(chat_id) if chat is None else chat.session
        if data and data.get("project_id") == project_id:
            self._note_in_chat(chat_id, project_id="")
        if chat is not None:
            self._apply_project_text(chat.engine, chat.session)
        return {
            "project": proj,
            "projects": self.list_projects(),
            "chats": self.list_chats(),
        }

    def update_project_config(
        self, project_id: str, system_prompt: str, context: str, name: str = ""
    ) -> dict:
        # The rest is kept even when the name can't be: it is what took the writing.
        taken = self._name_taken(name, besides=project_id)
        proj = projects.update_config(project_id, system_prompt, context, "" if taken else name)
        if proj is None:
            return {"error": "That project no longer exists."}
        self._apply_project_texts()
        return {"project": proj, "projects": self.list_projects(), "name_taken": taken}

    # -- personal OS --------------------------------------------------------

    def _model_in_use(self, quiet: float = 0.0) -> bool:
        """Is the person waiting for a reply, or was the last one less than *quiet* seconds ago?"""
        if self._replying():
            return True
        said = [float(self.session.get("updated_at") or 0)] if self.session.get("messages") else []
        return time.time() - max(self._last_reply, *said, 0.0) < quiet

    def _run_proactive_routine(self, routine: dict) -> str | None:
        """Run one due routine as an unattended agent turn (routine_agent.py).

        Returns None to be asked again later: the person and the routine share one model. While
        a reply is written, and for a few minutes after it, the routine waits: starting in between
        two messages makes a local model read the whole chat again for the next one. A message
        that comes while it runs goes first, and the routine goes on afterwards. It doesn't hold
        the turn lock: the message would have bounced off "still working" for the whole run.
        """
        from . import routine_agent, subagent

        # Pressed "Run now": then only a reply that is being written comes first.
        quiet = 0.0 if routine.get("asked") else ROUTINE_QUIET
        shared = _parse_model(self._model_spec)[0] not in ("openai", "anthropic")
        if shared and self._model_spec and self._model_in_use(quiet):
            return None
        if not self._model_spec:
            raise routine_agent.RoutineFailed(
                "No model is chosen yet. Choose one at the top of the window, then run it again.",
                "cant_run",
            )
        web = bool(routine.get("web"))
        if web and not permissions.tool_is_enabled("web_search", self.agent.state):
            raise routine_agent.RoutineFailed(
                "It needs the web, and that is switched off in Settings > Tools.", "cant_run"
            )
        if not self._routine_lock.acquire(blocking=False):
            return None
        try:
            self._routine_stop.clear()
            self._routine_id = str(routine.get("id") or "")
            with self._model_lock:  # one model, whatever is being chosen at this moment
                spec = self._spec_of(self.engine)
                # Its own client where the shared one is not thread-safe (the
                # cloud clients' requests.Session) — a chat may start mid-run.
                client = subagent.own_client(self.engine)
                worker = SimpleNamespace(
                    client=client,
                    model=self.engine.model,
                    state=SimpleNamespace(active_model_spec=spec),
                )
            run = None
            with self._errand(worker, lambda: self._model_in_use(quiet)) as call:
                self._routine_call = call
                try:
                    if self._runs_here(worker):
                        # "Run now" is the person's own word, as a message to that model is.
                        asked = routine.get("asked")
                        if not asked and not self._routine_may_load(self._routine_id, spec):
                            return None
                        self._bring_in_model(worker, lambda *_: None, call)
                    if not call.ended:
                        run = routine_agent.run_routine(
                            routines.build_prompt(routine),
                            client=client,
                            model=worker.model,
                            spec=spec,
                            config=self.config,
                            workspace=self._default_workspace,
                            home=self.engine.state.home,
                            tools_enabled=takes_tools(spec, self.config),
                            permission_rules=self.engine.state.permission_rules,
                            web=web,
                            stop_asked=self._routine_stop.is_set,
                        )
                except Exception as exc:
                    if not call.ended:
                        gone = getattr(exc, "code", "") == "not_installed"
                        # That reason has the exact name, which is what a terminal needs typed.
                        if gone and (why := self._why_not(spec)):
                            raise routine_agent.RoutineFailed(why, "not_installed") from exc
                        raise
            if run is None or (call.ended and not run.actions):
                if self._routine_stop.is_set():
                    raise routine_agent.RoutineFailed("You stopped it.", "stopped")
                if call.why:
                    raise routine_agent.RoutineFailed(call.why)
                return None  # a chat needed the memory, or the app is quitting
            run.text = _clean(run.text)
            said = run.render()
            if routines.get_routine(self._routine_id):  # or it was deleted meanwhile
                chat = routine_agent.keep(routine, said, spec or self._model_spec, run.stats)
                routines.keep_chat(self._routine_id, chat)
            return said
        finally:
            self._routine_id = ""
            self._routine_lock.release()

    def _routine_may_load(self, routine: str, spec: str) -> bool:
        """Whether a routine can have its model now: it is in memory, or nothing else is.

        Loading it unseen would push out a model somebody is using, here or in another program.
        That one leaves by itself some time after its last use, so the routine waits for that.
        """
        from . import routine_agent

        key = self._model_id(spec)
        inside = [row for row in self.memory_status()["models"] if row["state"] != "error"]
        if not inside or any(self._model_id(row["name"]) == key for row in inside):
            self._routine_waits.pop(routine, None)
            return True
        if time.time() - self._routine_waits.setdefault(routine, time.time()) < ROUTINE_PATIENCE:
            return False
        del self._routine_waits[routine]
        there, wanted = map(self._called, (inside[0]["name"], spec))
        raise routine_agent.RoutineFailed(
            f"{there} stayed in memory, so {wanted} wasn't loaded for it."
        )

    def notices(self) -> dict:
        """What waits for the person: a reminder that is due, an event, a routine's result."""
        board = proactive.board()
        for item in board["items"]:
            # Whether the system showed it too. If not, the page says it when it comes.
            item["announced"] = item["id"] not in self.proactive_monitor.for_the_page
        now = time.time()
        jobs = [job for work in background.executors() for job in work.list()]
        if any(job.status == "running" or now - job.finished_at < 3 * LOOKING for job in jobs):
            # A person who has gone on to another chat hears here how it ends (`_hear`).
            board["next"] = min(board["next"], 2.0)
        # Also with the notifications off. The page doesn't ask for `chat_marks` all day because of
        # a server, and the list of chats said nothing of its end until the page was loaded again.
        board["chats"] = list(self._unseen)
        # Turned on in another window, the browser's side panel said nothing of it.
        board["free"] = bool(self.agent.state.yolo)
        return board

    def answer_notice(self, data: dict) -> dict:
        action = str(data.get("action") or "")
        try:
            if action == "read_all":
                proactive.mark_all_read()
                return self.notices()
            said = proactive.answer(str(data.get("id") or ""), action, str(data.get("until") or ""))
        except ValueError as exc:
            return {"error": str(exc)}
        return {**self.notices(), "said": said}

    def planned(self) -> dict:
        """What Settings > Notifications lists: all that Cagentic will say or do by itself."""
        return {
            "reminders": [
                {"id": r.id, "text": r.text, "when": _sentence(r.due()) or "Without a time"}
                for r in reminders.list_all()
            ],
            "routines": [self._planned_routine(r) for r in routines.list_routines()],
        }

    def _planned_routine(self, routine: dict) -> dict:
        rid, ran = routine["id"], when.say(float(routine.get("last_run_at") or 0))
        failing = self.proactive_monitor.failing.get(rid)
        running = self._routine_lock.locked() and self._routine_id == rid
        if running:
            state = "Running now…"
        elif routines.is_asked(rid):
            # Models on this computer answer one after the other.
            waits = self._model_in_use() and _parse_model(self._model_spec)[0] not in CLOUD
            state = "It starts when the reply is done." if waits else "Starting…"
        elif failing:
            state = f"It couldn't run yet, and is tried again in a few minutes. {failing[2]}"
        elif routines.is_due(routine):
            state = "It is due, and starts when nothing was said for a few minutes."
        elif routine.get("last_error"):
            state = f"It didn't run {ran}. {routine['last_error']}"
        else:
            state = f"Last run {ran}" if routine.get("last_run_at") else "Not run yet"
        coming = routine.get("next_run_at")
        times = [_sentence(routines.say_times(routine))]
        times += [f"next {when.say(coming)}"] if coming else ["off"]
        times += ["uses the web"] if routine.get("web") else []
        return {
            "id": rid,
            "name": routine["name"],
            "task": routine.get("prompt") or "",
            "when": " · ".join(times),
            "enabled": bool(coming),
            "running": running or routines.is_asked(rid),
            "state": state,
            "failed": bool(failing or routine.get("last_error")) and not running,
            "chat": routine.get("chat") or "",
        }

    def change_planned(self, data: dict) -> dict:
        """The buttons in those lists."""
        item, action, said = str(data.get("id") or ""), str(data.get("action") or ""), ""
        found: Any = None
        if data.get("kind") == "reminder":
            if action == "done":
                found = reminders.done(item)
                back = found.due_at if found and found.repeat else None
                said = f"Done. It comes back {when.say(back)}." if back else "Done."
            elif action == "delete":
                found, said = reminders.delete(item), "Reminder deleted."
        elif action == "run":
            if not self.proactive_monitor.running:
                return {"error": 'Turn on "Reminders, deadlines and routines" first.'}
            found = routines.run_now(item)
        elif action in ("on", "off"):
            found = routines.update_routine(item, enabled=action == "on")
        elif action in ("stop", "delete"):
            routines.not_now(item)
            if self._routine_id == item:
                self._routine_stop.set()
                self._routine_call.hang_up()
            found = routines.get_routine(item)
            if action == "delete":
                found, said = routines.delete_routine(item), "Routine deleted."
        if not found:
            return {"error": "That is gone. It was deleted somewhere else."}
        return {**self.planned(), "said": said}

    # -- settings -----------------------------------------------------------

    def get_settings(self) -> dict:
        self._follow_settings_file()
        # Collect models from all configured providers, flattened to one list.
        all_provider_models = _all_models(self.config, cached_only=True)
        models: list[str] = []
        for _provider, mlist in all_provider_models.items():
            models.extend(mlist)
        # Current model shown with provider prefix if cloud.
        chat = self._open
        current, default = map(self._as_listed, (chat.spec, self.default_model))
        models = list(dict.fromkeys(models))
        models = [m for m in dict.fromkeys((current, default)) if m and m not in models] + models
        raw_gw_cfg = self.config.get("gateway")
        gw_cfg = raw_gw_cfg if isinstance(raw_gw_cfg, dict) else {}
        raw_proactive_cfg = self.config.get("proactive")
        proactive_cfg = raw_proactive_cfg if isinstance(raw_proactive_cfg, dict) else {}
        try:
            raw_port = gw_cfg.get("port", 8700)
            gateway_port = 0 if isinstance(raw_port, bool) else int(raw_port)
        except (TypeError, ValueError):
            gateway_port = 8700
        if not 1 <= gateway_port <= 65535:
            gateway_port = 8700
        return {
            "model": current,  # answers in the open chat, which another window may be showing
            "chat": chat.id,
            "default_model": default,  # what new chats begin with
            "models": models,
            "temperature": self.agent.engine.temperature,
            "tuning": tuning.values(self.config),
            "tuning_defaults": tuning.defaults(),
            "user_name": self.agent.state.user_name or "",
            "stream": self.agent.engine.stream,
            "yolo": self.agent.state.yolo,
            "approvals": permissions.standing_answers(self.engine.state),
            "gateway_port": gateway_port,
            # Where it listens now: another one after a change, or when that port was taken.
            "gateway_port_active": self.port,
            "gateway_auto_start": command_utils.boolean_value(gw_cfg.get("auto_start", True), True),
            "panels": self.panels_enabled,
            # The Windows AppContainer is opt-in (appcontainer.py says why); the
            # row only shows where it exists.
            "windows_sandbox": _sandbox_windows_enabled(self.config),
            "windows_sandbox_available": os.name == "nt",
            "proactive_enabled": command_utils.boolean_value(
                proactive_cfg.get("enabled", True), True
            ),
            "desktop_notifications": command_utils.boolean_value(
                proactive_cfg.get("desktop_notifications", True), True
            ),
            "system_prompt": self._user_system_prompt or "",
            "response_style": self._response_style,
            "effort": getattr(self.agent.state, "effort", "medium"),
            "tool_groups": self._tool_group_settings(),
            "connections": self.connections(),
            "commands_confined": self._commands_confined(),
            "memory_enabled": "memory" in active_groups(self.agent.state.tool_groups),
            "memory_learn": _learn.enabled(self.config),
            "providers": self._provider_settings(all_provider_models),
            "lan": command_utils.boolean_value(gw_cfg.get("lan", False), False),
            "lan_active": self.lan,
            "lan_url": self.lan_url() if self.lan else "",
            "tailscale": self.tailnet.status(self.port),
            "workspace": str(self.engine.state.workspace),
            # Where chats work that have no folder of their own, and its name for a sentence.
            "workspace_folder": str(self._default_workspace),
            "workspace_words": in_words(self._default_workspace),
            "version": __import__("cagentic").__version__,
            "file_problem": _config.file_problem(),
            "data_problem": storage.problem(),
        }

    def _tool_group_settings(self) -> list[dict]:
        active = active_groups(self.agent.state.tool_groups)
        entries = mcp_config.servers_in(self.config)
        servers = sorted(name for name, it in entries.items() if mcp_config.switched_on(it))
        groups = []
        for name in dict.fromkeys([*GROUP_LABELS, *TOOL_GROUPS]):
            if name not in TOOL_GROUPS:
                continue
            label, hint = GROUP_LABELS.get(name, (name.capitalize(), ""))
            if name == "shell":
                hint = self._commands_reach()
            elif name == "mcp" and servers:
                hint = f"Use {', '.join(servers)}."
            groups.append(
                {
                    "name": name,
                    "label": label,
                    "hint": hint,
                    "enabled": self.panels_enabled if name == "widgets" else name in active,
                    # One that somebody set up is no longer a detail.
                    "more": (name in FOLDED_GROUPS or name not in GROUP_LABELS)
                    and not (name == "mcp" and entries),
                }
            )
        return groups

    def _commands_reach(self) -> str:
        """The Commands row. It said "each one confined to the workspace" on every computer, also
        on those where the approval card said that a command can change any file."""
        if self._commands_confined():
            return "Run commands. They can only change files in its folder."
        return "Run commands. They can change any of your files."

    def connections(self) -> dict:
        """What the tools that reach outside still need before they can do anything.

        Browser, GitHub and MCP could be switched on and said "Saved", and nothing told the
        person that each one needs something else as well."""
        state = self.agent.state
        from_env = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        token = state.github_token or from_env
        return {
            # While it is off nobody is told, and asking would put the extension's files in place.
            "browser": bridge_of(state, self.config).how_to_connect()
            if "browser" in active_groups(state.tool_groups)
            else {},
            "github": {
                "token": bool(token),
                "hint": self._key_hint(token),
                "from_env": bool(from_env) and not state.github_token,
                **self._github_said,
            },
            "web": self._search_settings(),
            **self._services(bool(token)),
            "life": self._accounts() if "life" in active_groups(state.tool_groups) else {},
        }

    def _search_settings(self) -> dict:
        """Who is asked when the web is searched, for the row under "Web". Never the key."""
        found = search_services.chosen(self.config)
        needs = found.service.needs if found else ""
        return {
            "service": found.service.id if found else "",
            "services": [
                {"id": s.id, "title": s.name, "needs": s.needs, "about": s.about, "link": s.link}
                for s in search_services.SERVICES
            ],
            "has": bool(needs and found and found.secret),
            "hint": self._key_hint(found.secret) if found and needs == "key" else "",
            "address": found.secret if found and needs == "address" else "",
            "works": self._search_said == "",
            "problem": self._search_said or "",
        }

    def _choose_search(self, data: dict) -> str:
        """Save which search service is asked, or the key or address of the chosen one, and try
        it. Returns what is wrong with what was typed.

        One search is made right away: a key with a letter missing would otherwise show only as
        searches that are no better than before."""
        if "search_service" in data:
            wanted = str(data["search_service"] or "")
            if wanted and wanted not in search_services.BY_ID:
                return "unknown search service"
            _config.set_value(self.config, "search.service", wanted)
        found = search_services.chosen(self.config)
        if "search_key" in data:
            if found is None or not found.service.needs:
                return "Choose a search service first."
            try:
                secret = search_services.as_pasted(found.service, str(data["search_key"] or ""))
            except ValueError as exc:
                return str(exc)
            place = search_services.place_of(found.service)
            _config.set_value(self.config, f"search.{place}", secret or None)
            found = search_services.chosen(self.config)
        self._search_said = None
        if found and (found.secret or not found.service.needs):
            self._search_said = search_services.check(found, not self.agent.state.insecure_ssl)
        return ""

    def _services(self, github: bool) -> dict:
        """The services that can be connected by their name, how each is doing, and the servers
        that somebody set up by hand."""
        manager, groups = self._mcp(), active_groups(self.agent.state.tool_groups)
        rows = {row["name"]: row for row in manager.overview()}
        services = []
        for one in mcp_catalog.SERVICES:
            row: dict = {"state": "", "said": "", "tools": None}
            name = manager.called(one) if one.url else ""
            if one.id == "github":
                if github and "github" in groups:
                    login = self._github_said.get("login")
                    row = {"state": "ready", "said": f"Signed in as {login}" if login else ""}
                row["problem"] = self._github_refused
            elif name in rows:
                row = rows.pop(name)
                row["problem"] = manager.refused.get(name, "")
            else:
                row["problem"] = manager.refused.get(one.id, "")
            services.append({**row, "id": one.id, "title": one.name, "about": one.about})
        return {
            "services": services,
            "mcp": {"servers": list(rows.values()), "problem": manager.file_problem},
        }

    def change_service(self, what: str, service: mcp_catalog.Service) -> dict:
        """Connect a service, call that off, or disconnect it."""
        state, manager = self.agent.state, self._mcp()
        if service.id == "github":
            self._github_refused = ""
            if what == "connect":
                try:
                    login = connections.connect_github(state, self.config)
                    self._github_said = {"login": login}
                except MCPError as exc:
                    # The box for a token is on the same page, and has just opened.
                    self._github_refused = (
                        str(exc)
                        .replace(
                            "Settings > Connections (/login github in the terminal)",
                            "the box below",
                        )
                        .replace("Settings > Connections", "the box below")
                    )
            elif what == "disconnect":
                self._use_github_token(None)
                self._update_tool_groups({"github": False})
                self._persist_command_config()
        elif what == "connect":
            connections.connect(state, self.config, service)
        elif name := manager.called(service):
            if what == "cancel" and (attempt := manager.attempts.get(name)):
                attempt.cancel()
                attempt.done.wait(3)  # so that the answer says it
            elif what == "disconnect":
                connections.disconnect(state, self.config, name)
        self._refresh_shared_prompts()
        return self.get_settings()

    @staticmethod
    def _accounts() -> dict:
        """The person's own calendars and mailboxes, and how each is doing."""

        def row(one: dict, kind: str) -> dict:
            said = [one["detail"].replace("in Settings > Tools", "here"), one.get("note") or ""]
            if one.get("direction") == "both" and not one["last_error"]:
                said.insert(1, "What you add here goes there too.")
            return {
                "kind": kind,
                "id": one["id"],
                "name": one["name"],
                "said": " ".join(part.rstrip(".") + "." for part in said if part).rstrip("."),
                "failed": one["status"] == "error",
                "refused": one["refused"],
            }

        return {
            "all": [
                *(row(one, "calendar") for one in integrations.list_connections()),
                *(row(one, "mailbox") for one in inbox.list_email_connections()),
            ]
        }

    def change_account(self, data: dict) -> dict:
        """Connect, read or disconnect one of the person's own calendars or mailboxes.

        Here, a password is read by the service it is for and by nobody else. Typed into a chat it
        stays in that chat, and a model in the cloud reads it."""
        what, one = data.get("do"), str(data.get("id") or "")
        mail = data.get("kind") == "mailbox"
        insecure = bool(self.agent.state.insecure_ssl)
        typed = {key: str(data.get(key) or "") for key in ("address", "username", "password")}
        if what == "stop":
            for call in list(self._connecting):
                call.hang_up()
            return self.get_settings()
        call = hang_up.Call()
        self._connecting.append(call)
        try:
            with hang_up.on(call):
                if what == "add" and mail:
                    inbox.connect(
                        typed["address"],
                        typed["password"],
                        host=str(data.get("host") or ""),
                        insecure=insecure,
                    )
                elif what == "add":
                    integrations.connect(
                        "",
                        typed["address"],
                        username=typed["username"],
                        password=typed["password"],
                        insecure=insecure,
                    )
                elif what == "password":
                    there = inbox if mail else integrations
                    there.new_password(one, typed["password"], insecure=insecure)
                elif what == "read":  # what goes wrong stands beside it afterwards
                    look = inbox.sync_email_connection if mail else integrations.sync_connection
                    look(one, insecure=insecure)
                elif what == "remove" and mail:
                    inbox.delete_email_connection(one, remove_items=True)
                elif what == "remove":
                    integrations.delete_connection(one, remove_imported_events=True)
                else:
                    return {"error": "That didn't work. Reload the page and try again."}
        except ValueError as exc:
            return {"error": str(exc)}
        finally:
            self._connecting.remove(call)
        return self.get_settings()

    def _mcp(self) -> MCPManager:
        state = self.agent.state
        if state.mcp is None:
            state.update(mcp=MCPManager(self.config))
        return state.mcp

    def change_server(self, data: dict) -> dict:
        """Add MCP servers by the block that a server's own page shows, or check, switch or remove
        one. Only the page on this computer gets here: a server is a program that it starts."""
        what, name, manager = data.get("do"), str(data.get("name") or ""), self._mcp()
        manager.refresh()  # what was written into the file by hand meanwhile stays
        if what in ("connect", "cancel", "disconnect"):
            if service := mcp_catalog.find(str(data.get("service") or "")):
                return self.change_service(what, service)
            return {"error": "That didn't work. Reload the page and try again."}
        if what == "add":
            try:
                found = mcp_config.pasted(str(data.get("text") or ""))
            except mcp_config.Unusable as exc:
                return {"error": str(exc)}
            for added, entry in found.items():
                mcp_config.put(self.config, added, entry)
        elif name not in mcp_config.servers_in(self.config):
            return {"error": "That server isn't in the settings any more."}
        elif what == "switch":
            mcp_config.switch(self.config, name, data.get("on") is True)
        elif what == "remove":
            manager.forget(name)
            mcp_config.remove(self.config, name)
        elif what == "sign-in":
            try:
                manager.sign_in(name)
            except MCPError as exc:
                return {"error": str(exc)}
            return self.get_settings()
        elif what != "check":
            return {"error": "That didn't work. Reload the page and try again."}
        if what == "add":  # whoever adds one wants it used
            self._update_tool_groups({"mcp": True})
        problem = None if what == "check" else self._persist_command_config()
        manager.refresh()
        manager.check(*(found if what == "add" else [name]))
        settings = self.get_settings()
        return {**settings, "error": problem} if problem else settings

    def _use_github_token(self, token: str | None) -> None:
        """Save a GitHub access token, and ask GitHub whose it is: one that was only half copied
        would otherwise fail much later, in the middle of a chat."""
        _config.set_value(self.config, "github.token", token)
        self._apply_shared_runtime_setting("github.token", token)
        self._github_said = whose_token(token, self.agent.state.insecure_ssl) if token else {}

    @staticmethod
    def _key_hint(key: object) -> str:
        """The last four characters, so a saved key can be recognised without being shown."""
        text = key.strip() if isinstance(key, str) else ""
        return text[-4:] if len(text) >= 12 else ""

    def _provider_settings(self, models: dict[str, list[str]]) -> dict:
        """What the settings page needs to know about each provider. Never the key itself."""
        cfg = self.config
        out: dict[str, dict] = {
            "ollama": {
                "host": os.environ.get("OLLAMA_HOST") or str(cfg.get("host") or ""),
                "host_from_env": bool(os.environ.get("OLLAMA_HOST")),
                "elsewhere": not self._ollama_is_here(),
                "models": len(models.get("ollama") or []),
            }
        }
        for provider in CLOUD:
            key, known = cloud_key(cfg, provider), cloud_status(cfg, provider)
            out[provider] = {
                "name": service_name(cfg, provider),
                "configured": connected(cfg, provider),
                "has_key": bool(key),  # a program of one's own is there without one
                "key_hint": self._key_hint(key),
                "from_env": bool(env_key(cfg, provider)),
                "models": len(known.models),
                # Only what is known: see `providers.Cloud`. The page words the good ones itself.
                "status": known.status,
                "problem": known.problem,
                "problem_field": known.field,
            }
        base_url = _config.get_value(cfg, "providers.openai.base_url", "")
        out["openai"]["base_url"] = (
            base_url if isinstance(base_url, str) and base_url.strip() else OPENAI_URL
        )
        # Not a company's: a program on this computer or on another one in the house.
        out["openai"]["at_home"] = not is_public(out["openai"]["base_url"])
        return out

    def check_provider(self, provider: str) -> dict:
        """Ask OpenAI or Anthropic whether the saved key works; the settings then say what came
        of it."""
        if provider not in CLOUD:
            return {"error": "That isn't a cloud provider."}
        if self._check_key(provider):
            self._use_new_key()
            self._persist_command_config()
        return self.get_settings()

    def _check_key(self, provider: str) -> bool:
        """Have a key checked. Returns whether that put its service's address right."""
        place = "providers.openai.base_url"
        asked = _config.get_value(self.config, place)
        try:
            address = check_cloud(self.config, provider).address
        except MissingKeyError:
            return False
        if not address or asked != _config.get_value(self.config, place):
            return False  # or it was corrected meanwhile, and this is about the one before
        _config.set_value(self.config, place, address)
        return True

    # -- model browser --------------------------------------------------------

    def _ensure_ollama_running(self) -> str:
        """Start a local, installed Ollama that isn't answering, and wait for it.

        A download or a load is where nothing answering has an obvious fix: Ollama's tray app
        quits, or restarts to update itself, in the middle of it. Returns "" once it answers, else
        why it doesn't, for the row of the download.
        """
        from . import desktop

        return desktop.wake_ollama(_build_client(self.config, "ollama"))

    def start_ollama(self) -> str:
        """Start the Ollama this chat uses, for a load, a message or the button on the page.

        Returns "" once it answers, else why it doesn't, as a sentence for a person.
        """
        from . import desktop

        return desktop.wake_ollama(self._ollama_client())

    def _refresh_model_list(self) -> None:
        """Re-ask every provider for its models, so a fresh download shows up."""
        _all_models(self.config, max_age=0)

    # How long the Installed tab waits for Ollama's list before it shows the one it had. It asks
    # again every few seconds while it is open. After a delete it has to be the new one.
    LIST_PATIENCE = 4.0

    def installed_models(self, patience: float | None = None) -> dict:
        """The models on this computer with size and quantization, for the browser.

        `available` and `reason` are about Ollama; Magnitude's models are listed either way. An
        Ollama that is only slow is available, with the models it had and `reason` to say so.
        """
        found = _on_this_computer(self.config, patience=patience or self.LIST_PATIENCE)
        if not found.running:
            found = found._replace(ollama=[])
        elif not found.problem:
            self._what_runs.look(self.ASK_WHAT_RUNS)
            found = _on_this_computer(self.config, hurry=True)
        # Magnitude keeps no dates, and what somebody fetched for it they fetched on purpose.
        models = self._listed_models(found)
        models.sort(
            key=lambda m: (local_models.is_big(m["name"]) and not m["shared"], m["modified"]),
            reverse=True,
        )
        return {
            "available": found.running,
            "reason": found.problem,
            "models": models,
            "where": self._where(m["name"] for m in models if not m["remote"]),
            "active": self._as_listed(self._model_spec),
            # What answers next once the active one is deleted, for the question before that.
            "after_delete": self._model_after(self._model_spec, models),
        }

    # How long the Installed tab waits for `_ask_what_runs`. Ollama answers that after whatever it
    # is loading, so minutes later for a big model; the next look at the tab has it then.
    ASK_WHAT_RUNS = 2.0

    def _ask_what_runs(self) -> None:
        """Ask Ollama whether it can run what is here, as far as nobody has asked it before. From
        then on `on_this_computer` knows, and with it every list."""
        here = _on_this_computer(self.config, hurry=True).ollama
        ollama_support.known_problems(_build_client(self.config, "ollama"), here, ask=True)

    def _listed_models(self, found: OnThisComputer) -> list[dict]:
        """The models of both engines, each with what any list says about it."""
        hw, context = self._computer()
        if not found.problem:
            self.model_memory.are_here((str(m["name"]) for m in found.ollama), found.asked)

        def fits(size: int, name: str, architecture: str = "", longest: int = 0) -> dict[str, str]:
            return hardware.verdict(
                hw, size, name=name, architecture=architecture, context=context, longest=longest
            )

        models = [
            {
                **m,
                "also": [],
                "can_chat": can_chat(m),
                **local_models.fit_installed(m, hw, context),
            }
            for m in found.magnitude
        ]
        for m in models:
            m["identity"] = model_hub.which_model(m["name"], m["size"])
        host = self._ollama_client().host
        moved = {}  # files of Ollama's that Magnitude runs: one row each, and that is its
        for m in models:
            m.setdefault("shared", [])
            m["takes"] = "yes" if m["shared"] else ""
            if m["shared"]:
                m["also"] = names_of(host, m["shared"][0])
                moved.update(dict.fromkeys((*m["also"], *m["shared"]), m))
        for m in found.ollama:
            if str(m["name"]) in moved:
                moved[str(m["name"])]["modified"] = m.get("modified_at") or ""
                continue
            raw_details = m.get("details")
            details: dict = raw_details if isinstance(raw_details, dict) else {}
            name, size = str(m["name"]), int(m.get("size") or 0)
            family = str(details.get("family") or "")
            # Listed by Ollama but run on its servers, so never in this PC's memory.
            remote = bool(m.get("remote_host"))
            longest = int(details.get("context_length") or 0)
            models.append(
                {
                    "name": name,
                    # Its file's other names here: it takes up its room once, for all of them.
                    "also": [other for other in names_of(host, name) if other != name],
                    "size": size,
                    "modified": m.get("modified_at") or "",
                    "family": family,
                    "params": details.get("parameter_size") or "",
                    "quant": model_hub.exact_quant(
                        name, str(details.get("quantization_level") or "")
                    ),
                    # What tells this file from another one, for who opens its row.
                    "digest": str(m.get("digest") or "").removeprefix("sha256:")[:12],
                    "longest": longest,
                    "context": min(context, longest or context),  # what it is loaded with
                    "pictures": max(0, size - loads_size(m)),  # of its size, the part that sees
                    "format": details.get("format") or "",
                    "remote": remote,
                    # An embedding model takes up room like any other, but is no use in a chat.
                    "can_chat": can_chat(m),
                    "sees": sees_pictures(m),
                    "source": "huggingface" if name.startswith(_HF_PREFIXES) else "ollama",
                    # Nobody else has a model that was made here, from another one or from a file.
                    "again": not details.get("parent_model") and model_hub.is_published(name),
                    # The search results say the same word of the same model from anybody else.
                    "identity": model_hub.which_model(name, size),
                    "unsupported": m.get("unsupported") or "",
                    "shared": [],
                    # Whether the other engine could run it, from the file that is here.
                    "takes": local_models.can_take(
                        {**m, "remote": remote, "family": family}, names_of(host, name), hw, context
                    )
                    if can_chat(m)
                    else "",
                    **(
                        {"fit": "", "fit_note": ""}
                        if remote
                        else fits(loads_size(m), name, family, longest)
                    ),
                }
            )
        return models

    def model_catalog(self) -> dict:
        """Every model that can be chatted with, grouped by where it runs, for the picker.

        Unlike `installed_models` this never fails as a whole and never waits long: without an
        answer from Ollama its models are the ones it had earlier (`local_problem` says why, and
        `local_available` is False while it isn't running), because the cloud models and the one
        in use still have to be choosable.
        """
        listed = _all_models(self.config, cached_only=True)
        look_again(self.config)
        found = _on_this_computer(self.config, hurry=True)
        facts = {m["name"]: m for m in self._listed_models(found)}
        specs: dict[str, list[str]] = {
            "local": [name for name, m in facts.items() if m["can_chat"]],
            "openai": sorted(listed.get("openai") or [], key=_newest_first),
            "anthropic": list(listed.get("anthropic") or []),
        }
        chat = self._open
        current = self._as_listed(chat.spec)
        if current and not any(current in group for group in specs.values()):
            # The model in use always has a row, or the menu would show nothing ticked.
            prefix = current.split(":", 1)[0]
            specs[prefix if prefix in specs else "local"].insert(0, current)

        groups = []
        everything = [spec for group in specs.values() for spec in group]
        for group_id in _MODEL_GROUPS:
            rows = []
            for spec in specs[group_id]:
                bare = re.sub(r"^ollama:", "", spec)
                known = facts.get(bare) or {}
                rows.append(
                    {
                        "spec": spec,
                        "name": model_names.title(spec, everything),
                        "owner": model_names.parts(spec).owner,
                        "source": "huggingface"
                        if bare.startswith((*_HF_PREFIXES, "magnitude:hf:"))
                        else group_id
                        if group_id != "local"
                        else "found"
                        if local_models.is_big(bare)
                        else "ollama",
                        "size": known.get("size", 0),
                        "params": known.get("params", ""),
                        "quant": known.get("quant", ""),
                        "remote": known.get("remote", group_id in ("openai", "anthropic")),
                        "fit": known.get("fit", ""),
                        "fit_note": known.get("fit_note", ""),
                        "unsupported": known.get("unsupported", ""),
                        # Whether it can look at a picture; None while nobody says. Every Claude can.
                        "sees": known.get("sees", True if group_id == "anthropic" else None),
                        "missing": spec == current
                        and self._is_gone(spec, set(facts), ollama_answered=not found.problem),
                    }
                )
            if rows:
                if group_id in CLOUD:
                    label = service_name(self.config, group_id)
                else:
                    label = self._where(row["spec"] for row in rows if not row["remote"])
                groups.append({"id": group_id, "label": label, "models": rows})
        return {
            "active": current,
            "chat": chat.id,  # whose that is
            "effort": self.agent.state.effort or "",
            "local_available": found.running,
            "local_problem": found.problem,
            # How many are on this computer, those that can't chat included. Without an answer from
            # Ollama this list holds what it had earlier, so nobody knows.
            "installed": None if found.problem or not found.running else len(facts),
            "groups": groups,
        }

    def _is_gone(self, spec: str, installed: set[str], *, ollama_answered: bool) -> bool:
        """Whether the engine that would run *spec* says that it doesn't have it.

        Only an answer counts: while an engine is off its models are still on the disk. A cloud
        provider's list isn't complete, so it never proves anything.
        """
        provider, name = _parse_model(spec)
        if self._model_id(spec) in map(self._model_id, installed):
            return False
        if provider == "magnitude":
            # It lists only part of its models in the first seconds; what it had stands in.
            if name in [m["id"] for m in magnitude.engine.known_models()]:
                return False
            return magnitude.executable() is None or magnitude.alive(magnitude.base_url())
        return provider == "ollama" and ollama_answered

    def _computer(self) -> tuple[hardware.Hardware, int]:
        """What `hardware.verdict` needs to know: the computer that runs the models, and how many
        tokens of context they are loaded with."""
        context = tuning.context_length(self.config)
        # With Ollama on another computer, this one's memory says nothing about what fits.
        if not self._ollama_is_here():
            return hardware.Hardware(elsewhere=True), context
        return hardware.detect(), context

    def _ollama_is_here(self) -> bool:
        from .desktop import _is_local_host

        return _is_local_host(ollama_host(self.config))

    def _where(self, models: Iterable[str]) -> str:
        return local_models.whereabouts(models, ollama_host(self.config))

    def model_recommendations(self) -> dict:
        """This machine and the library models picked for it, for the browser's first tab."""
        hw, context = self._computer()
        here = self._models_here()
        found = model_hub.recommend(hw, context, here)
        picks = [p for p in found if not p["have"]]
        # The bigger ones of both engines are two at most, and none that is on the page already.
        limit = 2 - sum(p["role"] == "big" for p in picks)
        known = [str(m["name"]) for m in (*here, *({"name": p["model"]} for p in found))]
        picks += local_models.big_picks(hw, limit, context, known)
        return {
            "hardware": hardware.describe(hw, context),
            "picks": picks,
            # The best one for this computer, when it needs no suggesting any more.
            "best_installed": next((p["have"] for p in found if p["role"] == "best"), ""),
        }

    def _models_here(self, after: int | None = None) -> list[dict]:
        """The installed models of both engines, as far as they say so at once, or said last.

        For a page that only marks what is here: it isn't worth waiting for an engine that is slow.
        *after* is a mark of `self._here` from when the question was asked, if it was already.
        """
        answer = self._here.look(1.5, after=self._here.mark() if after is None else after)
        found = answer.value
        return [*found.ollama, *found.magnitude] if found else []

    def _ollama_rests(self) -> bool:
        """Whether nobody waits for something from Ollama right now: a reply, or a load."""
        rows = self.model_memory.status(wait=False)["models"]
        return not self._answering() and all(row["state"] == "loaded" for row in rows)

    def hub_search(self, query: str, sort: str) -> dict:
        """What Hugging Face has for *query*. With `asking`, the same question has more to say in a
        moment: Ollama is being asked whether it runs the kinds of model that were found, and
        Hugging Face how big the files are where nothing said so."""
        # Ollama is asked for its version while Hugging Face searches, so that a slow one keeps
        # nobody waiting. Without an answer in time nothing is said against a model.
        before = self._kinds.mark()
        self._kinds.look(0)

        @functools.cache
        def known() -> model_memory.Answer:
            return self._kinds.look(0.5, after=before)

        def for_ollama(architecture: str, repo: str) -> bool:
            # What Ollama can't run says nothing about the files Magnitude would.
            return not (magnitude.suits(architecture, repo) or magnitude_builds.is_ours(repo))

        @functools.cache
        def here() -> model_hub.Here:
            told = {} if known().late or known().error else known().value

            def cannot_run(architecture: str, repo: str) -> str:
                return told.get(architecture, "") if for_ollama(architecture, repo) else ""

            return model_hub.Here(*self._computer(), cannot_run)

        try:
            listed = self._listings.known()
            found = model_hub.find(query, sort, here)
        except model_hub.HubError as exc:
            return {"error": str(exc), "results": []}
        rows = [row for shown in found["results"] for row in (shown, *shown["variants"])]
        local_models.name_engine(rows, *self._computer())
        sizes = self._listings.about(found["results"], self._computer()[0], listed)
        if known().late or known().error:
            return {**found, "asking": known().late or sizes}
        kinds = [
            row["architecture"]
            for shown in found["results"]
            for row in (shown, *shown["variants"])
            if for_ollama(row["architecture"], row["id"])
        ]
        new = [kind for kind in kinds if model_hub.is_kind(kind) and kind not in known().value]
        return {**found, "asking": self._asking.about(new) or sizes}

    def hub_files(self, repo: str) -> dict:
        """What can be downloaded of one repository. With `asking`, Ollama hasn't said yet whether
        it runs this kind of model, and the same question has more to say in a moment."""
        # Both engines are asked while Hugging Face answers. What they say only marks the files,
        # so a slow or frozen one keeps nobody from seeing them: that took half a minute.
        before, installed = self._kinds.mark(), self._here.mark()
        self._kinds.look(0)
        self._here.look(0)
        try:
            info = model_hub.repository(repo)
        except model_hub.HubError as exc:
            return {"error": str(exc), "quants": []}
        hw, context = self._computer()
        architecture = info["architecture"]
        about = {"context": context, "longest": info["context_length"]}
        info = local_models.route_quants(
            model_hub.fit_quants(
                info,
                hw,
                bool(tuning.read(self.config, "pictures_on_demand")),
                architecture=architecture,
                **about,
            ),
            architecture,
            hw,
            {str(m["name"]) for m in self._models_here(installed)},
            self.big_pulls.refused,
            magnitude_verdicts.known(info["repo"], hw),
            **about,
        )
        # Its own word on what fits. Until that is there, ours stands.
        weighing = any(local_models.is_big(q["model"]) for q in info["quants"]) and (
            magnitude_verdicts.asking.about(info["repo"], hw, self._memory_unused)
        )
        info["why"] = local_models.why_magnitude(info, architecture, hw, **about)
        if info["cannot_chat"]:
            return {**info, "unsupported": info["cannot_chat"], "recommended": "", "asking": False}
        # What Ollama can't run says nothing about the files Magnitude would.
        ours = {q["model"] for q in info["quants"] if not local_models.is_big(q["model"])}
        known = self._kinds.look(1.0, after=before)
        if not ours or known.late or known.error:
            return {**info, "unsupported": "", "asking": weighing or bool(ours) and known.late}
        client = _build_client(self.config, "ollama")
        info = model_hub.mark_unreadable(
            info,
            lambda model: ollama_support.unreadable(client, model) if model in ours else "",
        )
        asking = False
        if model_hub.is_kind(architecture) and architecture not in known.value:
            before = self._kinds.mark()
            asking = self._asking.about([architecture], patience=1.0)
            known = self._kinds.look(0.5, after=before)
        problems = [q.get("unsupported") or "" for q in info["quants"]]
        return {
            **info,
            "unsupported": known.value.get(architecture, "")
            # Every file has a problem of its own: then it is the whole model's.
            or (problems[0] if problems and all(problems) else ""),
            "asking": asking or weighing,
        }

    def library_search(self, query: str) -> dict:
        """The library families for *query*. `better` has, by size, another file of the model that
        runs well here where the library's own doesn't, or runs at all where that is too big."""
        hw, context = self._computer()
        rows = model_hub.search_library(query, hw, context)
        for row in rows:
            slow = [size for size, fit in row["fits"].items() if fit in ("slow", "no")]
            found = {
                s: local_models.runs_better(row["identities"][s], hw, context, row["fits"][s])
                for s in slow
            }
            row["better"] = {size: better for size, better in found.items() if better}
        return {"results": rows}

    def _memory_unused(self, besides: str = "") -> bool:
        """Whether nothing but *besides* is in memory or on its way there, in either engine, and
        nobody waits for a reply."""
        key = model_hub.pull_key(besides)
        return not self._answering() and all(
            m["state"] == "error"
            or (m["state"] == "loaded" and model_hub.pull_key(m["name"]) == key)
            for m in self.memory_status()["models"]
        )

    def start_pull(
        self, model: str, label: str = "", anyway: bool = False, setup: bool = False
    ) -> tuple[dict, int]:
        """Download a model with the engine its name belongs to.

        `needs_setup` in the answer means nothing was started: this model needs Magnitude, which
        isn't here yet or can't start as it is, and a second program is only installed after
        somebody said yes (`setup`). With `update` it is here, but too old for this file.
        """
        try:
            if not local_models.is_big(model):
                entry = self.pulls.start(model, label, anyway)
            elif not setup and (needs := magnitude.needs(local_models.bare(model))):
                asks = {"needs_setup": True, "update": needs == "update"}
                return {**asks, "pulls": self.list_pulls()}, 200
            else:
                entry = self.big_pulls.start(model, label)
        except ValueError as exc:
            return {"error": str(exc)}, 400
        return {"pull": entry, "pulls": self.list_pulls()}, 200

    def list_pulls(self) -> list[dict]:
        return model_hub.in_order([*self.pulls.list(), *self.big_pulls.list()])

    def quit_warning(self) -> str:
        """What quitting now would throw away, for the question before it; "" when nothing.

        A download that ends with the app is a stopped one, and leaves nothing on the disk. A
        night's work used to go that way without a word.
        """
        rows = [*self.pulls.unfinished(), *self.big_pulls.unfinished()]
        if not rows and self.images.download.running():
            going = image_files.by_id(self.images.download.what)
            name = going.name if going else "A model for pictures"
            return f"{name} is still downloading. If you quit now, what has arrived is deleted."
        if not rows and self.voice.files.running():
            lost = "If you quit now, what has arrived is deleted."
            return f"Voice chat is still downloading. {lost}"
        if not rows:
            return ""
        if not any(p["completed"] for p in rows):
            lost = "If you quit now, it has to be started again."
        else:
            lost = "If you quit now, what has arrived is deleted."
        if len(rows) > 1:
            names = [f"{self._called(p['model'])} ({_percent(p)}%)" for p in rows[:3]]
            if len(rows) > 3:
                names.append(f"{len(rows) - 3} more")
            listed = f"{', '.join(names[:-1])} and {names[-1]}"
            return f"{len(rows)} models are still downloading: {listed}. {lost}"
        row, name = rows[0], self._called(rows[0]["model"])
        if not row["completed"]:
            return f"{name} is still downloading. {lost}"
        so_far = f"{fmt_bytes(row['completed'])} of {fmt_bytes(row['total'])}"
        return f"{name} is still downloading: {_percent(row)}%, {so_far}. {lost}"

    def replies_warning(self) -> str:
        """The same about the replies that are being written, in whichever chat."""
        titles = [c.session.get("title") for c in self._all_chats() if c.emit is not None]
        named = [f'"{title}"' for title in titles if title not in (None, "", "untitled")]
        if not titles:
            return ""
        if len(titles) == 1:
            where = f" in {named[0]}" if named else ""
            return f"The reply{where} isn't finished. If you quit now, it ends there."
        where = f": in {', '.join(named[:-1])} and {named[-1]}" if len(named) in (2, 3) else ""
        return f"{len(titles)} replies aren't finished{where}. If you quit now, they end there."

    def background_warning(self) -> str:
        """The same about what works on in the background, in whichever chat."""
        return background.ends_with_us()

    def cancel_pull(self, model: str) -> dict:
        (self.big_pulls if local_models.is_big(model) else self.pulls).cancel(model)
        return {"pulls": self.list_pulls()}

    def dismiss_pull(self, model: str) -> dict:
        (self.big_pulls if local_models.is_big(model) else self.pulls).dismiss(model)
        return {"pulls": self.list_pulls()}

    def _pull_with_ollama(self, spec: str, label: str) -> bool:
        """Magnitude won't take this model. Let Ollama have it, if it could run it at all."""
        repo, path = local_models.hub_parts(spec)
        if not repo or magnitude_builds.elastic_bits(path):
            return False  # nobody else opens that format
        hw, context = self._computer()
        # What Magnitude is asked for is a mixture of experts, though not every name says so.
        about = {"architecture": "moe", "context": context}
        info = model_hub.fit_quants(model_hub.hf_files(repo), hw, **about)
        for q in info["quants"]:
            if path in q["files"] and q["downloadable"] and q["fit"] != "no":
                self.pulls.start(q["model"], label)
                return True
        return False

    def _choose_if_first(self, model: str) -> None:
        """A model has been downloaded and runs. With none chosen at all, it is what the app was
        waiting for, unless it can't chat, or chats somewhere else than on this computer.

        Chosen, not loaded: the download may have ended while the person was playing a game.
        """
        if self._model_spec:
            return
        if local_models.is_big(model):
            self.choose_first_model(model)
            return
        key = model_hub.pull_key(model)
        for m in _build_client(self.config, "ollama").list_models_detailed():
            if model_hub.pull_key(m["name"]) == key and can_chat(m) and not m.get("remote_host"):
                self.choose_first_model(m["name"])

    def _ollama_client(self) -> Any:
        """The chat's own client when it is on Ollama, so a load uses the exact options the next
        message will (a context length given on the command line isn't in the config)."""
        from .ollama_client import OllamaClient

        client = self._open.client
        return client if isinstance(client, OllamaClient) else _build_client(self.config, "ollama")

    def load_model(self, model: str) -> tuple[dict, int]:
        """Start putting a local model in memory; the page follows it in `model_memory.status`."""
        provider, name = _parse_model((model or "").strip())
        big = provider == "magnitude"
        if not (big or provider == "ollama") or re.search(r"[:-]cloud$", name):
            return {"error": "That model runs in the cloud, so there is nothing to load."}, 400
        if not (magnitude.valid_model(name) if big else model_hub.valid_model_name(name)):
            return {"error": "That isn't a valid model name."}, 400
        self._end_errands("Another model was loaded meanwhile.", but=model)
        (self.big_memory if big else self.model_memory).load(name)
        return self.memory_status(wait=False), 200

    def memory_status(self, wait: bool = True) -> dict:
        """What is in memory, whichever engine put it there. `available` is about Ollama. The
        answer to a click doesn't *wait* for it: see `ModelMemory.status`."""
        status = self.model_memory.status(wait)
        if self._late_dials:
            # Set during a reply, and used from its end on. The page puts how a model runs down to
            # the settings, unless they aren't the ones it was loaded with.
            later = _build_client(self.config, "ollama")
            for row in status["models"]:
                about = {"name": row["name"], "context_length": row["context"]}
                row["reload"] |= row["state"] == "loaded" and later.loads_again(about)
        # How far a model has read what it was sent, for the page that waits for its first word.
        host = str(getattr(self.model_memory._client(), "host", ""))
        answering = any(c.emit is not None for c in self._all_chats())
        at = ollama_log.reading(host) if answering and host else None
        status["reading"] = at._asdict() if at else None
        status["version"] = __import__("cagentic").__version__  # so an old page notices
        if magnitude.executable() is None:
            return {**status, "big": False}
        rows = [
            *status["models"],
            *self.big_memory.rows(model_memory.PATIENCE if wait else 0),
        ]
        return {**status, "big": True, "models": rows, "total": sum(r["size"] for r in rows)}

    def unload_model(
        self, model: str, everything: bool = False, unless_needed: bool = False
    ) -> tuple[dict, int]:
        """*unless_needed*: for a chat that has turned to another model. What a message in another
        chat waits for, or is being answered by, stays."""
        provider, name = _parse_model((model or "").strip())
        big = provider == "magnitude" and magnitude.valid_model(name)
        if not (everything or big) and (
            provider != "ollama" or not model_hub.valid_model_name(name)
        ):
            return {"error": "That isn't a model on this computer."}, 400
        if unless_needed and self._at_work(model):
            return self.memory_status(wait=False), 200
        self._end_errands("Its model was unloaded meanwhile.", only="" if everything else model)
        if everything or not big:
            self.model_memory.unload_all() if everything else self.model_memory.unload(name)
        try:
            if everything or big:
                self.big_memory.unload_all() if everything else self.big_memory.unload(name)
        except (OllamaError, RuntimeError) as exc:
            return {"error": str(exc)}, 502
        return self.memory_status(wait=False), 200

    def set_model_context(self, model: str, tokens: Any) -> tuple[dict, int]:
        """How long a chat one of Magnitude's models takes. It keeps that itself, for each model."""
        provider, name = _parse_model((model or "").strip())
        if provider != "magnitude" or not magnitude.valid_model(name):
            return {"error": "That isn't a model that runs with Magnitude."}, 400
        if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens <= 0:
            return {"error": "The context length must be a whole number of tokens."}, 400
        # The model is loaded again for it: between two steps of a reply that is a wait of minutes.
        if self._at_work(model):
            busy = "This model is writing a reply. Change its context length when that is done."
            return {"error": busy}, 409
        if self.big_memory.turn_of(name) is not None:
            busy = "This model is still loading. Change its context length when that is done."
            return {"error": busy}, 409
        try:
            magnitude.engine.set_context(name, tokens)
        except (OllamaError, RuntimeError) as exc:
            return {"error": str(exc)}, 502
        return self.tuning_status(), 200

    def run_with(self, model: str, engine: str) -> tuple[dict, int]:
        """Have the other engine run a model that is here, from the same file. What was chosen by its
        old name goes on with the new one: the open chat and new chats now, others when opened."""
        model = (model or "").strip()
        provider, name = _parse_model(model)
        if (provider, engine) not in (("ollama", "magnitude"), ("magnitude", "ollama")):
            return {"error": "That isn't a model that can be run another way."}, 400
        if not self._ollama_is_here():
            return {"error": "Ollama runs on another computer, so its files aren't here."}, 400
        if self._at_work(model):
            busy = "This model is writing a reply. Change what runs it when that is done."
            return {"error": busy}, 409
        ours = {self._model_id(model)}
        try:
            if engine == "magnitude":
                client = self._ollama_client()
                names = names_of(client.host, name)

                def clear() -> None:
                    if picture_part.name_in_memory(client, name):
                        self.model_memory.free(name)  # Ollama frees it by a name it still has
                        picture_part.drop(client, name)

                now = local_models.take_over(names, clear)
                ours |= {self._model_id(n) for n in names}
            else:
                now = local_models.give_back(model)
        except (OllamaError, RuntimeError) as exc:
            return {"error": str(exc)}, 502
        if not now:
            return {"error": "Ollama doesn't have this model."}, 400
        self._refresh_model_list()
        default, selected = self._model_id(self.default_model), self._model_id(self._model_spec)
        failed = ""
        if selected in ours:
            kept = self.default_model
            failed = str(self.set_model(now).get("error") or "")
            if default not in ours and not failed:
                self._set_default(kept)  # choosing for the open chat chose for new ones, too
        if default in ours and not failed:
            self._set_default(now)
        # In the memory of the old one it is no use any more.
        if not self._at_work(model):
            self.unload_model(model)
        if failed:
            return {"error": failed}, 502
        return {**self.installed_models(), "settings": self.get_settings(), "model": now}, 200

    def _make_room(self, engine: str, hold: Callable[[str], bool], turn: int) -> None:
        """Before a load by *engine*: have the other one free what it holds, as Ollama does among
        its own models, and wait until it has.

        Each engine sizes a model against the memory that is free, and neither can ask the other
        to move over: 12 GB still in Ollama would push most of a big model to the SSD for as long
        as it stays loaded. A model that is answering somebody finishes first, as in Ollama. Of two
        loads that are both waited for, the one asked for first (the lower *turn*) goes first and
        gives its answer; until Dec 2026 both went ahead, 36 and 35 GB on a computer of 63. *hold*
        is told what the load waits for, and says whether it is still wanted.
        """
        other: Any = self.model_memory if engine == "magnitude" else self.big_memory
        asked: set[str] = set()
        why = ""  # nothing yet: only looking whether there is anything to free
        patience = time.monotonic() + model_memory.UNLOAD_GRACE
        while hold(why):
            answering = coming = False
            inside = engine != "magnitude" and self.big_memory.leaving()
            for row in other.rows():
                needed = self._at_work(row["name"])
                if row["state"] not in ("loaded", "loading", "unloading"):
                    continue
                if needed and row["state"] == "loading":
                    if (other.turn_of(_parse_model(row["name"])[1]) or 0) > turn:
                        continue  # that one waits for us
                    coming = True
                inside, answering = True, answering or needed
                if needed or row["name"] in asked:
                    continue
                asked.add(row["name"])
                try:
                    other.unload(row["name"])
                except Exception:
                    _log.debug("could not free %s", row["name"], exc_info=True)
            if answering:
                patience = time.monotonic() + model_memory.UNLOAD_GRACE
            if not inside or time.monotonic() > patience:
                return
            why = "load" if coming else "reply" if answering else "room"
            time.sleep(0.1)

    @contextlib.contextmanager
    def _picture_room(
        self, chat: _Chat, say: Callable[[str], None], stopping: Callable[[], bool]
    ) -> Iterator[None]:
        """The graphics card, for as long as *chat* has a picture made.

        A chat model and one for pictures don't fit on most cards together, and the second then runs
        from ordinary memory, for minutes instead of seconds. So every model in memory leaves. One
        that is answering in another chat goes on until that reply needs the next step; from then
        on it waits here (see `_ahead_of`), and its model comes back after the picture.
        """
        chat.drawing = True
        try:
            self._end_errands("A picture was being made, which needs the graphics card.")
            self._empty_the_card(chat, say, stopping)
            yield
        finally:
            chat.drawing, chat.drew = False, True

    def _empty_the_card(
        self, chat: _Chat, say: Callable[[str], None], stopping: Callable[[], bool]
    ) -> None:
        memories: list[Any] = [self.big_memory]
        if self._ollama_is_here():
            memories.append(self.model_memory)
        asked: set[str] = set()
        patience = time.monotonic() + model_memory.UNLOAD_GRACE
        while not stopping():
            answering, inside = False, self.big_memory.leaving()
            for memory in memories:
                for row in memory.rows():
                    if row["state"] not in ("loaded", "loading", "unloading"):
                        continue
                    inside = True
                    if self._at_work(row["name"], but=chat):
                        answering = True
                    elif row["name"] not in asked:
                        asked.add(row["name"])
                        try:
                            memory.unload(row["name"])
                        except Exception:
                            _log.debug("could not free %s", row["name"], exc_info=True)
            if answering:
                patience = time.monotonic() + model_memory.UNLOAD_GRACE
            if not inside or time.monotonic() > patience:
                return
            say("waiting for the reply in another chat" if answering else "making room for it")
            time.sleep(0.1)

    def image_models(self) -> dict:
        return self.images.status(str(_config.get_value(self.config, "images.model") or ""))

    def change_image_models(self, what: str, name: str) -> tuple[dict, int]:
        """Download, cancel, remove or choose a model for pictures."""
        if what == "cancel":
            self.images.download.cancel()
        elif image_files.by_id(name) is None:
            return {"error": "There is no such model."}, 400
        elif what == "download":
            self.images.start(name)
        elif what == "choose":
            _config.set_value(self.config, "images.model", name)
            _config.save(self.config)
        elif what == "remove":
            if image_engine.busy():
                return {"error": "A picture is being made. Delete it when that is done."}, 409
            try:
                self.images.remove(name)
            except OSError as exc:
                _log.warning("could not delete a picture model", exc_info=True)
                why = exc.strerror or str(exc)
                return {"error": f"It couldn\u2019t be deleted completely: {why}."}, 500
        else:
            raise _Refused(404, NO_SUCH_ROUTE)
        return self.image_models(), 200

    def delete_local_model(self, model: str, then: str = "") -> tuple[dict, int]:
        """Delete a model from this computer. *then* is the one the question before it named as
        the next to answer."""
        model = (model or "").strip()
        big = local_models.is_big(model)
        host = self._ollama_client().host
        # A file of Ollama's that Magnitude runs is Ollama's to delete, under all of its names:
        # Magnitude only hides it.
        shared = local_models.names_in_ollama(model)
        names = sorted({n for s in shared for n in names_of(host, s)} | {*shared}) or [model]
        if not (
            magnitude.valid_model(local_models.bare(model))
            if big
            else model_hub.valid_model_name(model)
        ):
            return {"error": "That isn't a valid model name."}, 400

        def remove() -> None:
            if shared:
                magnitude.engine.let_go(local_models.bare(model))
            elif big:
                # Only it knows which files are the model's, so it has to be running.
                if not magnitude.engine.ensure():
                    raise OllamaError(f"Nothing was deleted. {magnitude.engine.trouble}")
                name = local_models.bare(model)
                if self.big_memory.turn_of(name) is not None:
                    self.big_memory.unload(name)  # or it ends as a load that failed
                magnitude.engine.delete(name)
                return
            client = _build_client(self.config, "ollama")
            if client.is_frozen():
                # It keeps the request and carries it out when it comes to. The page was told that
                # it had failed, after 40 seconds, and later the model was gone (Dec 2026).
                raise OllamaError(
                    "Ollama isn't answering, so nothing was deleted. Try again in a moment."
                )
            # Ollama deletes the files without freeing the model first, and Windows won't
            # remove a file a running model still has open.
            self.model_memory.free(names[0])
            for name in names:
                try:
                    client.delete_model(name)
                except OllamaUnreachableError:
                    # Off, and started for this as a load or a message starts it. It was the only click
                    # on a model that answered "nothing is listening at http://localhost:11434".
                    if problem := self._ensure_ollama_running():
                        raise OllamaError(f"Nothing was deleted. {problem}") from None
                    try:
                        client.delete_model(name)
                    except OllamaUnreachableError:
                        raise OllamaError(
                            "Ollama stopped again before it had deleted the model. Try again in a moment."
                        ) from None
            local_models.deleted_in_ollama(names)

        try:
            changed, status = self._delete_model(model, remove, then)
        except (OllamaError, RuntimeError) as exc:
            return {"error": str(exc)}, 502
        if status != 200:
            return changed, status
        listed = self.installed_models(patience=12.0)
        return {**listed, "settings": self.get_settings(), **changed}, 200

    def _as_listed(self, spec: str) -> str:
        """*spec* as the lists have that model: "qwen3", from a settings file written by hand or an
        old chat, is "qwen3:latest" there. The page compares the names letter by letter."""
        names = _all_models(self.config, cached_only=True).get("ollama") or []
        if spec in names or _parse_model(spec)[0] != "ollama":
            return spec
        key = self._model_id(spec)
        return next((name for name in names if self._model_id(name) == key), spec)

    def _called(self, spec: str) -> str:
        """*spec* as the page names it: with its build while another build of it is here too."""
        here = [m for group in _all_models(self.config, cached_only=True).values() for m in group]
        return model_names.title(spec, [*here, *(row["model"] for row in self.list_pulls())])

    @staticmethod
    def _model_id(spec: str) -> str:
        """One key per model: "qwen3", "ollama:qwen3" and "qwen3:latest" are the same one."""
        provider, name = _parse_model((spec or "").strip())
        return model_memory.model_key(name) if provider == "ollama" else f"{provider}:{name}"

    def _ids(self, spec: str) -> set[str]:
        """The keys of every name of the model *spec*, which Ollama has in memory once for all."""
        provider, name = _parse_model((spec or "").strip())
        if provider != "ollama":
            return {self._model_id(spec)}
        return {*map(self._model_id, names_of(self._ollama_client().host, name))}

    def _delete_model(
        self, spec: str, remove: Callable[[], None], then: str = ""
    ) -> tuple[dict, int]:
        """Delete a local model with *remove*, switching to another if it is the selected one.

        Only a reply being written counts as "in use". Until Dec 2026 being the selected model
        did, and one always is, so somebody with a single model could never delete it. The locks
        of its chats are held throughout, so no message can start on a model that is going away.
        """
        key = self._model_id(spec)
        # True while a model is only being loaded for a message, too, and of the one for the next.
        busy = {
            "error": "A message is being answered. Stop that or let it finish, then delete this model."
        }
        selected = key == self._model_id(self._model_spec)
        held: list[_Chat] = []
        # The one that writes can be another: picking a model during a reply is for the next one.
        try:
            for chat in self._all_chats():
                if key not in (
                    self._model_id(chat.spec),
                    self._model_id(self._spec_of(chat.engine)),
                ):
                    continue
                if not chat.lock.acquire(blocking=False):
                    return busy, 409
                held.append(chat)
            self._end_errands("Its model was deleted meanwhile.", only=spec)
            remove()
            default = key == self._model_id(self.default_model)
            if not (selected or default):
                return {}, 200
            following = self._model_after(spec, self.installed_models()["models"], then)
            if not selected:
                # Another chat's model, but what new chats begin with. They would have begun with
                # the open chat's instead, which can be one of a cloud provider.
                self._set_default(following)
                return {}, 200
            self._go_on_with(following)
            return {"switched": True, "model": self._model_spec}, 200
        finally:
            for chat in held:
                chat.lock.release()

    def _model_after(self, deleted: str, models: list[dict], named: str = "") -> str:
        """The one of *models* that answers once *deleted* is gone, "" when no other can.

        One that is in memory now; else the one last used; else the best that runs well here; and
        only then the rest, the lightest first. It was the newest one, which left somebody who
        deleted a small model with a 70B one, at a word per second (Dec 2026). The one *named* in
        the question before the delete stands, whatever has changed since.

        Never a cloud one: that would send the next message off this computer, and maybe bill
        for it, because of a delete.
        """
        # From the list people see: Magnitude also knows the files in Ollama's folder, and
        # picking its copy would select a model that no list shows.
        able = {
            self._model_id(m["name"]): m
            for m in models
            if m["can_chat"] and not (m.get("remote") or m["unsupported"])
        }
        able.pop(self._model_id(deleted), None)
        if self._model_id(named) in able:
            return able[self._model_id(named)]["name"]
        inside = [
            self._model_id(name)
            for row in (self.memory_status()["models"] if len(able) > 1 else [])
            if row["state"] == "loaded"
            for name in (row["name"], *row["also"])
        ]
        able = {key: able[key] for key in inside if key in able} or able
        if len(able) > 1:
            for model in self._models_used():
                if self._model_id(model) in able:
                    return able[self._model_id(model)]["name"]

        def rank(m: dict) -> tuple[int, int]:
            if m["fit"] == "good":
                return 0, -m["size"]
            return {"no": 2}.get(m["fit"], 1), m["size"]

        return min(able.values(), key=rank)["name"] if able else ""

    def _models_used(self) -> Iterator[str]:
        """The models of the saved chats, that of the last one first.

        Each chat is read when it is its turn, and once. All of them, at every look at the list of
        installed models, took a second and a half with fifty long ones.
        """
        for chat_id, date in storage.dates("sessions"):
            when, model = self._answered_by.get(chat_id, (None, ""))
            if when != date:
                chat = storage.get("sessions", chat_id)
                model = str(chat.get("model") or "") if isinstance(chat, dict) else ""
                self._answered_by[chat_id] = date, model
            yield model

    def _select_no_model(self) -> None:
        """The last model is gone. An empty choice is one the app opens with, where the deleted
        one's name would only fail."""
        with self._model_lock:
            self._open.spec = self._open.model = self.agent.model = ""
            if self._open.emit is None:
                self._use_chosen_model(self._open)
            self._set_default("")

    @property
    def model(self) -> str:
        """The model that answers next in the open chat, "" while there is none."""
        return self._model_spec

    @property
    def default_model(self) -> str:
        """The model a new chat begins with: the one the person last chose for themselves.

        An opened chat brings its own model along. Until Dec 2026 that one was then used for
        every new chat as well.
        """
        on_file = _model_on_file()
        if on_file is not None and on_file != self._model_seen_on_file:
            # Chosen in a terminal since. Both share config.json, and the last choice counts.
            self._model_seen_on_file = on_file
            _config.set_for_this_run(self.config, "model", on_file)
        return str(self.config.get("model") or "").strip()

    def _set_default(self, model: str) -> str | None:
        """Keep *model* as the person's own choice. Returns what to tell them if it isn't saved."""
        self.config["model"] = model
        if isinstance(self.config, _config.Config):
            # Written even when this run has had it all along: the file may say another one,
            # chosen in a terminal since or passed over by CAGENTIC_MODEL.
            self.config.base.pop("model", None)
        error = self._persist_command_config()
        if not error:
            self._model_seen_on_file = model
        return error

    def choose_first_model(self, spec: str) -> bool:
        """Choose *spec* if there is no model yet. Whoever asked for one meanwhile was first."""
        with self._model_lock:
            if self._model_spec or not spec:
                return False
            return not self._choose(spec).get("error")

    def _model_for_chat(self, spec: str) -> str:
        """A saved chat's own model, or one to stand in for it when that can't answer: it was
        deleted, or its provider has no key any more. The chat can still be read and go on.

        That is what new chats begin with, else the model used last. Not a cloud model where the
        chat's own ran on this computer, as long as another one here can answer: opening a chat
        is no reason to send it to a company.
        """
        spec, chosen = str(spec or "").strip(), self._model_spec
        if not spec or self._model_id(spec) == self._model_id(chosen):
            return chosen
        if not self._why_not(spec):
            return spec
        able = [m for m in (self.default_model, chosen) if m and not self._why_not(m)]
        for model in able:
            if _sent_to(spec) or not _sent_to(model):
                return model
        here = self._model_after(spec, self.installed_models()["models"])
        return here or next(iter(able), chosen)

    def _stands_in_for(self, chat: _Chat) -> dict | None:
        """The model a chat was with and why another one answers in it now, for the page to say.
        It stays the chat's own until it is written on, for when that model is back."""
        own = str(chat.session.get("model") or "")
        if not own or self._model_id(own) == self._model_id(chat.spec):
            return None
        if not chat.engine.messages or not self._why_not(own):
            return None
        provider = _parse_model(own)[0]
        found = _on_this_computer(self.config, hurry=True)
        gone = self._is_gone(own, set(), ollama_answered=not found.problem) and self._model_id(
            own
        ) not in {self._model_id(m["name"]) for m in (*found.ollama, *found.magnitude)}
        return {"model": own, "why": "no_key" if provider in CLOUD else "gone" if gone else "cant"}

    def _go_on_with(self, spec: str) -> None:
        """Have *spec* take over from the selected model, which can't answer any more; "" for none.
        The open chat keeps the name of the one it was with."""
        own = self.session.get("model")
        if not spec or self.set_model(spec).get("error"):
            self._select_no_model()
        if self._stored_messages(self.engine):
            self.session["model"] = own

    # -- pairing ------------------------------------------------------------

    BACKUP_CHECK_SECONDS = 6 * 3600

    def _start_backups(self) -> None:
        """Daily database copies while the app runs (storage.maybe_backup).

        Its own thread rather than the proactive monitor's, because the monitor
        can be switched off and backups shouldn't go with it. Checks every few
        hours; the copy itself happens at most once a day, and copies older than a week
        go on every check. What model downloads cut off by a quit or a power cut left
        behind is cleared on the same round.
        """
        from . import storage as _storage

        stop = threading.Event()
        self._backup_stop = stop

        def run() -> None:
            while not stop.is_set():
                _storage.maybe_backup()
                for pulls in (self.pulls, self.big_pulls):
                    try:
                        pulls.clear_interrupted()
                    except Exception:
                        _log.warning("clearing unfinished downloads failed", exc_info=True)
                stop.wait(self.BACKUP_CHECK_SECONDS)

        threading.Thread(target=run, name="cagentic-backup", daemon=True).start()

    PAIR_WINDOW_SECONDS = 120
    PAIR_MAX_ATTEMPTS = 5
    PAIR_MAX_TOTAL_ATTEMPTS = 20

    def begin_pairing(self) -> dict:
        """Open a short window in which a device can trade a code for the token.

        Returns everything a person needs to read out loud: the code, how long
        it lasts, and the address the device should end up talking to.
        """
        code = f"{secrets.randbelow(1_000_000):06d}"
        with self._pair_lock:
            self._pair_code = code
            self._pair_expires_at = time.monotonic() + self.PAIR_WINDOW_SECONDS
            self._pair_attempts = 0
            self._pair_attempts_by_client = {}
        return {
            "code": code,
            "expires_in": self.PAIR_WINDOW_SECONDS,
            "name": self.advertised_name(),
            "address": self.tailnet.status(self.port)["url"] or self.lan_url(),
            "lan": self.lan,
            "tailscale": bool(self.tailnet.address),
        }

    def cancel_pairing(self) -> None:
        with self._pair_lock:
            self._pair_code = None
            self._pair_expires_at = 0.0
            self._pair_attempts = 0
            self._pair_attempts_by_client = {}

    def pairing_status(self) -> dict:
        """Whether a window is open, and how much of it is left."""
        with self._pair_lock:
            remaining = self._pair_expires_at - time.monotonic()
            if self._pair_code is None or remaining <= 0:
                return {"open": False, "expires_in": 0}
            return {
                "open": True,
                "code": self._pair_code,
                "expires_in": int(remaining),
                "attempts_left": max(0, self.PAIR_MAX_TOTAL_ATTEMPTS - self._pair_attempts),
            }

    def redeem_pairing_code(
        self, supplied: str, client: str = "", device_name: str = "", ticket: object = ""
    ) -> tuple[dict, int]:
        """Trade a correct code for a token of the device's own.

        The comparison is constant-time and the window is destroyed on the first
        success, so a code is worth exactly one device. Wrong guesses are
        counted, not merely rejected: five from one address cuts that address
        off, and PAIR_MAX_TOTAL_ATTEMPTS from everyone closes the window, so
        nobody gets to walk the six-digit space.

        The token handed over is the device's own (paired_devices), not the
        gateway's, so one device can be removed without touching the others.
        """
        # A phone set to Arabic types digits of its own.
        supplied = "".join(str(int(ch)) for ch in str(supplied) if ch.isdecimal())
        client = str(client or "")
        with self._pair_lock:
            expired = self._pair_code is None or time.monotonic() > self._pair_expires_at
            if expired:
                self._pair_code = None
                return {"error": "That code has expired. Ask for a new one on your computer."}, 409
            if self._pair_attempts_by_client.get(client, 0) >= self.PAIR_MAX_ATTEMPTS:
                return {"error": "Too many wrong codes. Ask for a new one on your computer."}, 429
            self._pair_attempts += 1
            tries = self._pair_attempts_by_client.get(client, 0) + 1
            self._pair_attempts_by_client[client] = tries
            if self._pair_attempts > self.PAIR_MAX_TOTAL_ATTEMPTS:
                self._pair_code = None
                return {"error": "Too many wrong codes. Ask for a new one on your computer."}, 429
            if not secrets.compare_digest(supplied, str(self._pair_code)):
                remaining = self.PAIR_MAX_ATTEMPTS - tries
                _log.warning("rejected an incorrect pairing code")
                left = f"{remaining} {'try' if remaining == 1 else 'tries'} left"
                return {"error": f"That code isn’t right ({left})."}, 403
            self._pair_code = None
            self._pair_expires_at = 0.0
        token, device = paired_devices.pair(device_name, self._device_calling(client, ticket))
        _log.info("paired a new device")
        return {
            "token": token,
            "device_id": device["id"],
            "name": self.advertised_name(),
            "version": __import__("cagentic").__version__,
        }, 200

    def list_devices(self) -> dict:
        return {"devices": paired_devices.list_devices()}

    def remove_device(self, body: dict) -> dict:
        """Unpair one device, or every device with {"all": true}."""
        if body.get("all") is True:
            removed = paired_devices.remove_all()
        else:
            removed = 1 if paired_devices.remove(str(body.get("id") or "")) else 0
        return {"removed": removed, "devices": paired_devices.list_devices()}

    @staticmethod
    def open_pairing_on_running_gateway(
        port: int, token: str, path: str = "/api/pair/open"
    ) -> tuple[dict | None, str | None]:
        """Ask the running desktop app (the gateway) to open a pairing window.

        This is how the terminal's /token works: the gateway lives in the
        desktop app's process, so the terminal talks to it rather than starting
        a second one that would advertise another port with another token and
        die with the terminal. Only works when its token matches the pinned one.
        `path` is ``/api/pair/cancel`` to close the window instead.
        """
        import json as _json
        import urllib.error
        import urllib.request

        request = urllib.request.Request(
            f"http://127.0.0.1:{int(port)}{path}",
            data=b"{}",
            headers={"Content-Type": "application/json", "X-Cagentic-Token": str(token)},
            method="POST",
        )
        # Not through a proxy, which can't reach this computer, and would be handed the token.
        straight = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with straight.open(request, timeout=5) as response:
                return _json.loads(response.read() or b"{}"), None
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                # It is running with an older, unpinned token, so it predates the
                # token that was just written to the config.
                return None, "stale-token"
            return None, f"http {exc.code}"
        except (OSError, ValueError):
            return None, "unreachable"

    def advertised_name(self) -> str:
        from .discovery import machine_name

        return machine_name()

    def this_computer(self) -> dict:
        from .discovery import system

        return {"name": self.advertised_name(), "system": system()}

    def lan_url(self) -> str:
        """The address a phone should use, rather than the loopback one."""
        from .discovery import local_ipv4

        address = local_ipv4()
        if address is None:
            return self.url()
        return f"http://{address}:{self.port}"

    def abort_generation(self, chat_id: str = "", reply_id: str = "") -> None:
        """Stop the reply in a chat; in the open one for a client that doesn't say where.

        *reply_id* is the name the page gave the reply when it sent the message. A Stop pressed
        right after Send can be here first: it is kept for when the message comes. And one that
        comes late doesn't end the reply after the one it was meant for.
        """
        chat_id = chat_id or self._open.id
        with self._replies_lock:
            reply = self._replies.get(chat_id)
            if reply_id and (reply is None or reply.id != reply_id):
                self._stopped.append(reply_id)
                return
            if reply is not None:
                reply.stop_asked = True
        chat = self._known(chat_id)
        if chat is not None:
            self._stop(chat.engine)

    def _ask_again(self, key: str) -> None:
        """Take back an "always allow", or a saved rule (update_settings saves the config)."""
        state = self.engine.state
        if key in state.permissions:
            state.update(permissions={k: v for k, v in state.permissions.items() if k != key})
        saved = self.config.get("permissions")
        if not isinstance(saved, dict):
            return
        rules = {
            bucket: [rule for rule in entries if rule != key]
            if isinstance(entries, list)
            else entries
            for bucket, entries in saved.items()
        }
        if rules != saved:
            self.config["permissions"] = rules
            state.update(permission_rules=json.loads(json.dumps(rules)))

    def update_settings(self, data: dict) -> dict:
        cfg = self.config
        errors: list[str] = []

        def incoming_bool(field: str) -> bool | None:
            value = data[field]
            if isinstance(value, bool):
                return value
            errors.append(f"{field} must be true or false")
            return None

        if data.get("model"):
            # The menu's own switch: it also frees what the other local engine still holds.
            switched = self.set_model(str(data["model"]))
            if switched.get("error"):
                return {**self.get_settings(), "error": switched["error"]}
        if data.get("default_model"):
            refused = self._set_default_model(str(data["default_model"]))
            if refused:
                return {**self.get_settings(), "error": refused}
        if "temperature" in data:
            try:
                raw_temperature = data["temperature"]
                if isinstance(raw_temperature, bool):
                    raise ValueError
                t = None if raw_temperature is None else float(raw_temperature)
                if t is not None:
                    if not math.isfinite(t):
                        raise ValueError
                    t = max(0.0, min(2.0, t))
                self._apply_shared_runtime_setting("temperature", t)
                cfg["temperature"] = t
            except (TypeError, ValueError):
                _log.warning("ignoring invalid temperature %r", data.get("temperature"))
        if "tuning" in data:
            errors.extend(self._update_tuning(data["tuning"]))
        if data.get("tuning_reset") is True:
            errors.extend(self._update_tuning(tuning.defaults()))
            default_temperature = _config.default("temperature")
            self._apply_shared_runtime_setting("temperature", default_temperature)
            cfg["temperature"] = default_temperature
        if "user_name" in data:
            name = str(data.get("user_name") or "").strip() or None
            self._apply_shared_runtime_setting("user_name", name)
            cfg["user_name"] = name
        if "stream" in data:
            enabled = incoming_bool("stream")
            if enabled is not None:
                self._apply_shared_runtime_setting("ollama.stream", enabled)
                _config.set_value(cfg, "ollama.stream", self.engine.stream)
        if "ask_again" in data:
            self._ask_again(str(data["ask_again"]))
        if "yolo" in data:
            enabled = incoming_bool("yolo")
            if enabled is not None:
                self._act_without_asking(enabled)
        if "gateway_port" in data:
            try:
                raw_port = data["gateway_port"]
                if isinstance(raw_port, bool):
                    raise ValueError
                port = int(raw_port)
                if not 1 <= port <= 65535:
                    raise ValueError
                _config.set_value(cfg, "gateway.port", port)
            except (TypeError, ValueError):
                errors.append("The port must be a number from 1 to 65535.")
        if "gateway_auto_start" in data:
            enabled = incoming_bool("gateway_auto_start")
            if enabled is not None:
                _config.set_value(cfg, "gateway.auto_start", enabled)
        if "windows_sandbox" in data:
            enabled = incoming_bool("windows_sandbox")
            if enabled is not None:
                # Read on every command, so it applies to the next one; no restart.
                _config.set_value(
                    cfg, "shell.windows_sandbox", "appcontainer" if enabled else "off"
                )
        if "panels" in data:
            enabled = incoming_bool("panels")
            if enabled is not None:
                error = self._update_tool_groups({"widgets": enabled})
                if error:
                    errors.append(error)
        if "proactive_enabled" in data:
            enabled = incoming_bool("proactive_enabled")
            if enabled is not None:
                _config.set_value(cfg, "proactive.enabled", enabled)
                self.proactive_monitor.enabled = enabled
                if enabled and self.running:
                    self.proactive_monitor.start()
                elif not enabled:
                    self.proactive_monitor.stop()
        if "desktop_notifications" in data:
            enabled = incoming_bool("desktop_notifications")
            if enabled is not None:
                _config.set_value(cfg, "proactive.desktop_notifications", enabled)
                self.proactive_monitor.desktop_notifications = enabled
        if "system_prompt" in data:
            self._user_system_prompt = str(data["system_prompt"]).strip()
            self._rebuild_suffix()
            cfg["system_prompt"] = self._user_system_prompt
        if "response_style" in data:
            style = str(data.get("response_style") or "").strip().lower()
            if style in RESPONSE_STYLES:
                self._response_style = style
                cfg["response_style"] = style
                self._rebuild_suffix()
            else:
                errors.append(f"response_style must be one of {', '.join(RESPONSE_STYLES)}")
        if "effort" in data:
            result = self.set_effort(str(data.get("effort") or ""))
            if result.get("error"):
                errors.append(str(result["error"]))
        if "memory_enabled" in data:
            enabled = incoming_bool("memory_enabled")
            if enabled is not None:
                # Memory is a tool group: off means no tool, no prompt section
                # and no learning pass, in one switch.
                error = self._update_tool_groups({"memory": enabled})
                if error:
                    errors.append(error)
        if "memory_learn" in data:
            enabled = incoming_bool("memory_learn")
            if enabled is not None:
                _config.set_value(cfg, "memory.learn", enabled)
                if not enabled:
                    _learn.passes.drop()  # nor from what was said until now, once it is on again
        if "tool_groups" in data:
            error = self._update_tool_groups(data["tool_groups"])
            if error:
                errors.append(error)
        if "lan" in data:
            enabled = incoming_bool("lan")
            if enabled:
                # Connections over the network are plain HTTP, so the token can be
                # read by anyone on the same Wi-Fi (checklist audit, gap 3). The
                # page no longer offers to turn it on; it comes back with
                # encryption, alongside the phone app. Turning it off still works.
                errors.append(LAN_PAUSED)
            elif enabled is not None:
                # Read once, when the gateway binds: the page says it applies after a restart.
                _config.set_value(cfg, "gateway.lan", enabled)
        if "tailscale" in data:
            enabled = incoming_bool("tailscale")
            if enabled is not None:
                # At once, unlike the two above: it is a listener of its own. What keeps it from
                # working is told beside the switch, which stays on, since Tailscale may come later.
                _config.set_value(cfg, "gateway.tailscale", enabled)
                if enabled:
                    self.tailnet.open(wait=True)
                else:
                    self.tailnet.close()
        if "ollama_host" in data:
            error = self._update_ollama_host(data["ollama_host"])
            if error:
                errors.append(error)
            else:
                # So that its models are in every list by the answer. Where nothing answers, the
                # page goes on asking; that is no reason to hold the button back for long.
                _on_this_computer(cfg, patience=4.0)
        cloud: dict[str, str | None] = {}  # what is new, by its place in the config
        before = len(errors)
        if "openai_base_url" in data:
            try:
                cloud["openai.base_url"] = cloud_address(str(data.get("openai_base_url") or ""))
            except ValueError as exc:
                errors.append(str(exc))
        for provider in CLOUD:
            field = f"{provider}_api_key"
            if field not in data:
                continue
            raw_key = data[field]
            if raw_key is not None and not isinstance(raw_key, str):
                errors.append(f"{field} must be text")
                continue
            # Empty removes the saved key. The key is stored and never sent back.
            try:
                cloud |= new_key(cfg, provider, raw_key or "", cloud.get("openai.base_url"))
            except WrongKeyError as exc:
                there = {"openai": "OpenAI, above", "anthropic": "Anthropic, below"}
                where = f" Paste it under {there[exc.goes_to]}." if exc.goes_to else ""
                errors.append(f"{exc}{where}")
        if len(errors) > before:
            cloud.clear()  # one without the other would send a key to a company it isn't for
        if cloud:
            save_cloud(cfg, cloud)
            # Asked now, so that the answer says whether the key works and its models are in the
            # menu by then. Only these: a frozen Ollama held "Save" back for twelve seconds.
            for provider in sorted({place.partition(".")[0] for place in cloud}):
                self._check_key(provider)
            self._use_new_key()
        if "github_token" in data:
            token = pasted_key(str(data["github_token"] or "")) or None
            if token and not looks_like_a_key(token):
                errors.append(
                    "That doesn't look like an access token. Copy it again and paste only the token."
                )
            else:
                self._use_github_token(token)
                self._github_refused = ""
                if token:  # nobody pastes one to leave it unused
                    self._update_tool_groups({"github": True})
        if "search_service" in data or "search_key" in data:
            if wrong := self._choose_search(data):
                errors.append(wrong)
        # Said out loud: this used to go to the log only, so Settings answered "Saved" on a full
        # disk or a read-only folder and the change was gone after a restart.
        not_saved = self._persist_command_config()
        if not_saved:
            errors.append(not_saved)
        result = self.get_settings()
        if errors:
            # Once each: the effort dial saves on its own as well.
            result["error"] = "; ".join(dict.fromkeys(errors))
        return result

    def _update_tuning(self, changes: object) -> list[str]:
        """Save and apply the Settings > Tuning dials: ``{name: value}``, None for automatic."""
        if not isinstance(changes, dict):
            return ["tuning must map a setting to its value"]
        errors: list[str] = []
        stay = tuning.read(self.config, "keep_alive")
        pictures = tuning.read(self.config, "pictures_on_demand")
        for name, value in changes.items():
            dial = tuning.BY_NAME.get(str(name))
            if dial is None:
                errors.append(f"unknown tuning setting: {name}")
                continue
            wrong = command_utils.validate_config_value(dial.key, value, self.config)
            if wrong:
                errors.append(wrong)
                continue
            tuning.store(self.config, dial.name, value)
            with self._model_lock:
                self._apply_shared_runtime_setting(dial.key, tuning.read(self.config, dial.name))
        if tuning.read(self.config, "keep_alive") != stay:
            self.model_memory.keep_as_set()
        if tuning.read(self.config, "pictures_on_demand") != pictures:
            work = threading.Thread(target=self._weigh_again, name="picture-part", daemon=True)
            work.start()
            work.join(2.0)  # so that the page mostly has it when it looks
        return errors

    def _weigh_again(self) -> None:
        """How much of each model comes into memory has changed, and with it how well it runs."""
        picture_part.prepare(_build_client(self.config, "ollama"))
        self._refresh_model_list()

    def tuning_status(self) -> dict:
        """What the active local model allows.

        This is what makes the dials more than guesses: the longest context the
        model supports, how many layers it has, and the values its author set. How it
        is loaded right now is in `memory_status`, for this page as for every other.
        """
        provider, name = _parse_model(self._model_spec)
        if provider != "ollama" or not name:
            # What the meter under the chat says. The page showed the number saved for Ollama here:
            # 64K, about a model of Magnitude's that reads 128K.
            told = {"local": False, "model": name, "context": self._open_window()}
            told["context_memory"] = self._context_memory()
            if provider == "magnitude" and name:
                sizes = magnitude.engine.context_sizes(name)
                told.update(sizes=sizes, usual=magnitude.usual_size(sizes))
            return told
        limits = _build_client(self.config, "ollama").model_limits(name)
        memory = self._context_memory()
        most = limits.get("context") or int(tuning.BY_NAME["num_ctx"].high)
        longest = self._longest_context(name, limits.get("context") or 0)
        return {
            "local": True,
            "model": name,
            "limits": limits,
            "context_memory": memory,
            # What an empty box for the context length gives this model.
            "auto_context": min(tuning.AUTO_CONTEXT, limits.get("context") or tuning.AUTO_CONTEXT),
            "longest": ollama_env.longer(longest, most, memory["kind"]),
        }

    def _context_memory(self) -> dict:
        """How much memory Ollama keeps the context in, and why that can't be changed here, if so."""
        return {
            "kind": ollama_env.chosen(),
            "shares": ollama_env.SHARES,
            "why_not": ollama_env.why_not(ollama_host(self.config)),
        }

    def set_context_memory(self, kind: Any) -> tuple[dict, int]:
        """Have Ollama keep the context of its models in less memory, or in all of it again ("").

        Ollama reads that when it starts, so a running one is restarted. A download waits for it
        and goes on, and so does a load; a reply would be cut off, so that one goes first.
        """
        if not isinstance(kind, str) or kind and kind not in ollama_env.SHARES:
            return {"error": "That isn't a size for the context memory."}, 400
        if why := ollama_env.why_not(ollama_host(self.config)):
            return {"error": why}, 400
        if not self._restarting_ollama.acquire(blocking=False):
            return {"error": "Ollama is restarting already. Try again in a moment."}, 409
        try:
            if kind == ollama_env.chosen():
                return self.tuning_status(), 200
            writing = [self._spec_of(c.engine) for c in self._all_chats() if c.emit is not None]
            if any(_parse_model(spec)[0] == "ollama" for spec in writing):
                busy = "Ollama has to restart for this, and a model is writing a reply."
                return {"error": f"{busy} Change it when that is done."}, 409
            self._end_errands("Ollama was restarted meanwhile.")
            try:
                ollama_env.choose(kind)
            except OSError:
                _log.warning("could not save Ollama's context memory", exc_info=True)
                return {"error": "This couldn't be saved on this computer."}, 502
            problem = ollama_env.restart(_build_client(self.config, "ollama"))
        finally:
            self._restarting_ollama.release()
        return {**self.tuning_status(), **({"problem": problem} if problem else {})}, 200

    def _open_window(self) -> int:
        """How much the open chat's chosen model reads at once, by the same rule as the meter."""
        engine, spec = self._open.engine, self._model_spec
        if engine._spec == spec:
            return engine.context_window()
        # The engine keeps the old model until its reply has ended.
        return command_utils.context_window(self.config, model_spec=spec)

    def _longest_context(self, name: str, made_for: int) -> dict[str, int | None]:
        """How long a context this computer has room for with an installed model."""
        key = self._model_id(name)
        m = next((m for m in self._models_here() if self._model_id(str(m["name"])) == key), {})
        raw_details = m.get("details")
        details: dict = raw_details if isinstance(raw_details, dict) else {}
        hw, _ = self._computer()
        return hardware.longest_context(
            hw,
            0 if m.get("remote_host") else loads_size(m),
            made_for or int(tuning.BY_NAME["num_ctx"].high),
            name=name,
            architecture=str(details.get("family") or ""),
        )

    # ------------------------------------------------------------- memory ----

    def memory_overview(self) -> dict:
        """Everything Settings > Personalization shows about memory and learned skills."""
        from . import memory as _memory
        from . import skills as _skills

        items = _memory.list_memories(everything=True)
        return {
            "memories": [
                {
                    "id": m.id,
                    "text": m.text,
                    "kind": m.kind,
                    "kind_label": _memory.KIND_LABELS.get(m.kind, m.kind),
                    "folder": m.scope,
                    "source": m.source,
                    "updated_at": m.updated_at,
                }
                for m in items
            ],
            "skills": [
                {
                    "name": sk.name,
                    "description": sk.description,
                    "updated": sk.updated,
                    "updated_at": _changed_at(sk.path),
                    "source": sk.source,
                    "path": str(sk.path),
                    # The steps themselves, so Settings can show what Cagentic
                    # wrote instead of only a name: a skill you can't read is a
                    # skill you can't judge.
                    "steps": _skill_steps(sk.path),
                }
                for sk in _skills.learned_skills()
            ],
        }

    def memory_forget(self, data: dict) -> dict:
        from . import memory as _memory

        if data.get("all") is True:
            count = _memory.forget_all()
            self._refresh_shared_prompts()
            return {"ok": True, "forgotten": count, **self.memory_overview()}
        gone = _memory.forget(str(data.get("id") or ""))
        if gone is None:
            return {"error": "That memory no longer exists."}
        self._refresh_shared_prompts()
        return {"ok": True, "forgotten": 1, **self.memory_overview()}

    def memory_restore(self, data: dict) -> dict:
        """Put back a memory just forgotten from Settings (the toast's Undo).

        Forgetting has no confirmation, the way it doesn't in other assistants,
        so it needs a way back. The memory returns with a new id; its text,
        kind, folder and source are what Settings was showing a moment ago.
        """
        from . import memory as _memory

        try:
            _memory.remember(
                str(data.get("text") or ""),
                str(data.get("kind") or "about"),
                workspace=str(data.get("folder") or "") or None,
                source=str(data.get("source") or "told"),
            )
        except _memory.MemoryRefused as exc:
            return {"error": str(exc)[:1].upper() + str(exc)[1:]}
        self._refresh_shared_prompts()
        return {"ok": True, **self.memory_overview()}

    def memory_undo(self, data: dict) -> dict:
        """Take back what one call in a chat did to a memory or a skill."""
        try:
            _learn.kept_by(data).undo(data)
        except ValueError as exc:  # MemoryRefused, SkillRefused
            return {"error": str(exc)[:1].upper() + str(exc)[1:]}
        self._refresh_shared_prompts()
        return {"ok": True, **self.memory_overview()}

    def memory_update(self, data: dict) -> dict:
        from . import memory as _memory

        try:
            # In their own words now, whoever wrote it first.
            text = str(data.get("text") or "")
            _memory.update(str(data.get("id") or ""), text, source="told")
        except _memory.MemoryRefused as exc:
            return {"error": str(exc)[:1].upper() + str(exc)[1:]}
        self._refresh_shared_prompts()
        return {"ok": True, **self.memory_overview()}

    def skill_delete(self, data: dict) -> dict:
        from . import skills as _skills

        name = str(data.get("name") or "")
        # Settings only lists skills Cagentic wrote; refuse anything else here too.
        if name not in {sk.name for sk in _skills.learned_skills()}:
            return {"error": "Only skills Cagentic wrote can be removed here."}
        try:
            _skills.delete_skill(name)
        except _skills.SkillRefused as exc:
            return {"error": str(exc)}
        self._refresh_shared_prompts()
        return {"ok": True, **self.memory_overview()}

    def skill_restore(self, data: dict) -> dict:
        """Put back a skill just removed from Settings (the toast's Undo)."""
        from . import skills as _skills

        try:
            _skills.restore_skill(data.get("name"))
        except _skills.SkillRefused as exc:
            return {"error": str(exc)[:1].upper() + str(exc)[1:]}
        self._refresh_shared_prompts()
        return {"ok": True, **self.memory_overview()}

    def _update_tool_groups(self, changes: object) -> str | None:
        """Turn tool groups on or off from the settings page: ``{name: bool}``."""
        if not isinstance(changes, dict):
            return "tool_groups must map a group name to true or false"
        state = self.agent.state
        groups = set(state.tool_groups if state.tool_groups is not None else DEFAULT_GROUPS)
        for name, enabled in changes.items():
            if name not in TOOL_GROUPS or not isinstance(enabled, bool):
                return f"unknown tool group '{name}'"
            if enabled:
                groups.add(name)
            else:
                groups.discard(name)
        state.update(tool_groups=groups)
        _config.set_value(self.config, "tool_groups", sorted(groups))
        if changes.get("memory") is False:
            _learn.passes.drop()
        if "widgets" in changes:
            _config.set_value(self.config, "gateway.panels", changes["widgets"])
        if changes.get("browser"):
            # The settings file may say otherwise, and whoever switches it on wants it.
            _config.set_value(self.config, "browser.enabled", True)
        self._refresh_shared_prompts()
        return None

    def _update_ollama_host(self, raw: object) -> str | None:
        """Point Cagentic at another Ollama. Applies to the running client when one is in use."""
        from .ollama_client import OllamaClient

        if os.environ.get("OLLAMA_HOST"):
            return "OLLAMA_HOST is set in the environment and overrides this setting."
        try:
            host = ollama_address(str(raw or ""))
        except ValueError:
            # Found out before it is kept: no client can be built from a config.json with such
            # an address in it, and then the app doesn't start any more.
            return "That address can't be used. It should look like http://localhost:11434"
        self.config["host"] = host
        for chat in self._all_chats():
            for client in (chat.client, chat.engine.client):
                if isinstance(client, OllamaClient):
                    client.host = host
        return None

    def delete_all_chats(self) -> dict:
        """Delete every saved chat and start a fresh one. There is no undo."""
        with self._all_stopped() as chats:
            if chats is None:
                return {"error": _NOT_STOPPED}
            self._end_beside(lambda job: True)
            proactive.dismiss_about("background")
            _learn.passes.drop()  # nothing deleted here comes back as something "noticed"
            self._remove_attachments()
            removed = 0
            for entry in sessions.list_all():
                chat_id = entry["id"]
                try:
                    removed += sessions.delete(chat_id)
                except OSError:
                    # In use by another program (Windows). The rest can still go.
                    _log.warning("could not delete chat %s", chat_id, exc_info=True)
                    continue
                for proj in projects.list_all():
                    if chat_id in proj.get("chats", []):
                        projects.remove_chat(proj["id"], chat_id)
            for chat in chats:
                self._forget(chat)
            self._left.clear()
            _transcript.forget_all()
            storage.compact()
            self._show(self._begin_chat())
            return {
                "removed": removed,
                "chats": self.list_chats(),
                "current": self.current_chat(),
                "projects": self.list_projects(),
            }

    @contextlib.contextmanager
    def _all_stopped(self) -> Iterator[list[_Chat] | None]:
        """Every chat in memory, with its reply ended and its lock held; None when one goes on."""
        held: list[_Chat] = []
        try:
            for chat in self._all_chats():
                stopped = self._interrupt_turn(chat)
                if stopped is None:
                    yield None
                    return
                held.append(stopped)
            yield held
        finally:
            for chat in held:
                chat.lock.release()

    def export_chats(self) -> dict:
        """Every saved chat as one JSON document, for the settings page's export.

        As the page shows them. The export held what the model was sent instead: the whole text
        of every attached file inside the person's messages, and the app's own notes to it.
        """
        self._flush()
        chats = []
        for entry in sessions.list_all():
            session = sessions.load(entry["id"])
            if not session:
                continue
            chats.append(
                {
                    "id": session.get("id"),
                    "title": session.get("title"),
                    "model": session.get("model"),
                    "created_at": session.get("created_at"),
                    "updated_at": session.get("updated_at"),
                    "project": session.get("project"),
                    "messages": [
                        {"role": m["role"], "content": m["content"]}
                        for m in self.render_messages(session["messages"])
                        if m["content"]
                    ],
                }
            )
        return {
            "app": "Cagentic",
            "version": __import__("cagentic").__version__,
            "exported_at": int(time.time()),
            "chats": chats,
        }

    # Namespaces that are credentials, not the person's data: an export is a file
    # people email to themselves and drop into cloud folders.
    _EXPORT_SKIP = frozenset({paired_devices.NAMESPACE, _UNSEEN, mcp_auth.NAMESPACE, KNOWN})

    def export_everything(self) -> dict:
        """The whole local store as one document (Settings > Data > Export everything).

        "Export chats" covered conversations only; memories, goals, calendar,
        inbox, tasks and notes had no way out but copying the database (audit
        gap 7). Every secret-named field is dropped, in the settings too, so the
        file carries no passwords or keys.
        """
        from . import integrations as _integrations
        from . import memory as _memory
        from . import notes as _notes
        from . import skills as _skills
        from . import storage as _storage

        self._flush()

        def scrub(value, key="", settings=False):
            if isinstance(value, dict):
                if key in ("env", "headers"):
                    # An MCP server's keys go by any name here, so none of the values go along.
                    return dict.fromkeys(value, "(left out)")
                return {
                    k: scrub(v, str(k), settings)
                    for k, v in value.items()
                    if not _config.is_secret_key(str(k))
                }
            if settings and key in ("command", "args", "url"):
                return _without_keys(value, key)
            if isinstance(value, list):
                return [scrub(v, key, settings) for v in value]
            if settings and isinstance(value, str):
                # An address with a sign-in in it, and a rule for a command that has a key in it.
                value = _URL_SIGN_IN.sub("://", value)
                if key in ("allow", "deny", "ask") and _memory.looks_secret(value):
                    return "(left out)"
            return value

        store = scrub(_storage.export_all(exclude=self._EXPORT_SKIP))
        for calendar in store.get(_integrations._NS, []):
            # A calendar's private address is its password: whoever has it can read everything.
            # The note an older version made about a failed update quotes the whole address.
            if isinstance(calendar, dict) and calendar.get("url"):
                calendar["url"] = _integrations.host_of(calendar)
                for inner in ("last_error", "home", "push_to", "tags", "sent", "etag"):
                    calendar.pop(inner, None)
        return {
            "app": "Cagentic",
            "kind": "everything",
            "version": __import__("cagentic").__version__,
            "exported_at": int(time.time()),
            "store": store,
            "notes": {note.name: note.body for note in _notes.list_all()},
            "skills": _skills.texts(),  # files too, so the store above has none of them
            "settings": scrub(self.config, settings=True),
        }

    def _upload_folders(self) -> list[Path]:
        """Where chats kept their attachments: in the workspace, in the ones before it, in each
        project's folder, and in the folders they were moved to."""
        folders = {self._default_workspace, *self._folders_with_uploads()}
        folders |= {chat.engine.state.workspace for chat in self._all_chats()}
        for entry in sessions.list_all():
            if entry.get("workspace"):
                folders.add(Path(entry["workspace"]))
            project = entry.get("project") or {}
            if project.get("kind") == "gatewayFolder":
                with contextlib.suppress(WorkspaceError):
                    folders.add(self.workspace_policy.validate(project.get("value")))
        return [folder / UPLOAD_DIR for folder in sorted(folders)]

    def _remove_attachments(self) -> bool:
        """Delete the files attached to every chat, while the chats still say where they are.

        They are copies kept beside the workspace's own files, so without this "Delete all
        chats" left each one behind where nobody would think to look. False if some stayed.
        """
        folders = self._upload_folders()
        for folder in folders:
            shutil.rmtree(folder, ignore_errors=True)
            # One on a drive that isn't there now stays on the list for the next time.
            if folder.parent.parent.is_dir() and not folder.exists():
                storage.delete(_UPLOAD_FOLDERS, str(folder.parent.parent))
        return not any(folder.exists() for folder in folders)

    # Folders and files under the config folder that hold the person's data.
    # Settings (config.json), the browser bridge key and the desktop app's own
    # state are kept, so the app still opens set up; the page says so.
    _ERASE_DIRS = (
        "sessions",
        "projects",
        "tasks",
        "teams",
        "notes",
        "skills",
        "transcripts",
        "backups",
        "screenshots",  # of pages in their browser
        "downloads",
    )
    _ERASE_FILES = ("reminders.json", "history")

    def erase_all_data(self) -> dict:
        """Delete every chat with its attachments, memory, note, skill, task, goal, event,
        inbox item, routine, paired device and backup on this computer (audit gap 8).

        "Delete all chats" removed chats only, and the uninstaller leaves the
        folder behind, so there was no one place to start over from.
        """
        from . import storage as _storage

        with self._all_stopped() as chats:
            if chats is None:
                return {"error": _NOT_STOPPED}
            self._end_beside(lambda job: True)
            _learn.passes.drop()  # nothing deleted here comes back as something "noticed"
            root = _config.config_dir()
            failed: list[str] = []
            if not self._remove_attachments():
                failed.append("attachments")
            for chat in chats:
                self._forget(chat)
            # Files first: the JSON mirrors would otherwise be migrated straight
            # back into the database the next time something lists them.
            for name in self._ERASE_DIRS:
                target = root / name
                if target.exists():
                    shutil.rmtree(target, ignore_errors=True)
                    if target.exists():
                        failed.append(name)
            # With what was put aside of a damaged database: it holds the same things.
            for target in (*(root / n for n in self._ERASE_FILES), *root.glob("state.damaged-*")):
                try:
                    target.unlink()
                except FileNotFoundError:
                    pass
                except OSError:
                    failed.append(target.name)
            # The log is held open by its handler (and Windows won't unlink an
            # open file), so empty it in place instead.
            for log in (root / "logs").glob("*.log*") if (root / "logs").is_dir() else ():
                try:
                    with open(log, "w", encoding="utf-8"):
                        pass
                except OSError:
                    failed.append(f"logs/{log.name}")
            self._left.clear()
            removed = _storage.erase_all()
            paired_devices.forget_cache()
            self._show(self._begin_chat())
            if failed:
                _log.warning("erase left behind: %s", ", ".join(failed))
            return {
                "removed": removed,
                "left_behind": failed,
                "chats": self.list_chats(),
                "current": self.current_chat(),
                "projects": self.list_projects(),
            }

    def set_model(self, model: str, chat: _Chat | None = None) -> dict:
        """Choose the model of a chat, the open one if none is named, and with it of the new chats
        from now on.

        Accepts plain model names (Ollama) or 'provider:model' strings
        (e.g. 'openai:gpt-4o', 'anthropic:claude-opus-4-8'). One that can't answer is refused, and
        the model there is stays.
        """
        model, chat = local_models.as_run((model or "").strip()), chat or self._open
        if not model:
            return {"model": chat.spec}
        problem = self._why_not(model)
        if problem:
            return {"error": problem, "model": chat.spec}
        return self._choose(model, chat)

    def _choose(self, model: str, chat: _Chat | None = None) -> dict:
        self._ahead.stop()  # another one answers now
        with self._model_lock:  # so that chat, default and client are of one choice
            chat = chat or self._open
            with self._chat_lock:
                # Looking the model up took a moment, in which another chat may have been opened and
                # this one put away. The choice went to the one that was open by then (Dec 2026).
                if chat.deleted:
                    raise _Refused(409, _CHAT_GONE, "gone")
                chat = self._chats.setdefault(chat.id, chat)
            error = self._activate_model(model, chat)
            if error:
                return {"error": error, "model": chat.spec}
            chat.session["model"] = chat.spec
            save_error = self._set_default(chat.spec)
        self._let_go(chat)  # stored, unless it is the open one or being answered
        if save_error:
            return {"error": save_error, "model": chat.spec}
        if chat.emit is not None and (chat.asked or not chat.waiting):
            # The reply on screen is still the other model's, so the page can say from when on.
            return {"model": chat.spec, "after_reply": True}
        return {"model": chat.spec}

    def _set_default_model(self, model: str) -> str | None:
        """Choose the model of new chats alone (Settings). The open chat keeps the one it has,
        unless nothing was said in it yet: then it is a new one. Returns what is wrong, if anything.
        """
        if not self._stored_messages(self.engine):
            return self.set_model(model).get("error")
        return self._why_not(model) or self._set_default(model.strip())

    # How long a click waits to hear whether its model is there.
    GLANCE = 0.3

    def _why_not(self, spec: str) -> str:
        """Why this model can't answer, as a sentence; "" when it can, or when nobody knows.

        Only what is certain counts. An engine that is off or slow says nothing about its models:
        they are still on the disk.
        """
        provider, _ = _parse_model(spec)
        try:
            _build_client(self.config, provider)
        except RuntimeError as exc:
            return client_problem(provider, exc, self.config)
        if provider in CLOUD:
            return ""
        name, key = self._called(spec), self._model_id(spec)
        found = _on_this_computer(self.config, patience=self.GLANCE)
        listed = {self._model_id(m["name"]): m for m in (*found.ollama, *found.magnitude)}
        if key in listed:
            if not can_chat(listed[key]):
                return f"{name} is made for searching texts, so it can't chat."
            return re.sub(r"^It\b", lambda _: name, str(listed[key].get("unsupported") or ""))
        if not self._is_gone(spec, set(), ollama_answered=not found.problem):
            return ""
        arriving = [row["model"] for row in self.list_pulls() if row["state"] == "running"]
        if key in map(self._model_id, arriving):
            return f"{name} is still being downloaded."
        return f"{name} isn't on this computer. Download it under Models, or choose another one."

    def _activate_model(self, model_spec: str, chat: _Chat | None = None) -> str | None:
        """Have a chat, the open one if none is named, answered by this model, from the next
        message on."""
        model_spec = self._as_listed(str(model_spec or "").strip())
        provider, model_name = _parse_model(model_spec)
        if not model_name:
            return "model name is required"
        try:
            new_client = _build_client(self.config, provider)
        except RuntimeError as exc:
            return client_problem(provider, exc, self.config)
        with self._model_lock:
            chat = chat or self._open
            chat.client, chat.model = new_client, model_name
            if chat is self._open:
                self.agent.client = self.agent.engine.client = new_client
                self.agent.model = model_name
            chat.spec = model_spec if provider != "ollama" else model_name
            if chat.emit is None:
                self._use_chosen_model(chat)
        return None

    def _use_new_key(self) -> None:
        """Give the chosen cloud model the key and address that were just saved.

        Its client kept the ones it was made with until the app was restarted: a corrected key
        went on being refused, and a removed one went on being used (Dec 2026).
        """
        # Without its key at the start the app runs without a model, and the choice is still there.
        chosen = self._model_spec or str(self.config.get("model") or "")
        own = str(self.session.get("model") or "")
        if _parse_model(own)[0] in CLOUD and self._stored_messages(self.engine):
            chosen = own  # another one may have stood in for it while it had no key
        if _parse_model(chosen)[0] in CLOUD:
            if self._activate_model(chosen) is None:
                self.start_problem = ""
            elif self._model_id(chosen) == self._model_id(self._model_spec):
                # Without a key none of its models can answer, as if this one had been deleted.
                self._go_on_with(self._model_after(chosen, self.installed_models()["models"]))
        provider = _parse_model(self.default_model)[0]
        if self._model_spec and provider in CLOUD and not connected(self.config, provider):
            # The open chat has another model, but new ones would begin with one of these.
            following = self._model_after(self.default_model, self.installed_models()["models"])
            self._set_default(following)

    def _use_chosen_model(self, chat: _Chat) -> None:
        """Give a chat's engine the model that was chosen for it.

        Only between replies (`_begin_reply`, `_end_reply`). A choice used to go through at once:
        a reply that was using tools carried on with the new model after its next one, and what
        the first model couldn't do was saved as the second one's shortcoming (Dec 2026).
        """
        if chat.asked:
            return
        engine = chat.engine
        before = str(engine.state.active_model_spec or "")
        if engine.client is chat.client and before == chat.spec:
            engine.model = chat.model
            return
        if _sent_to(chat.spec) not in ("", _sent_to(before)):
            # The pass that looks for something to remember reads what was said since the last
            # one. Left to the new model, a private chat with a local one went to a company
            # when New chat was pressed (Dec 2026). The model that was told can still do it.
            engine.maybe_learn(ending=True)
            told = engine.messages
            # A question still waiting for its model to load is the new one's to answer, and to read.
            engine.learner.restart(told[:-1] if chat.waiting else told)
        engine.client = chat.client
        engine.model = chat.model
        engine.state.update(active_model_spec=chat.spec)
        self._fit_to_model(engine, ask=False)
        self._rebuild_suffix(chat)

    @staticmethod
    def _spec_of(engine) -> str:
        """The model that answers in *engine*, which another choice doesn't change meanwhile."""
        return str(engine.state.active_model_spec or engine.model or "")

    @staticmethod
    def _fit_to_model(engine, *, ask: bool = True) -> bool:
        """Have *engine* offer its tools in the way its model can take them: named in the
        instructions instead of defined beside them when the model doesn't know tools, because it
        refuses the whole message over those. Whether that is another way than before."""
        native = takes_tools(Gateway._spec_of(engine), engine.config or {}, ask=ask)
        if native == engine.state.tools_enabled:
            return False
        engine.state.update(tools_enabled=native)
        engine.refresh_system_prompt()
        return True

    def _begin_reply(self, emit: Any, chat: _Chat | None = None) -> None:
        chat = chat or self._open
        with self._model_lock:
            chat.emit, chat.place, chat.free = emit, next(self._places), 0.0
            self._use_chosen_model(chat)
            if chat.spec:
                chat.session["model"] = chat.spec  # the chat goes on with this one

    def _end_reply(self, chat: _Chat | None = None) -> None:
        chat = chat or self._open
        with self._model_lock:
            chat.emit, chat.place, chat.asked = None, 0, False
            self._last_reply = time.time()
            self._use_chosen_model(chat)  # another one may have been chosen meanwhile
            late, self._late_dials = self._late_dials, set()
            for dial in map(
                tuning.BY_NAME.__getitem__, late
            ):  # what another reply needs stays late
                self._apply_shared_runtime_setting(dial.key, tuning.read(self.config, dial.name))

    def computers(self) -> dict:
        """This computer and the person's others that a phone can switch to.

        Asked again at most twice a minute: every window and every reload of a phone comes by here,
        and each look starts the Tailscale program and knocks on every computer.
        """
        with self._computers_lock:
            asked, others = self._computers
            if not self.tailnet.address:
                others = []
            elif time.monotonic() - asked > 30:
                others = tailnet.other_computers(list(dict.fromkeys((self.port, 8700))))
                self._computers = (time.monotonic(), others)
        return {"name": self.advertised_name(), "others": others}

    def presence(self) -> dict:
        """The one answer an allowed website may read: that Cagentic is here.

        Deliberately thin. No token, no chats, no workspace, no settings —
        only enough for the page to say "Cagentic is running with these
        models" and link to this UI, which then authenticates on its own.
        Model names come from the cache so a slow or absent Ollama never makes
        the page wait; a miss kicks off a background refresh instead.
        """
        cached = _all_models(self.config, cached_only=True)
        local = [str(m) for m in (cached.get("ollama") or [])][:_PRESENCE_MAX_MODELS]
        if not local:
            _warm_model_cache(self.config)
        return {
            "app": "cagentic",
            "version": __import__("cagentic").__version__,
            "model": self._model_spec,
            "models": local,
            "ui": "/",
        }

    def bootstrap(self, chat_id: str = "", empty: bool = False) -> dict:
        """All that a page begins with. One that is reloaded says which chat it was showing: with
        two windows it came back with the other one's."""
        chats = self.list_chats()  # first: it takes in what the terminal has added to a chat
        try:
            chat = self.shown_chat(chat_id, empty)
        except _Refused:  # deleted meanwhile
            chat = self._open
        settings = self.get_settings()
        settings.update(model=chat.spec, chat=chat.id, workspace=str(chat.engine.state.workspace))
        return {
            "version": __import__("cagentic").__version__,
            "user_name": self.agent.state.user_name,
            # Which computer this is. A phone can't know: it went by its own make, and called every
            # computer a Mac.
            "computer": self.this_computer(),
            "model": chat.spec,
            "chats": chats,
            "current": self.current_chat(chat),
            "settings": settings,
            "projects": self.list_projects(),
            "commands": self.list_commands(),
            # Collama-compat keys, kept for existing API clients.
            "workspace": settings["workspace"],
            "effort": getattr(self.agent.state, "effort", "medium"),
            "yolo": settings["yolo"],
            "models": settings.get("models") or [],
        }

    def list_commands(self) -> list[dict]:
        """What the composer lists when "/" is typed: the catalogue _handle_cmd answers to, then
        the commands of the folder the chat works in, which are sent like any other message."""
        rows: list[dict] = [
            {"name": name, "args": args, "hint": hint}
            for name, args, hint in GATEWAY_COMMANDS
            if name != "token" or self.lan or self.tailnet.wanted  # no phone could get here
        ]
        own = command_summaries(self.engine.state.workspace)
        if "research" not in own:
            hint = "read many pages and write a report with sources"
            rows.append({"name": "research", "args": "<question>", "hint": hint, "message": True})
        for name, summary in own.items():
            if name not in GATEWAY_COMMAND_NAMES:
                hint = f"{summary} (this folder)"
                rows.append({"name": name, "args": "[text]", "hint": hint, "message": True})
        return rows

    # -- Collama-compat surface (alternate paths/shapes) ---------------------

    def set_workspace(self, path: object) -> dict:
        self._work_in(self.workspace_policy.validate(path))
        return {"ok": True, "workspace": str(self._default_workspace)}

    def _work_in(self, folder: Path) -> None:
        if (self._default_workspace / UPLOAD_DIR).is_dir():
            self._note_upload_folder(self._default_workspace)
        if folder != self._default_workspace:
            storage.put(_WORKED_IN, str(self._default_workspace), str(self._default_workspace))
        self._default_workspace = folder
        self.agent.state.update(workspace=folder)
        self.session.pop("workspace", None)  # the open chat works there too
        try:
            self._activate_session_project(self._open)
        except Exception:
            _log.warning("failed to refresh prompt after workspace switch", exc_info=True)

    def workspace_folder(self) -> Path:
        """The folder Cagentic works in. One chat's project can have a folder of its own."""
        return self._default_workspace

    def choose_workspace(self, path: str) -> dict:
        """Settings > General > Workspace > Change…: from now on Cagentic works in this folder.

        Only the desktop shell calls it, with what the person picked in the system's own folder
        window. That may lie anywhere, unlike a path that comes in over HTTP (`set_workspace`).
        """
        if not self._turn_lock.acquire(blocking=False):
            return {
                "error": "Cagentic is still working on a reply. Change the folder when it is done."
            }
        try:
            try:
                folder = self.workspace_policy.allow(path)
            except WorkspaceError as exc:
                _log.warning("can't work in %s: %s", path, exc)
                if self.workspace_policy.fixed and exc.status == 403:
                    return {"error": "The settings file allows only other folders."}
                return {"error": "Cagentic isn't allowed to open this folder."}
            self._work_in(folder)
            home = folder == Path.home().resolve()
            _config.set_value(self.config, "gateway.workspace", None if home else str(folder))
            result = {"workspace": str(folder)}
            if problem := self._persist_command_config():
                result["error"] = problem
            return result
        finally:
            self._turn_lock.release()

    def browse_workspace(self, path: str) -> dict:
        return self.workspace_policy.browse(path)

    def begin_collama_turn(self, project) -> _Chat:
        """Preflight a Collama turn in the open chat, and keep its lock for the reply."""
        chat = self._claim(self._open)
        if chat is None:
            raise WorkspaceError(STILL_WORKING, 409)
        with self._freed_if_it_fails(chat):
            if project is None and chat.session.get("project") is None:
                raise WorkspaceError("a project is required for Collama requests")
            if project is not None:
                self.pin_collama_project(project, chat)
            else:
                self._activate_session_project(chat, needed=True)
        return chat

    def compact_context(
        self, session_id: str, project, threshold: object = 0.90
    ) -> tuple[dict, int]:
        """Atomically compact one pinned Collama session."""
        try:
            if not isinstance(threshold, (str, int, float)):
                raise TypeError
            threshold_value = float(threshold)
        except (TypeError, ValueError):
            return {"error": "threshold must be a number between 0 and 1"}, 400
        if not 0 < threshold_value <= 1:
            return {"error": "threshold must be greater than 0 and at most 1"}, 400
        try:
            requested_project = self.validate_project(project)
        except WorkspaceError as exc:
            return {"error": str(exc)}, 400 if exc.status == 404 else exc.status
        found = self._find_chat(session_id)
        if found is None:
            # Reserve 404 for clients probing an unsupported endpoint.
            return {"error": f"session {session_id!r} does not exist"}, 400
        chat = self._claim(found)
        if chat is None:
            return {"error": "session is busy; try compaction again after the turn finishes"}, 409
        try:
            target = dict(chat.session)
            working = [dict(message) for message in chat.engine.messages]

            pinned = target.get("project")
            try:
                pinned = self.validate_project(pinned) if pinned is not None else None
            except WorkspaceError:
                pinned = target.get("project")
            if pinned != requested_project:
                return {"error": "project does not match the session's pinned project"}, 409

            # Size the budget against the session's own model, not the config
            # default — a session saved under a 200k model must not be
            # compacted as if it were running on an 8k local one.
            target_model = str(target.get("model") or self._model_spec)
            context_window = command_utils.context_window(self.config, model_spec=target_model)
            max_tokens = max(1, int(context_window * threshold_value))
            before = count_messages(normalize_messages_for_api(working), target_model)
            report = manage_context(
                working,
                max_tokens=max_tokens,
                keep_recent=6,
                summarize_with_model=lambda older: self._summarize_compaction(older, target_model),
            )
            after = (
                count_messages(normalize_messages_for_api(working), target_model)
                if report.triggered
                else before
            )

            if report.triggered:
                persisted = [
                    message
                    for message in working
                    if message.get("role") != "system"
                    or SUMMARY_MARKER in str(message.get("content") or "")
                ]
                target["messages"] = persisted
                target["project"] = requested_project
                sessions.save(target)
                with self._chat_lock:
                    chat.session, chat.engine.messages = target, working
                    chat.saved_mark = self._chat_mark(chat)

            return {
                "id": target["id"],
                "messages": self.render_messages(working),
                "before": before,
                "after": after,
                "usage": {"input": after},
                "project": requested_project,
            }, 200
        finally:
            chat.lock.release()
            self._let_go(chat)

    def _summarize_compaction(self, older: list[dict], model_spec: str) -> str | None:
        """Create a durable handoff summary using the session's provider."""
        provider, model_name = _parse_model(model_spec)
        client = (
            self._open.client
            if model_spec == self._model_spec
            else _build_client(self.config, provider)
        )
        if not local_models.in_memory(client, model_name):
            return None  # it isn't worth pushing out the model in use; the plain summary will do
        # Within the model's own window: sent whole, a chat too long to continue was also too
        # long to sum up.
        window = command_utils.context_window(self.config, model_spec=model_spec)
        transcript = digest(older, max(500, window // 2))
        prompt = (
            "Create a compact but complete hidden context summary of the conversation below. "
            "Preserve requirements, decisions and rationale, changed files, exact identifiers, "
            "tool outcomes, errors, attempted fixes, validation results, and unfinished work. "
            "Do not invent facts. Organize it for another model to continue the work without "
            "seeing the omitted messages.\n\n" + transcript
        )
        result = local_models.for_one_request(client).chat(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            tools=None,
            options={"temperature": 0.0},
        )
        return reasoning.answer_of(str(result.get("content") or "")) or None

    def set_effort(self, level: str) -> dict:
        from .engine import EFFORT_LEVELS

        level = (level or "").strip().lower()
        if level not in EFFORT_LEVELS:
            return {"error": f"effort must be one of {', '.join(EFFORT_LEVELS)}"}
        self.agent.state.update(effort=level)
        try:
            self._refresh_shared_prompts()
        except Exception:
            _log.warning("failed to refresh prompt after effort switch", exc_info=True)
        self.config["effort"] = level
        save_error = self._persist_command_config()
        if save_error:
            return {"error": save_error}
        return {"ok": True, "effort": level}

    def list_sessions_compat(self) -> dict:
        """Chats reshaped the way Collama-compat clients expect."""
        return {
            "sessions": [
                {
                    "id": c["id"],
                    "title": c["title"],
                    "createdAt": int(c.get("updated_at") or 0),
                    "messages": int(c.get("turns") or 0),
                    **({"project": c["project"]} if c.get("project") is not None else {}),
                }
                for c in self.list_chats()
            ]
        }

    # GitHub proxy — lets the web UI browse/edit GitHub with the host's token.
    def _github_ctx(self):
        """Duck-typed ToolContext for cagentic.github._request: needs
        .github_token and .insecure_ssl. Falls back to config github.token."""
        import types

        state = self.engine.state
        raw_github = self.config.get("github")
        github = raw_github if isinstance(raw_github, dict) else {}
        token = state.github_token or github.get("token")
        return types.SimpleNamespace(
            github_token=token,
            insecure_ssl=bool(getattr(state, "insecure_ssl", False)),
            default_repository=getattr(state, "default_repository", None),
        )

    def github_user(self) -> dict:
        from .github import _request

        status, body = _request("GET", "/user", self._github_ctx())
        if status != 200 or not isinstance(body, dict):
            return {"error": f"github user lookup failed (HTTP {status})"}
        return {
            "user": {
                "login": body.get("login") or "",
                "name": body.get("name"),
                "avatar": body.get("avatar_url"),
            }
        }

    def github_repos(self) -> dict:
        from .github import _request

        status, body = _request(
            "GET",
            "/user/repos",
            self._github_ctx(),
            params={"sort": "updated", "per_page": 100, "type": "all"},
        )
        if status != 200 or not isinstance(body, list):
            return {"error": f"github repo listing failed (HTTP {status})"}
        return {
            "repos": [
                {
                    "name": r.get("full_name") or "",
                    "private": bool(r.get("private")),
                    "language": r.get("language"),
                    "url": r.get("html_url"),
                }
                for r in body
                if isinstance(r, dict)
            ]
        }

    def github_file_get(self, repo: str, path: str, ref: str | None = None) -> dict:
        import base64
        from urllib.parse import quote

        from .github import _request

        repo = repo or self.engine.state.default_repository or ""
        if not repo or not path:
            return {"error": "repo and path are required"}
        url_path = f"/repos/{repo}/contents/{quote(path)}"
        params = {"ref": ref} if ref else None
        status, body = _request("GET", url_path, self._github_ctx(), params=params)
        if status != 200 or not isinstance(body, dict):
            return {"error": f"github file read failed (HTTP {status})"}
        try:
            content = base64.b64decode(body.get("content") or "").decode("utf-8", errors="replace")
        except Exception:
            content = ""
        return {"content": content, "sha": body.get("sha") or ""}

    def github_file_put(self, data: dict) -> dict:
        import base64
        from urllib.parse import quote

        from .github import _request

        repo = str(data.get("repo") or self.engine.state.default_repository or "")
        path = str(data.get("path") or "")
        if not repo or not path:
            return {"error": "repo and path are required"}
        payload = {
            "message": str(data.get("message") or f"Update {path}"),
            "content": base64.b64encode(str(data.get("content") or "").encode("utf-8")).decode(
                "ascii"
            ),
        }
        if data.get("sha"):
            payload["sha"] = str(data["sha"])
        if data.get("branch"):
            payload["branch"] = str(data["branch"])
        url_path = f"/repos/{repo}/contents/{quote(path)}"
        status, body = _request("PUT", url_path, self._github_ctx(), json=payload)
        if status not in (200, 201):
            return {"error": f"github file write failed (HTTP {status})"}
        return {"ok": True}

    # -- a chat turn --------------------------------------------------------

    def edit_and_resend(
        self,
        index: int,
        message: str,
        emit,
        message_id: str = "",
        chat: _Chat | None = None,
    ) -> None:
        """Truncate history after the user message named by *message_id* (or, for a client
        without ids, the *index*-th one), replace its text with *message*, and re-run the turn
        from that point. A caller that names the *chat* holds its lock."""
        # Like delete_message and the other history-mutators, interrupt any
        # in-flight turn first so it can't keep appending into the history we
        # are about to rewrite.
        if chat is None:
            chat = self._interrupt_turn()
            if chat is None:
                emit("error", {"text": STILL_WORKING, "refused": True})
                return
        engine = chat.engine
        with self._freed_if_it_fails(chat):
            self._catch_up(chat)
            target = _find_user_message(engine.messages, index, message_id)
        if target is None:
            chat.lock.release()
            emit("error", {"text": NOT_IN_CHAT, "refused": True})
            return
        # Truncate to before the target user message so submit_message adds it fresh
        before = engine.messages
        engine.messages = before[:target]
        self._reply_in(chat, message, emit, replaces=(before, target))

    def show_version(self, message_id: str, version: int, chat: _Chat | None = None) -> dict:
        """Go back to an earlier version of a message, or forward again, with all that followed."""
        chat = self._interrupt_turn(chat)
        if chat is None:
            return {"error": STILL_WORKING}
        try:
            self._catch_up(chat)
            messages = chat.engine.messages
            target = _find_user_message(messages, -1, message_id) if message_id else None
            chosen = None if target is None else versions.show(messages, target, version)
            if chosen is None:
                return {"error": NOT_IN_CHAT}
            chat.engine.messages = chosen
            # To look at another one is not to write in the chat.
            self._save_current(chat, touch=False)
            return self.current_chat(chat)
        finally:
            chat.lock.release()

    def delete_message(self, index: int, message_id: str = "", chat: _Chat | None = None) -> dict:
        """Delete a user message (see _find_user_message) and everything after it."""
        chat = self._interrupt_turn(chat)
        if chat is None:
            return {"error": STILL_WORKING}
        try:
            self._catch_up(chat)
            target = _find_user_message(chat.engine.messages, index, message_id)
            if target is None:
                return {"error": NOT_IN_CHAT}
            # Truncate everything from this user message onward
            gone = [m for part in versions.every(chat.engine.messages[target:]) for m in part]
            self._end_beside(background.started_in(gone))
            chat.engine.messages = chat_before(chat.engine.messages, target)
            self._save_current(chat)
            return self.current_chat(chat)
        finally:
            chat.lock.release()

    def run_turn(
        self,
        message: str,
        emit,
        chat: _Chat | None = None,
        panels: bool | None = None,
        spoken: bool = False,
    ) -> None:
        """One message and its reply. A caller that names the *chat* holds its lock."""
        if chat is None:
            chat = self._claim(self._open)
            if chat is None:
                emit("error", {"text": STILL_WORKING, "refused": True})
                return
        with self._freed_if_it_fails(chat):
            self._catch_up(chat)
        chat.spoken = spoken
        self._reply_in(chat, message, emit, panels)

    @staticmethod
    @contextlib.contextmanager
    def _freed_if_it_fails(chat: _Chat) -> Iterator[None]:
        """What comes before a turn, with the chat's lock taken. Kept by a failure there, the lock
        would have every later message refused as "still working" until the app is restarted."""
        try:
            yield
        except BaseException:
            chat.lock.release()
            raise

    def _reply_in(
        self,
        chat: _Chat,
        message: str,
        emit,
        panels: bool | None = None,
        replaces: tuple[list[dict], int] | None = None,
    ) -> None:
        """A turn of a chat, for a caller that holds its lock; it is released here.

        *replaces* is the chat before an edit, and where in it the edited message was.
        """
        try:
            self._begin_reply(emit, chat)
            # Until an edit has the first step of a new answer, the chat as it was is the one to keep.
            self._answer(chat, message, emit, lambda: self._save_step(chat, replaces), panels)
        finally:
            try:
                self._end_reply(chat)
                kept: dict | None = None  # what the page has to draw for the other versions
                if replaces and (new := chat.engine.settle_edit(*replaces)):
                    places = versions.places(new, _display_user_content)
                    kept = {"id": new["_id"], "versions": places}
                if replaces and not kept and isinstance(emit, Reply):
                    emit.outcome = {"undone": True}
                self._save_after_turn(lambda: self._save_current(chat), emit)
                if kept:
                    emit("versions", kept)
            except Exception:
                # The lock is given back whatever happens: without that, every message was refused
                # as "still working on the previous message" until the app was started again.
                _log.warning("failed to finish a turn", exc_info=True)
            chat.spoken = False
            chat.lock.release()
            self._let_go(chat)
            self.model_memory.reply_over()

    def _in_memory(self, spec: str) -> tuple[dict, bool | None]:
        """What the model menu says about a local model ({} when it isn't in memory), and whether
        its engine tells at all: None while it is only slow to say."""
        big = local_models.is_big(spec)
        status = {} if big else self.model_memory.status()
        rows = self.big_memory.rows() if big else status["models"]
        key = self._model_id(spec)
        row = next(
            (r for r in rows if key in map(self._model_id, (r["name"], *r.get("also", ())))), {}
        )
        if big or status["ollama"] != "slow":
            return row, True
        return row, False if self.model_memory.never_says() else None

    def _bring_in_model(self, engine, emit, call: hang_up.Call) -> int:
        """Have this turn's local model in memory before anything is asked of it. Returns the
        milliseconds that loading it took.

        Asked while it isn't, its engine loads it first and says nothing until that is done:
        minutes for a model bigger than the graphics card. Until Dec 2026 the page said "Thinking"
        all that time, and a model that can't be loaded was tried twice, for the chat's name and
        for the reply. So it is loaded the way the Load button does it: once, where the model menu
        shows it and can cancel it, and with the reason when it fails. The page is told with
        `model` events. Raises _NoReply when no answer will come.
        """
        spec = waiting = began = ""
        since = 0.0
        told: dict[str, Any] = {}

        def tell(state: str, waits_for: str = "", size: int = 0) -> None:
            nonlocal told
            name = self._called(spec)
            now: dict[str, Any] = {"state": state, "waits_for": waits_for, "model": spec}
            now["name"] = name
            now["size"] = size or (told.get("size", 0) if told.get("model") == spec else 0)
            if now != told:
                told = now
                emit("model", dict(now))

        # A routine asks without a chat, and keeps the model it began with.
        chat = next((c for c in self._all_chats() if c.engine is engine), None)
        if chat is not None:
            chat.waiting = True
        pushed_out = False
        try:
            while not call.ended:
                if chat is not None:
                    # Somebody tired of waiting picks another model, and wants the answer from
                    # that. Under the lock, or it could be the one with the client of the other.
                    with self._model_lock:
                        self._use_chosen_model(chat)
                chosen = self._spec_of(engine)
                if chosen != spec:
                    # Also one that the choice before this had begun: nobody waits for it any
                    # more, and the new model would stand in line behind it.
                    if began or waiting:
                        self._stop_loading(spec, chat)
                    spec, waiting, began = chosen, "", ""
                    if not spec:
                        raise _NoReply(NO_MODEL)
                    if not self._runs_here(engine):
                        break
                    if not isinstance(call, hang_up.Errand):
                        self._go_first(spec)
                    if chat is not None and hasattr(engine.client, "expect_pictures"):
                        engine.client.expect_pictures(engine.model, engine.has_pictures())
                    if self._memory_of(spec).turn_of(_parse_model(spec)[1]):
                        waiting = spec  # already on its way, and a Cancel from here on counts
                row, known = self._in_memory(spec)
                state = row.get("state", "")
                if state == "loaded" and (waiting or not row.get("reload")):
                    break
                if waiting and state == "unloading" and row["waits_for"] == "reply":
                    break  # Unload, pressed just as it was in: it goes after this answer
                if known is False and not row:
                    break  # a server that doesn't say what is loaded: just ask the model
                if waiting and state == "error":
                    raise _NoReply(row["error"], row["code"])
                if waiting and known and not row:
                    if call.ended:
                        break  # by the person's own Stop, which is no failure to tell in red
                    if self._memory_of(spec).was_cancelled(_parse_model(spec)[1]):
                        name = self._called(spec)
                        raise _NoReply(f"Loading {name} was cancelled, so there is no answer.")
                    if pushed_out:
                        break  # its engine keeps a model for as long as it answers, so just ask
                    # Another program's model needed the room, and took it between two looks.
                    pushed_out, waiting = True, ""
                if state == "loading":
                    waiting = spec
                    tell("loading", row.get("waits_for") or "", row.get("file_size") or 0)
                elif not waiting and (known or row):
                    waiting = began = spec
                    self._memory_of(spec).load(_parse_model(spec)[1])
                    since = since or time.monotonic()
                    continue
                elif known is None and self.model_memory.is_silent():
                    tell("loading", "silent")
                since = since or time.monotonic()
                if known is not None:
                    call.wait(1.0 if local_models.is_big(spec) else 0.25)
                # Else that took a second already, and the answer may come any moment. One that
                # always came during the pause was never heard, and the message waited for ever.
        finally:
            if chat is not None:
                chat.waiting = False
            if call.ended and began:
                self._stop_loading(began, chat)
        if call.ended:
            return 0
        if began and not local_models.is_big(spec):
            engine.client.use_briefly(engine.model)  # also when a Stop comes before the reply
        if told:
            tell("ready")
        return int((time.monotonic() - since) * 1000) if since else 0

    def _ahead_of(self, chat: _Chat) -> _Chat | None:
        """The chat whose reply comes first: it is being written by another model on this
        computer, and that one would have to make room for this chat's.

        Ollama frees a model as soon as nobody asks it anything, and a reply that uses tools leaves
        it free between two steps. So two such replies at once pushed each other's model out with
        every step, a minute of loading each time. When both models are in memory nobody waits.
        The same goes for one model with two context lengths, after a change in Tuning.
        """
        engine = chat.engine
        mine = self._spec_of(engine)
        if not self._runs_here(engine):
            return None
        # A picture needs the graphics card for itself, whichever model asked for it.
        if drawing := next((c for c in self._all_chats() if c.drawing and c is not chat), None):
            return drawing
        for other in sorted(self._all_chats(), key=lambda c: c.place):
            theirs = self._spec_of(other.engine)
            if not 0 < other.place < chat.place or other.rests or not self._runs_here(other.engine):
                continue
            if self._model_id(theirs) in self._ids(mine):
                if self._loaded_with(engine) != self._loaded_with(other.engine):
                    return other
            elif not all(
                known is False or row.get("state") == "loaded"
                for row, known in map(self._in_memory, (mine, theirs))
            ):
                return other
        return None

    @staticmethod
    def _loaded_with(engine) -> dict[str, Any]:
        """The memory settings that *engine* has its model loaded with."""
        from .ollama_client import OllamaClient

        if not isinstance(engine.client, OllamaClient):
            return {}
        pictures = not engine.client.pictures_on_demand or engine.has_pictures()
        return {**engine.client.memory_options(engine.model), "pictures": pictures}

    def _wait_in_line(self, chat: _Chat, call: hang_up.Call) -> bool:
        """Wait until no reply comes before the one in *chat*. Returns whether there was any."""
        waited = False
        try:
            while not call.ended:
                before = self._spec_of(chat.engine)
                with self._model_lock:  # as in `_bring_in_model`: one that needs no waiting, maybe
                    self._use_chosen_model(chat)
                if before != self._spec_of(chat.engine):
                    self._stop_loading(
                        before, chat
                    )  # begun as somebody typed, and it waits as well
                ahead = self._ahead_of(chat)
                if ahead is None:
                    break
                if not waited:
                    waited = chat.waiting = True
                    chat.held_up = time.monotonic()
                if ahead is not chat.behind:
                    self._tell_whose_turn(chat, ahead)
                call.wait(0.5)
        finally:
            if waited:
                chat.waiting = False
                self._tell_whose_turn(chat, None)
        return waited

    def _line_up(self, chat: _Chat) -> None:
        """*chat*'s model is asked something. On this computer a model answers one request after
        the other, so a second chat hears nothing for as long as the first one's answer takes."""
        if self._runs_here(chat.engine):
            with self._line_lock:
                chat.held_up, chat.free = time.monotonic(), 0.0
                self._line = [c for c in self._line if c is not chat] + [chat]
                self._tell_the_line()

    def _step_out(self, chat: _Chat) -> None:
        """The model has answered."""
        with self._line_lock:
            if chat in self._line:
                self._line.remove(chat)
                chat.behind, chat.free = None, time.monotonic()
                self._tell_the_line()

    def _tell_the_line(self) -> None:
        first: dict[str, _Chat] = {}
        for chat in self._line:
            # Two names of one file are one model in memory, with one line of requests.
            ahead = first.setdefault(min(self._ids(self._spec_of(chat.engine))), chat)
            now = ahead if ahead is not chat else None
            if now is not chat.behind:
                self._tell_whose_turn(chat, now)

    def _tell_whose_turn(self, chat: _Chat, ahead: _Chat | None) -> None:
        """*chat* waits for the reply in *ahead*, or not any longer. Its page is told."""
        chat.behind = ahead
        spec = self._spec_of(chat.engine)
        told: dict[str, Any] = {"model": spec, "name": self._called(spec), "size": 0}
        if ahead is None:
            told.update(state="ready", waits_for="")
            # That time isn't the reply's, as little as the time it waits for the person.
            chat.engine.executor.waited += time.monotonic() - chat.held_up
        else:
            told.update(state="queued", waits_for="reply", chat=ahead.id)
            told["title"] = _shown_title(ahead.session)
        emit = chat.emit
        if emit is not None:
            emit("model", told)

    @staticmethod
    def _runs_here(engine) -> bool:
        """Is this engine's model one that has to be in this computer's (or its server's) memory?"""
        from .magnitude_client import MagnitudeClient
        from .ollama_client import OllamaClient

        if isinstance(engine.client, OllamaClient):
            return not re.search(r"[:-]cloud$", engine.model)
        return isinstance(engine.client, MagnitudeClient)

    def _memory_of(self, spec: str) -> Any:
        return self.big_memory if local_models.is_big(spec) else self.model_memory

    def _stop_loading(self, spec: str, chat: _Chat | None) -> None:
        """*chat* has no use any more for a model that is on its way in, maybe another one has."""
        try:
            memory, name = self._memory_of(spec), _parse_model(spec)[1]
            if memory.turn_of(name) is not None and not self._at_work(spec, but=chat):
                memory.unload(name)
        except Exception:
            _log.warning("could not stop loading %s", spec, exc_info=True)

    def _answer(
        self,
        chat: _Chat,
        message: str,
        emit,
        save: Callable[[], None],
        panels: bool | None = None,
    ) -> None:
        """One message and its reply, the same whichever way it was sent.

        However this ends, the engine leaves the message and what was written of the reply in the
        chat. *save* stores the chat as it stands: when the message is in it, and before each step
        of the reply.
        """
        engine = chat.engine
        if isinstance(emit, Reply):
            emit.begin(_last_asked(engine.messages))
        record = _ReplyRecord(engine)
        is_first = self._is_first_message(engine.messages)
        with self._stoppable(engine, emit) as call:

            def get_ready() -> int:
                """The message is in the chat. What there is to do before its model is asked."""
                words = self._list_chat(chat, emit, save)
                self._wait_in_line(chat, call)
                loading = self._bring_in_model(engine, emit, call)
                if not call.ended and self._fit_to_model(engine):
                    engine.system_suffix = self._chat_suffix(chat, panels)
                    engine.refresh_system_prompt()
                if words and not call.ended:
                    self._line_up(chat)
                    self._name_chat(chat, words, emit, call, save)
                elif not words:
                    self._still_unnamed(chat)
                return loading

            engine.get_ready = get_ready
            place = 0  # in the line, when the model was last asked
            try:
                self._follow_settings_file()
                # Refresh the user's live goals/calendar context before every turn.
                self._rebuild_suffix(chat)
                with self._chat_settings_applied(chat, panels=panels):
                    # Nobody wants to sit in silence while a model thinks, so it doesn't.
                    how: dict[str, Any] = {"think": False} if chat.spoken else {}
                    asked_of_it = f"{message}\n\n{voice.SPOKEN}" if chat.spoken else message
                    for ev in engine.submit_message(asked_of_it, display_prompt=message, **how):
                        record.note(ev.kind, ev.data)
                        # With "user" the message has joined the chat, unless a hook refused it.
                        asked = ev.kind == "user" and "id" in ev.data
                        if ev.kind == "context" or (asked and not is_first):
                            save()
                        emit(ev.kind, ev.data)
                        if ev.kind == "context":  # the model is asked next
                            waited = place and self._wait_in_line(chat, call)
                            if waited or chat.drew or place not in (0, chat.place):
                                chat.drew = False
                                # Another chat's model can have pushed this one out meanwhile. If
                                # it can't be loaded again, the request says why.
                                with contextlib.suppress(_NoReply):
                                    loading = self._bring_in_model(engine, emit, call)
                                    engine.executor.waited += loading / 1000
                            place, chat.asked = chat.place, True
                            self._line_up(chat)
                        elif ev.kind not in _WHILE_ASKED:
                            self._step_out(chat)
                    self._wait_for_name(chat, call)
            except Exception as e:
                # The emit callback may discard this (a headless caller, a test
                # stub), so log the traceback too. Flattening every failure into
                # an "error" event once hid a broken submit_message call signature
                # behind a test that failed on a missing chat title instead.
                _log.warning("gateway turn failed", exc_info=True)
                emit("error", {"text": f"{type(e).__name__}: {e}", "code": "other"})
            finally:
                engine.get_ready = None
                naming, chat.naming = chat.naming, None
                ending = (engine.messages[-1].get("ending") if engine.messages else None) or {}
                if call.ended or ending.get("how") in ("stopped", "failed"):
                    if naming is not None:
                        naming.call.hang_up()
                else:
                    self._name_later(chat, naming if naming and naming.is_alive() else None)
                record.close()
                self._step_out(chat)
                if call.ended:  # Stop is for everything the model does
                    self._stop_learning()
                    ending = engine.messages[-1].get("ending") if engine.messages else None
                    if ending and isinstance(emit, Reply):
                        # The window it was pressed in knows, the others are told.
                        emit.outcome["ending"] = ending

    def validate_session_turn(self, session_id: str, project) -> tuple[dict, int]:
        chat = self._find_chat(session_id, needed=True)
        if chat is None:
            return {"error": f"session {session_id!r} does not exist"}, 400
        try:
            requested = self.validate_project(project)
        except WorkspaceError as exc:
            return {"error": str(exc)}, exc.status
        if chat.session.get("project") != requested:
            return {"error": "project does not match the session's pinned project"}, 409
        if chat.lock.locked():
            return {"error": "session is busy"}, 409
        return {"ok": True}, 200

    def run_session_turn(
        self, session_id: str, message: str, emit, panels: bool | None = None
    ) -> None:
        """A turn of the chat with that id, open or not, for a client that says where."""
        chat, why = self._chat_for(session_id)
        if chat is None:
            emit("error", {"text": why, "refused": True})
            return
        self.run_turn(message, emit, chat, panels)

    def _chat_for(self, session_id: str) -> tuple[_Chat | None, str]:
        """That chat with its lock taken for a new message, or why it can't have one."""
        try:
            found = self._find_chat(session_id, needed=True)
        except WorkspaceError as exc:
            return None, f"This chat's folder can't be used: {exc}."
        if found is None:
            return None, _CHAT_GONE
        if not found.spec:
            return None, NO_MODEL
        chat = self._claim(found)
        if chat is None:
            return None, STILL_WORKING
        if chat.missing_folder:  # the page had opened it all the same
            try:
                with self._freed_if_it_fails(chat):
                    self._activate_session_project(chat, needed=True)
            except WorkspaceError as exc:
                return None, f"This chat's folder can't be used: {exc}."
        return chat, ""

    # -- slash command handler for web UI -----------------------------------

    def handle_cmd(self, cmd: str, arg1: str = "", arg2: str = "") -> dict:
        """Run a web slash command without letting one failure drop the API connection."""
        try:
            return self._handle_cmd(cmd, arg1, arg2)
        except Exception as exc:
            _log.warning("gateway slash command failed: /%s", cmd, exc_info=True)
            return {"ok": False, "text": f"command failed: {type(exc).__name__}: {exc}"}

    def _model_command(self, typed: str | None) -> dict:
        """`/models` (None) and `/model <number or words>`, about the models of the menu.

        They had a list of their own: only the current provider's, with models that can't chat.
        """
        from .model_choice import Model, find

        groups = self.model_catalog()["groups"]
        rows = [Model(m["spec"], m["name"], m["owner"]) for g in groups for m in g["models"]]
        if typed == "":
            chosen = self._called(self._model_spec) if self._model_spec else "no model yet"
            return {"ok": True, "text": f"This chat is with {chosen}."}

        def lines(shown: list[Model]) -> list[str]:
            return [
                f"  {rows.index(m) + 1}. {m.name}" + ("  (selected)" if m.spec == current else "")
                for m in shown
            ]

        current = self._as_listed(self._model_spec)
        if typed is None:
            text = "\n".join(["Models you can use:", *lines(rows)]) if rows else "No models yet."
            return {"ok": True, "text": text, "models": [m.spec for m in rows]}
        number = typed.removeprefix("#")
        if number.isdecimal():
            found = rows[int(number) - 1 : int(number)] if int(number) else []
            if not found:
                return {"ok": False, "text": f"There is no model {number}. /models lists them."}
        else:
            found = find(typed, rows)
        if len(found) > 1:
            some = [*lines(found[:8]), *([f"  and {len(found) - 8} more"] if found[8:] else [])]
            text = "\n".join([f"{len(found)} models fit that. Type more of the name:", *some])
            return {"ok": False, "text": text, "models": [m.spec for m in found]}
        spec = found[0].spec if found else typed
        if not found and not _sent_to(spec) and not self._why_not(spec):
            # Its engine is off, so nobody can say. The list is what it had last.
            return {"ok": False, "text": f"No model here is called {typed}. /models lists them."}
        result = self.set_model(spec)
        if "error" in result:
            return {"ok": False, "text": result["error"]}
        name = self._called(result["model"])
        return {"ok": True, "text": f"{name} answers from here on.", "model": result["model"]}

    def _handle_cmd(self, cmd: str, arg1: str = "", arg2: str = "") -> dict:
        """Execute a slash command from the web UI and return a result dict.

        GATEWAY_COMMANDS is the authoritative help/completion inventory. The
        subset is deliberate: controls already cover save/delete/edit, while
        interactive terminal commands do not have safe web equivalents.
        """
        from . import config as _cfg
        from .tools import _all_tools

        cmd = cmd.lstrip("/").lower()
        arg1 = arg1.strip()
        arg2 = arg2.strip()
        full_arg = command_utils.full_argument(arg1, arg2)
        agent = self.agent
        cfg = self.config
        canonical_cmd = "help" if cmd == "?" else cmd
        if canonical_cmd in GATEWAY_COMMAND_NAMES:
            if not _GATEWAY_ARGUMENTS[canonical_cmd] and full_arg:
                return {"ok": False, "text": _gateway_usage(canonical_cmd)}
            if canonical_cmd in {"effort", "plan", "stream", "yolo"} and arg2:
                return {"ok": False, "text": _gateway_usage(canonical_cmd)}

        if cmd in ("help", "?"):
            text = _gateway_help_text(self.list_commands())
            own = command_summaries(self.engine.state.workspace)
            if taken := [f"/{name}" for name in own if name in GATEWAY_COMMAND_NAMES]:
                text += (
                    f"\n\nNot available: {', '.join(taken)} from this folder, because Cagentic has a "
                    "command of that name. Rename the file."
                )
            return {"ok": True, "text": text}

        if cmd == "new":
            chat = self._begin_chat()
            if full_arg:
                chat.session["title"] = full_arg
            cur = self.current_chat(self._show(chat))
            return {"ok": True, "text": "new chat started", "current": cur}

        if cmd == "clear":
            stopped = self._interrupt_turn()
            if stopped is None:
                return {
                    "ok": False,
                    "text": STILL_WORKING,
                }
            chat = stopped
            try:
                self._end_beside(background.started_for(chat.id))
                chat.engine.reset()
                self._save_current(chat, allow_empty=True)
                return {
                    "ok": True,
                    "text": "chat cleared",
                    "current": self.current_chat(chat),
                }
            finally:
                chat.lock.release()

        if cmd in ("model", "models"):
            return self._model_command(full_arg if cmd == "model" else None)

        if cmd == "diag":
            groups = (
                agent.state.tool_groups if agent.state.tool_groups is not None else DEFAULT_GROUPS
            )
            from . import diagnostics

            # Whoever is sent this has to know which Cagentic it is, and what it has noticed itself.
            lines = [f"version:   {diagnostics.about()}"]
            for trouble in (_config.file_problem(), storage.problem()):
                if trouble:
                    lines.append(f"problem:   {trouble}")
            lines.append(f"model:     {self._model_spec or 'none'}")
            lines.append(f"name:     {agent.state.user_name or '(not set)'}")
            lines.append(f"workspace: {self.engine.state.workspace}")
            files = ", ".join(self.engine.instruction_labels())
            lines.append(f"instructions: {files or 'no AGENTS.md or CLAUDE.md here'}")
            lines.append(
                f"tools:    {'native' if self.engine.state.tools_enabled else 'text-protocol fallback'}"
            )
            lines.append(f"groups:   {', '.join(sorted(groups))}")
            lines.append(f"stream:   {'on' if self.engine.stream else 'off'}")
            from .ollama_client import OllamaClient

            if isinstance(self.engine.client, OllamaClient):
                try:
                    status = self.engine.client.model_vram_status(self.engine.model)
                    if status is None:
                        lines.append("vram:     model not currently loaded")
                    elif status["fully_gpu"]:
                        lines.append(
                            f"vram:     {status['size_vram'] / (1024**3):.1f} GB · fully on GPU ✓"
                        )
                    else:
                        size_gb = status["size"] / (1024**3)
                        cpu_gb = status["cpu_bytes"] / (1024**3)
                        pct = status["cpu_percent"]
                        lines.append(
                            f"vram:     {cpu_gb:.1f}/{size_gb:.1f} GB on CPU "
                            f"({pct:.0f}% offloaded — slow)"
                        )
                except Exception:
                    _log.warning("could not read VRAM status", exc_info=True)
                    lines.append("vram:     (not available)")
            else:
                lines.append(f"provider: {_parse_model(self._model_spec)[0]}")
            mcp_servers = list(mcp_config.servers_in(cfg))
            lines.append(
                f"mcp:      {len(mcp_servers)} configured ({', '.join(mcp_servers) or 'none'})"
            )
            return {"ok": True, "text": "\n".join(lines)}

        if cmd == "tools":
            mode = "native" if self.engine.state.tools_enabled else "text-protocol fallback"
            known = set(_all_tools())
            active = active_groups(agent.state.tool_groups)
            from .engine import _PANEL_TOOLS

            # A tool the engine withholds is not active, whatever the groups say —
            # listing it here would promise the model an ability it does not have.
            withheld = set() if self.panels_enabled else set(_PANEL_TOOLS)
            active_names = {
                name
                for group in active
                for name in TOOL_GROUPS.get(group, ())
                if name in known and name not in withheld
            }
            lines = [f"{len(active_names)} of {len(known)} tools active ({mode}):"]
            for group in sorted(active):
                names = sorted(
                    name
                    for name in TOOL_GROUPS.get(group, ())
                    if name in known and name not in withheld
                )
                if names:
                    lines.append(f"  [{group}] {', '.join(names)}")
            return {"ok": True, "text": "\n".join(lines)}

        if cmd == "groups":
            active = (
                agent.state.tool_groups if agent.state.tool_groups is not None else DEFAULT_GROUPS
            )
            if not arg1:
                lines = ["tool groups (✓ = sent to the model):"]
                for g, names in sorted(TOOL_GROUPS.items()):
                    on = self.panels_enabled if g == "widgets" else g in active
                    lines.append(f"  {'✓' if on else '✗'} {g} ({len(names)} tools)")
                return {"ok": True, "text": "\n".join(lines)}
            action = arg1.lower()
            group = arg2.lower()
            if action in ("enable", "disable") and group:
                if self._update_tool_groups({group: action == "enable"}):
                    return {"ok": False, "text": f"unknown tool group '{arg2}'"}
                save_error = self._persist_command_config()
                if save_error:
                    return {"ok": False, "text": save_error}
                count = len(agent.state.tool_groups or ())
                return {"ok": True, "text": f"{action}d '{group}' — {count} group(s) active"}
            return {
                "ok": False,
                "text": "usage: /groups  |  /groups enable <name>  |  /groups disable <name>",
            }

        if cmd == "yolo":
            enabled = command_utils.switch_value(arg1, agent.state.yolo)
            if enabled is None:
                return {"ok": False, "text": "usage: /yolo [on|off]"}
            self._act_without_asking(enabled)
            if enabled:
                reach = (
                    "" if self._commands_confined() else " Commands can change any of your files."
                )
                return {
                    "ok": True,
                    "text": "Cagentic changes files and runs commands without asking in "
                    f"{in_words(self._default_workspace)}, until you quit it or type /yolo off."
                    f"{reach}",
                }
            if save_error := self._persist_command_config():
                return {"ok": False, "text": save_error}
            return {"ok": True, "text": "Cagentic asks before it changes files or runs commands."}

        if cmd == "effort":
            if not arg1:
                return {
                    "ok": True,
                    "text": f"effort: {getattr(agent.state, 'effort', 'medium')}",
                }
            res = self.set_effort(arg1)
            if res.get("error"):
                return {"ok": False, "text": res["error"]}
            return {"ok": True, "text": f"effort: {res['effort']}"}

        if cmd == "plan":
            enabled = command_utils.switch_value(arg1, self.engine.state.plan_mode)
            if enabled is None:
                return {"ok": False, "text": "usage: /plan [on|off]"}
            # In every chat, and in those that come. A model that plans does it in its own chat.
            for state in (*(c.engine.state for c in self._all_chats()), *self._left.values()):
                state.update(plan_mode=enabled)
            agent.state.update(plan_mode=enabled)
            self._refresh_shared_prompts()
            return {
                "ok": True,
                "text": f"plan mode: {'ON (read-only)' if enabled else 'OFF'}",
            }

        if cmd == "stream":
            enabled = command_utils.switch_value(arg1, self.engine.stream)
            if enabled is None:
                return {"ok": False, "text": "usage: /stream [on|off]"}
            self._apply_shared_runtime_setting("ollama.stream", enabled)
            _cfg.set_value(cfg, "ollama.stream", self.engine.stream)
            save_error = self._persist_command_config()
            if save_error:
                return {"ok": False, "text": save_error}
            return {
                "ok": True,
                "text": f"streaming: {'on' if self.engine.stream else 'off'} (saved)",
            }

        if cmd == "name":
            if not full_arg:
                return {
                    "ok": True,
                    "text": f"your name: {agent.state.user_name or '(not set)'}",
                }
            self._apply_shared_runtime_setting("user_name", full_arg)
            _cfg.set_value(cfg, "user_name", full_arg)
            save_error = self._persist_command_config()
            if save_error:
                return {"ok": False, "text": save_error}
            return {"ok": True, "text": f"name set to: {full_arg}"}

        if cmd == "host":
            if not full_arg:
                host = getattr(_build_client(cfg, "ollama"), "host", "")
                return {"ok": True, "text": f"ollama host: {host}"}
            problem = self._update_ollama_host(full_arg)
            if problem:
                return {"ok": False, "text": problem}
            save_error = self._persist_command_config()
            if save_error:
                return {"ok": False, "text": save_error}
            return {"ok": True, "text": f"host → {cfg['host']}"}

        if cmd == "token":
            if arg1.lower() in ("off", "cancel", "stop"):
                self.cancel_pairing()
                return {"ok": True, "text": "pairing cancelled."}
            if not self.lan and not self.tailnet.address:
                return {"ok": False, "text": self.tailnet.problem or LAN_PAUSED}
            pairing = self.begin_pairing()
            minutes = max(1, pairing["expires_in"] // 60)
            if pairing["tailscale"]:
                return {
                    "ok": True,
                    "text": (
                        f"pairing code {pairing['code']} — good for {minutes} minute(s).\n"
                        f"On the phone: open {pairing['address']} and enter the code."
                    ),
                }
            return {
                "ok": True,
                "text": (
                    f"pairing code {pairing['code']} — good for {minutes} minute(s).\n"
                    f'On the phone: add a Cagentic gateway, pick "{pairing["name"]}" from the '
                    f"list, and enter the code. If it is not listed, use {pairing['address']}."
                ),
            }

        if cmd == "notes":
            from . import notes as _notes

            if full_arg:
                one = _notes.get(full_arg)
                if one is None:
                    return {
                        "ok": False,
                        "error": f"No note is called '{full_arg}'. /notes lists them.",
                    }
                return {"ok": True, "text": one.body.strip()}
            all_notes = _notes.list_all()
            off = "notes" not in active_groups(agent.state.tool_groups)
            lines = [note.short() for note in all_notes[:40]]
            if len(all_notes) > 40:
                lines.append(f"…and {len(all_notes) - 40} more")
            if not all_notes and not off:
                lines = ["No notes yet. Ask Cagentic to write something down for you."]
            if all_notes:
                lines += ["", f"/notes <name> shows one. They are files in {_notes.notes_dir()}"]
            if off:
                lines.append("Notes are switched off. Settings > Tools switches them on.")
            return {"ok": True, "text": "\n".join(lines)}

        if cmd == "mcp":
            manager = self._mcp()
            if not full_arg:
                if not manager.names() and not mcp_config.servers_in(cfg):
                    return {
                        "ok": True,
                        "text": "No service is connected yet. Settings > Connections does it.",
                    }
                lines = [f"  {one['name']}: {one['said']}" for one in manager.overview()]
                return {"ok": True, "text": "Connected services:\n" + "\n".join(lines)}
            try:
                tools = manager.list_tools(full_arg)
            except Exception as exc:
                return {"ok": False, "text": str(exc)}
            if not tools:
                return {"ok": True, "text": f"{full_arg} has no tools"}
            lines = [f"{full_arg}: {len(tools)} tool(s)"]
            for tool in tools[:40]:
                name = tool.get("name", "?")
                description = " ".join(str(tool.get("description") or "").split())[:140]
                lines.append(f"  {name}" + (f" — {description}" if description else ""))
            return {"ok": True, "text": "\n".join(lines)}

        if cmd == "config":
            # Redact ALL secret-bearing values (github token, provider api_keys,
            # SMTP/email password, MCP env secrets) before exposing the config.
            safe = _cfg.redact_secrets(cfg)
            return {"ok": True, "text": json.dumps(safe, indent=2, ensure_ascii=False)}

        if cmd == "set":
            if not arg1 or not arg2:
                return {"ok": False, "text": "usage: /set <key> <value>"}
            key_error = command_utils.validate_config_key(arg1)
            if key_error:
                return {"ok": False, "text": key_error}
            value = command_utils.parse_config_value(arg2)
            value_error = command_utils.validate_config_value(arg1, value, cfg)
            if value_error:
                return {"ok": False, "text": value_error}
            if arg1 == "tool_groups" and value is not None:
                unknown = sorted(set(value) - set(TOOL_GROUPS))
                if unknown:
                    return {"ok": False, "text": f"unknown tool group(s): {', '.join(unknown)}"}
            if arg1 in ACCESS:
                said = self.update_settings({"_".join(arg1.split(".")[1:]): str(value or "")})
                row = said["providers"][arg1.split(".")[1]]
                problem = said.get("error") or row["problem"]
                return {"ok": not said.get("error"), "text": problem or f"{row['name']}: saved"}
            _cfg.set_value(cfg, arg1, value)
            save_error = self._persist_command_config()
            if save_error:
                return {"ok": False, "text": save_error}
            applied = self._apply_shared_runtime_setting(arg1, value)
            shown = "••••" if _cfg.is_secret_key(arg1) else value
            suffix = " (applied live)" if applied else " (saved for next launch)"
            return {"ok": True, "text": f"set {arg1} = {shown}{suffix}"}

        if cmd == "retry":
            user_indices = _visible_user_indices(self.engine.messages)
            if not user_indices:
                return {"ok": False, "text": "nothing to retry yet"}
            last = self.engine.messages[user_indices[-1]]
            # What the user wrote, not what the model was sent: re-sending the text of an
            # attached file as the message put the whole file in the bubble, and in the chat twice.
            again: dict[str, Any] = {
                "type": "retry",
                "index": len(user_indices) - 1,
                "message": _display_user_content(last),
            }
            if last.get("_id"):
                again["id"] = last["_id"]
            return {"ok": True, "text": "retrying the most recent message", "action": again}

        return {
            "ok": False,
            "text": f"unknown command: /{cmd}. Type /help for available commands.",
        }


# ---------------------------------------------------------------- handler ---


class _TicketHandler(BaseHTTPRequestHandler):
    """Tells the page for the code which address it calls from, as a ticket it can show us.

    Where `tailscale serve` holds our port, every call arrives from 127.0.0.1. This one listens on
    the Tailscale address itself, on a port of its own, and does nothing else.
    """

    timeout = 10

    def log_message(self, *args) -> None:
        pass

    def do_GET(self) -> None:
        gw: Gateway = self.server.gateway  # type: ignore[attr-defined]
        client, origin = str(self.client_address[0]), self.headers.get("Origin") or ""
        pages = {f"http://{name}:{gw.port}" for name in gw.tailnet.names}
        allowed = origin.lower() in pages and tailnet.in_range(client)
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].lower()
        if self.path != "/ticket" or not allowed or host not in gw.tailnet.names:
            self.send_error(403)
            return
        body = json.dumps({"ticket": gw.new_ticket(client)}).encode()
        with contextlib.suppress(OSError):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", origin)
            self.end_headers()
            self.wfile.write(body)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    # An answer goes out in two pieces, head and body. The system kept the second back until the
    # browser had confirmed the first, which it does after 40 ms: that was the time of every answer.
    disable_nagle_algorithm = True

    def log_message(self, *args) -> None:
        pass

    def handle_one_request(self) -> None:
        try:
            super().handle_one_request()
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            # Windows often aborts connections when the browser navigates away
            # or cancels a request.  Silently ignore rather than printing a traceback.
            self.close_connection = True

    # Conservative CSP. The UI is built from inline <script>/<style>, so we
    # keep 'unsafe-inline' for those, but lock everything else down so a
    # successful HTML/JS injection can't exfiltrate to a third-party origin,
    # load plugins, or frame us.
    _CSP = (
        "default-src 'self'; "
        "script-src 'self'; "
        "style-src 'self' 'unsafe-inline'; "
        # blob: is the composer's own preview of an image the user just attached
        # (URL.createObjectURL). Without it every thumbnail was a broken image.
        "img-src 'self' data: blob: https:; "
        "connect-src 'self'; "
        "object-src 'none'; "
        # These two don't fall back to default-src.
        "base-uri 'none'; "
        "form-action 'none'; "
        # Nobody but our own extension, whose side panel shows this page beside a web page.
        "frame-ancestors " + (extension_origin() or "'none'")
    )

    def _gw(self) -> Gateway:
        return self.server.gateway  # type: ignore[attr-defined]

    # The desktop window's page on macOS and Linux: the same policy plus 'unsafe-eval', which
    # pywebview's bridge needs there (see DesktopApp._on_gateway). Only for the page the app opens
    # (?shell=desktop), only when the app turned it on; a browser tab keeps the strict policy.
    _CSP_DESKTOP_EVAL = _CSP.replace("script-src 'self';", "script-src 'self' 'unsafe-eval';")

    def _security_headers(self, csp: str | None = None) -> None:
        self.send_header("Content-Security-Policy", csp or self._CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        # Any website could load the icon or the script, and so find out that Cagentic is running.
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")

    def _host_is_local(self) -> bool:
        """Reject requests whose Host header isn't loopback (anti DNS-rebind)."""
        return self._host_name() in _LOCAL_HOSTS

    def _host_name(self) -> str:
        host = (self.headers.get("Host") or "").strip()
        # Strip an optional :port (and handle bracketed IPv6 literals).
        if host.startswith("["):
            hostname = host[1:].split("]", 1)[0]
        else:
            hostname = host.rsplit(":", 1)[0] if ":" in host else host
        return hostname.lower()

    def _host_is_tailnet(self) -> bool:
        """Whether this computer was called by its Tailscale address or name, while that is on.

        By name and not by listener, so that `tailscale serve`, which adds https and calls us on
        127.0.0.1, works too.
        """
        return self._host_name() in self._gw().tailnet.names

    def _may_come_in(self) -> bool:
        """Whether a request on the Tailscale listener is one of a browser there.

        Whoever calls from there as "localhost" would be taken for the window of the app and be
        handed its key. And a connection that was kept open ends when the switch goes off.
        """
        if not getattr(self.server, "on_tailnet", False):
            return True
        return tailnet.in_range(str(self.client_address[0])) and self._host_is_tailnet()

    def _caller_is_here(self) -> bool:
        """Whether the connection comes from this computer itself."""
        return loopback.is_this_computer(str(self.client_address[0]).removeprefix("::ffff:"))

    def _origin_ok(self) -> bool:
        """If an Origin header is present, its host must be a localhost origin.

        A missing Origin (normal for top-level navigations and same-origin
        GETs) is allowed; the token + Host check still gate /api/*.
        """
        origin = self.headers.get("Origin")
        if not origin:
            return True
        try:
            host = (urlparse(origin).hostname or "").lower()
        except ValueError:
            return False
        # "null", which has no host, is what a sandboxed frame on any website sends. It counted as
        # this computer: such a frame could read which models are here and try pairing codes.
        if self._host_is_tailnet():  # the page a phone has open, and nothing else on this address
            return urlparse(origin).netloc.lower() == (self.headers.get("Host") or "").lower()
        return bool(host) and host in _LOCAL_HOSTS

    def _authorized(self) -> bool:
        """Gate every /api/* request against DNS-rebinding, cross-origin
        (CSRF), and the per-process secret token. Returns True if allowed."""
        # In LAN mode (explicit opt-in) the Host header is the PC's LAN
        # address, so the loopback-Host check can't apply — the secret token
        # below is the gate. Loopback mode keeps the anti-rebinding check.
        if not (self._gw().lan or self._host_is_local() or self._host_is_tailnet()):
            _log.warning("rejected request with non-local Host header")
            return False
        if not self._origin_ok():
            _log.warning("rejected request with cross-origin Origin header")
            return False
        expected = self._gw().token
        # fetch() calls send the token via header; the SSE/EventSource stream
        # (which can't set headers) sends it via ?token= query param.
        supplied = self.headers.get("X-Cagentic-Token")
        if not supplied:
            qs = parse_qs(urlparse(self.path).query)
            vals = qs.get("token")
            supplied = vals[0] if vals else None
        if not supplied:
            _log.warning("rejected /api request with missing/invalid token")
            return False
        if secrets.compare_digest(str(supplied).encode(), str(expected).encode()):
            return True
        # A paired device presents its own token (paired_devices).
        if paired_devices.token_is_paired(str(supplied)):
            return True
        _log.warning("rejected /api request with missing/invalid token")
        return False

    def _from_this_screen(self) -> bool:
        """Whether the page asking is on this computer. A paired phone has a token too, but what
        it asks to open would open here."""
        host = str(self.client_address[0]) if self.client_address else ""
        supplied = self.headers.get("X-Cagentic-Token") or ""
        return host in ("127.0.0.1", "::1") and secrets.compare_digest(
            supplied.encode(), self._gw().token.encode()
        )

    def _deny(self) -> None:
        text = "forbidden"
        if not self.path.startswith("/api/"):  # a person, with the address in a browser
            text = f"Cagentic only opens on the computer it runs on, at {self._gw().url()}"
        self._send(text.encode("utf-8"), "text/plain; charset=utf-8", status=403)

    def _send(
        self,
        body: bytes,
        content_type: str,
        status: int = 200,
        extra_headers: dict[str, str] | None = None,
        csp: str | None = None,
    ) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for name, value in (extra_headers or {}).items():
                self.send_header(name, value)
            self._security_headers(csp)
            self.end_headers()
            self.wfile.write(body)
        except OSError:
            # Client closed mid-response. Includes Windows' ConnectionAbortedError.
            pass

    def _json(self, obj, status: int = 200, extra_headers: dict[str, str] | None = None) -> None:
        self._send(json.dumps(obj).encode("utf-8"), "application/json", status, extra_headers)

    def _send_presence(self) -> None:
        """Answer GET /api/presence — readable by local pages and allowed sites.

        Still refuses a non-loopback Host (DNS rebinding) and any Origin that
        is neither local nor allowed. CORS is granted per origin, echoed back
        exactly, so the answer is never readable by a site that isn't listed.
        """
        gw = self._gw()
        if self._host_is_tailnet() and not self.headers.get("Origin"):
            # Another computer of the person's, which offers this one to their phone. Whoever is in
            # the network can ask, so it hears no more than a name.
            name = gw.advertised_name()
            self._json(
                {"app": "cagentic", "name": name}, extra_headers={"Cache-Control": "no-store"}
            )
            return
        if not gw.lan and not self._host_is_local():
            self._deny()
            return
        origin = (self.headers.get("Origin") or "").strip()
        headers = {"Cache-Control": "no-store", "Vary": "Origin"}
        if origin:
            allowed = self._origin_ok() or origin.lower().rstrip("/") in gw.site_origins
            if not allowed:
                self._deny()
                return
            headers["Access-Control-Allow-Origin"] = origin
        self._json(gw.presence(), extra_headers=headers)

    # Cap on a normal JSON request body. Uploads carry base64 (≈4/3 overhead)
    # plus the JSON envelope, so they get their own, larger ceiling — but both
    # are bounded, because an unbounded read is a trivial memory DoS.
    _MAX_JSON_BODY = 4 * 1024 * 1024
    _MAX_UPLOAD_BODY = MAX_UPLOAD_BYTES * 4 // 3 + 64 * 1024
    # What is still read of a body nobody wants, so that its sender gets the answer.
    _MAX_UNWANTED_BODY = 64 * 1024 * 1024
    # Seconds without a byte until a body counts as cut off.
    _BODY_TIMEOUT = 30

    _begun = False  # an answer to this request is on its way
    _unread = 0  # bytes of this request's body that nobody has read
    _emit: Callable[[str, dict], None] | None = None

    def do_GET(self) -> None:  # noqa: N802
        self._serve(self._get)

    def do_POST(self) -> None:  # noqa: N802
        self._serve(self._post)

    def _serve(self, route: Callable[[], None]) -> None:
        """Carry out one request, and answer it whatever happens.

        An error in a route closed the connection without a word. The page could only say that
        Cagentic wasn't responding, and no log said why.
        """
        self._begun, self._unread, self._emit = False, 0, None
        try:
            self._unread = self._body_length()
            if self._may_come_in():
                route()
            else:
                self._deny()
        except (_ClientGone, ConnectionError):
            self.close_connection = True
        except _Refused as exc:
            code = {"code": exc.code} if exc.code else {}
            self._json({"error": str(exc), **code}, status=exc.status)
        except Exception as exc:
            _log.exception("%s %s failed", self.command, self.path.split("?")[0])
            self._fail(_in_plain_words(exc))
        self._skip_unread()

    def _fail(self, text: str) -> None:
        if not self._begun:
            self._json({"error": text}, status=500)
            return
        self.close_connection = True
        if self._emit is not None:
            with contextlib.suppress(_ClientGone):
                self._emit("error", {"text": text})

    def send_response(self, code: int, message: str | None = None) -> None:
        self._begun = True
        super().send_response(code, message)

    def _body_length(self) -> int:
        said = (self.headers.get("Content-Length") or "0").strip()
        if self.headers.get("Transfer-Encoding") or not re.fullmatch(r"[0-9]{1,15}", said):
            # Where the next request on this connection begins is anyone's guess.
            self.close_connection = True
            raise _Refused(400, UNREADABLE)
        return int(said)

    def _read(self, length: int) -> bytes:
        """The next *length* bytes of the body, or fewer when the sender stops halfway."""
        self.connection.settimeout(self._BODY_TIMEOUT)
        try:
            raw = self.rfile.read(length)
        except TimeoutError:
            raw = b""
        finally:
            self.connection.settimeout(None)
        self._unread -= len(raw)
        if len(raw) < length:
            self.close_connection, self._unread = True, 0
        return raw

    def _skip_unread(self) -> None:
        """Read what a route left of the request.

        Left where it was, it became the beginning of the next request on this connection, and
        that one failed: after opening the pairing code, the next thing the page asked for was
        "an unreadable response". A browser that is cut off while it is still sending doesn't
        see the answer either.
        """
        if self._unread > self._MAX_UNWANTED_BODY:
            self.close_connection = True
            return
        with contextlib.suppress(OSError):
            while self._unread:
                self._read(min(self._unread, 1 << 16))
            return
        self.close_connection = True

    def _body(self, max_bytes: int | None = None) -> dict:
        """The fields of the request. One that can't be read whole is refused: it counted as one
        without any fields, so a message that was cut off opened a new chat."""
        length = self._unread
        if length > (max_bytes or self._MAX_JSON_BODY):
            raise _Refused(413, TOO_LONG)
        raw = self._read(length) if length else b""
        try:
            data = json.loads(raw or b"{}") if len(raw) == length else None
        except ValueError:  # bad JSON, or bytes that aren't UTF-8
            data = None
        if not isinstance(data, dict):
            raise _Refused(400, UNREADABLE)
        return data

    @staticmethod
    def _index(body: dict, of: str = "index") -> int:
        """Which message is meant, for a client that doesn't know its id, or which version."""
        index = body.get(of) or 0
        if not isinstance(index, int):
            raise _Refused(400, UNREADABLE)
        return index

    # Its own name beside any other cookie of this address, which all ports share.
    _DEVICE_COOKIE = "cagentic_device"

    def _device_cookie(self, token: str) -> str:
        # As long as browsers keep one. Lax and not Strict, or opening the address from a message
        # would ask for a code again; the cookie opens the page only, never /api/.
        return f"{self._DEVICE_COOKIE}={token}; Path=/; Max-Age=34560000; HttpOnly; SameSite=Lax"

    def _send_phone_page(self) -> None:
        """The app for a phone that is paired, and where to enter the code for one that isn't.

        The page gets the phone's own key, never the gateway's, so removing the phone in
        Settings shuts out whatever it still has open.
        """
        found = re.search(
            rf"(?:^|;\s*){self._DEVICE_COOKIE}=([\w-]+)", self.headers.get("Cookie") or ""
        )
        token = found.group(1) if found else ""
        headers = {"Cache-Control": "no-store"}
        if paired_devices.token_is_paired(token):
            page = _HTML.replace("{{CAGENTIC_TOKEN}}", token)
            headers["Set-Cookie"] = self._device_cookie(token)  # from today on again
            csp = None
        else:
            page = _PAIR_HTML
            beside = self._gw().tailnet.ticket_address
            csp = self._CSP.replace("connect-src 'self'", f"connect-src 'self' {beside}".rstrip())
        self._send(page.encode("utf-8"), "text/html; charset=utf-8", 200, headers, csp)

    def _get(self) -> None:
        path = self.path.split("?")[0]
        # Static page assets bootstrap the UI (and carry the token to the
        # browser), so they aren't token-gated — but they must still be a
        # same-host request to thwart DNS-rebinding.
        if path in _PAGE or path in _FAVICONS or path in _FONTS:
            phone = self._host_is_tailnet()
            # Called "localhost" from elsewhere, which only network access lets through: that
            # caller is after the key in the page.
            here = self._host_is_local() and self._caller_is_here()
            if not (phone or here) or not self._origin_ok():
                self._deny()
                return
            if path == "/" and phone:
                self._send_phone_page()
            elif path == "/pair.js":
                self._send(_PAIR_JS.encode("utf-8"), "application/javascript; charset=utf-8")
            elif path in _SCRIPTS:
                self._send(_SCRIPTS[path].encode("utf-8"), "application/javascript; charset=utf-8")
            elif path == "/app-icon.png":
                self._send(_app_icon(), "image/png")
            elif path == "/":
                # Inject the per-session token so the page's fetch()/SSE can
                # authenticate. Done at serve time since _HTML is a constant.
                token = self._gw().token
                html = _HTML.replace("{{CAGENTIC_TOKEN}}", token)
                desktop = parse_qs(urlparse(self.path).query).get("shell") == ["desktop"]
                csp = self._CSP_DESKTOP_EVAL if desktop and self._gw().desktop_shell_eval else None
                self._send(html.encode("utf-8"), "text/html; charset=utf-8", csp=csp)
            elif path == "/app.css":
                self._send(_CSS.encode("utf-8"), "text/css; charset=utf-8")
            elif path in _FAVICONS:
                self._send(_FAVICONS[path].encode("utf-8"), "image/svg+xml; charset=utf-8")
            elif path in _FONTS:
                self._send(_FONTS[path], "font/woff2")
            else:
                self._send(_JS.encode("utf-8"), "application/javascript; charset=utf-8")
            return
        # The only /api/* route without the token: it answers "is Cagentic
        # running here?" for the cagentic.vercel.app page and nothing more.
        if path == "/api/presence":
            self._send_presence()
            return
        # Everything under /api/* requires auth.
        if path.startswith("/api/"):
            if not self._authorized():
                self._deny()
                return
        if path == "/api/bootstrap":
            self._json(self._gw().bootstrap(*self._chat_asked_for()))
        elif path == "/api/upload":
            asked = parse_qs(urlparse(self.path).query).get("path") or [""]
            found = self._gw().read_picture(asked[0])
            if found:
                self._send(*found)
            else:
                self._json({"error": "not found"}, status=404)
        elif path == "/api/settings":
            self._json(self._gw().get_settings())
        elif path == "/api/connections":
            self._json(self._gw().connections())
        elif path == "/api/voice":
            self._json(self._gw().voice.status())
        elif path == "/api/tuning":
            self._json(self._gw().tuning_status())
        elif path == "/api/chat/events":
            qs = parse_qs(urlparse(self.path).query)
            chat, name, after = ((qs.get(k) or [""])[0] for k in ("chat", "reply", "after"))
            reply = self._gw().reply_in(chat, name)
            if reply is None:
                raise _Refused(404, REPLY_GONE)
            self._follow(reply, int(after) if re.fullmatch(r"[0-9]{1,9}", after) else 0)
        elif path == "/api/chats/marks":
            self._json({"marks": self._gw().chat_marks()})
        elif path == "/api/context":
            self._json(self._gw().context_status(self._gw().shown_chat(*self._chat_asked_for())))
        elif path == "/api/commands":
            self._json({"commands": self._gw().list_commands()})
        elif path == "/api/devices":
            self._json(self._gw().list_devices())
        elif path == "/api/computers":
            self._json(self._gw().computers())
        elif path == "/api/memory":
            self._json(self._gw().memory_overview())
        elif path == "/api/notices":
            self._json(self._gw().notices())
        elif path == "/api/background":
            wanted = parse_qs(urlparse(self.path).query)
            chat = (wanted.get("chat") or [""])[0]
            self._json(self._gw().beside(chat, looking="looking" in wanted))
        elif path == "/api/planned":
            self._json(self._gw().planned())
        elif path == "/api/export/everything":
            self._json(self._gw().export_everything())
        elif path == "/api/chats/export":
            self._json(self._gw().export_chats())
        elif path == "/api/projects":
            self._json(self._gw().list_projects())
        elif path == "/api/sessions":
            # Collama-compat: the alternate session list shape.
            self._json(self._gw().list_sessions_compat())
        elif path == "/api/workspace/browse":
            qs = parse_qs(urlparse(self.path).query, keep_blank_values=True)
            try:
                self._json(self._gw().browse_workspace((qs.get("path") or [""])[0]))
            except WorkspaceError as exc:
                self._json({"error": str(exc)}, status=exc.status)
        elif path == "/api/models/catalog":
            self._json(self._gw().model_catalog())
        elif path == "/api/models/recommended":
            self._json(self._gw().model_recommendations())
        elif path == "/api/models/installed":
            self._json(self._gw().installed_models())
        elif path == "/api/images":
            self._json(self._gw().image_models())
        elif path == "/api/models/loaded":
            self._json(self._gw().memory_status())
        elif path == "/api/models/pulls":
            self._json({"pulls": self._gw().list_pulls()})
        elif path == "/api/models/library":
            qs = parse_qs(urlparse(self.path).query)
            self._json(self._gw().library_search((qs.get("q") or [""])[0]))
        elif path == "/api/models/hf/search":
            qs = parse_qs(urlparse(self.path).query)
            self._json(self._gw().hub_search((qs.get("q") or [""])[0], (qs.get("sort") or [""])[0]))
        elif path == "/api/models/hf/files":
            qs = parse_qs(urlparse(self.path).query)
            self._json(self._gw().hub_files((qs.get("repo") or [""])[0]))
        elif path == "/api/github/user":
            self._json(self._gw().github_user())
        elif path == "/api/github/repos":
            self._json(self._gw().github_repos())
        elif path == "/api/github/file":
            qs = parse_qs(urlparse(self.path).query)
            ref = (qs.get("ref") or [""])[0] or None
            self._json(
                self._gw().github_file_get(
                    (qs.get("repo") or [""])[0],
                    (qs.get("path") or [""])[0],
                    ref,
                )
            )
        elif path.startswith("/api/"):
            raise _Refused(404, NO_SUCH_ROUTE)
        else:
            self._send(b"There is no such page.", "text/plain; charset=utf-8", status=404)

    def _post_voice(self, what: str, ears_and_mouth: voice.Voice) -> None:
        if what == "hear":
            # The sound as it is. As JSON it was three times as long, ten times a second.
            if self._unread > self._MAX_JSON_BODY:
                raise _Refused(413, TOO_LONG)
            asked = parse_qs(urlparse(self.path).query)
            page, afresh = (asked.get("page") or [""])[0], bool(asked.get("afresh"))
            samples = self._read(self._unread) if self._unread else b""
            self._json(ears_and_mouth.hear(page, samples, afresh))
            return
        b = self._body()
        page = str(b.get("page") or "")
        if what == "say":
            speed = b.get("speed")
            rate, samples = ears_and_mouth.say(
                str(b.get("text") or ""),
                str(b.get("voice") or ""),
                float(speed) if isinstance(speed, (int, float)) else 1.0,
                str(b.get("lang") or ""),
            )
            self._send(samples, "application/octet-stream", extra_headers={"X-Rate": str(rate)})
            return
        if what == "start":
            ears_and_mouth.start(page, b.get("speaks") is not False)
        elif what == "stop":
            ears_and_mouth.stop(page or "-")
        elif what == "download":
            ears_and_mouth.files.start()
        elif what == "cancel":
            ears_and_mouth.files.cancel()
        elif what == "remove":
            ears_and_mouth.remove()
        else:
            raise _Refused(404, NO_SUCH_ROUTE)
        self._json(ears_and_mouth.status())

    def _post(self) -> None:
        path = self.path.split("?")[0]
        # Pairing is the single route that cannot carry the token, because
        # handing the token over is what it exists to do. It stays gated by a
        # six-digit code that is only valid inside a two-minute window the user
        # opened deliberately, by an attempt limit, and by the same cross-origin
        # check as everything else — a page in a browser must not be able to
        # walk codes on the user's behalf.
        if path == "/api/pair/again":
            # Before it asks for a code, the page for it shows what this device still has.
            if not (self._host_is_tailnet() and self.headers.get("Origin") and self._origin_ok()):
                self._deny()
                return
            body, client = self._body(), str(self.client_address[0])
            key = self._gw().come_back(body.get("key"), client, body.get("ticket"))
            if key:
                self._json({"paired": True}, extra_headers={"Set-Cookie": self._device_cookie(key)})
                return
            ask = "" if tailnet.in_range(client) else self._gw().tailnet.ticket_address
            self._json({"paired": False, "ask": ask})
            return
        if path == "/api/pair":
            phone = self._host_is_tailnet()
            if not self._origin_ok() or not (self._gw().lan or self._host_is_local() or phone):
                self._deny()
                return
            body = self._body()
            result, status = self._gw().redeem_pairing_code(
                str(body.get("code", "")),
                client=str(self.client_address[0]) if self.client_address else "",
                device_name=str(body.get("name") or body.get("device") or ""),
                ticket=body.get("ticket"),
            )
            # A browser keeps the key itself, out of reach of any script. Only a program can ask
            # without naming an origin, and it gets the key in the answer, as elsewhere.
            if phone and "token" in result and self.headers.get("Origin"):
                cookie = self._device_cookie(str(result.pop("token")))
                self._json(result, extra_headers={"Set-Cookie": cookie})
                return
            self._json(result, status=status)
            return
        # Every other POST route lives under /api/* — require auth (token + Host
        # + Origin) before doing anything. This blocks CSRF and unauthenticated
        # access to the shell/files/browser the assistant can drive.
        if not self._authorized():
            self._deny()
            return
        gw = self._gw()
        if path.startswith("/api/voice/"):
            try:
                self._post_voice(path.removeprefix("/api/voice/"), gw.voice)
            except voice.VoiceError as exc:
                raise _Refused(409, str(exc)) from exc
            return
        if path == "/api/pair/open":
            self._json(gw.begin_pairing())
            return
        if path == "/api/pair/cancel":
            gw.cancel_pairing()
            self._json({"ok": True})
            return
        if path == "/api/devices/remove":
            self._json(gw.remove_device(self._body()))
            return
        if path == "/api/abort":
            b = self._body()
            gw.abort_generation(str(b.get("chat") or ""), str(b.get("reply") or ""))
            self._json({"ok": True})
            return
        if path == "/api/context/compact":
            b = self._body()
            if b.get("client") != "collama":
                self._json({"error": "client must be collama"}, status=400)
                return
            result, status = gw.compact_context(
                str(b.get("id") or ""),
                b.get("project"),
                b.get("threshold", 0.90),
            )
            self._json(result, status=status)
            return
        if path == "/api/chat":
            b = self._body()
            # "message" is the web UI's key; "prompt" is the Collama-compat
            # alias kept for existing clients. Accept either.
            message = str(b.get("message") or b.get("prompt") or "").strip()
            name = str(b.get("reply") or "")
            # A page says which chat it shows (`chat`), another client which one it means (`id`).
            session_id, away = str(b.get("id") or ""), b.get("away") is True
            if self._sent_already(session_id or str(b.get("chat") or ""), name):
                return
            elsewhere = bool(session_id) and session_id != gw.session["id"]
            chat: _Chat | None = None
            if b.get("client") == "collama" and not elsewhere:
                try:
                    chat = gw.begin_collama_turn(b.get("project"))
                except WorkspaceError as exc:
                    self._json({"error": str(exc)}, status=exc.status)
                    return
            elif elsewhere:
                if b.get("client") == "collama":
                    result, status = gw.validate_session_turn(session_id, b.get("project"))
                    if status != 200:
                        self._json(result, status=status)
                        return
            else:
                # `away`: a message that waited in a chat for the reply before it, and the person
                # has left that chat since. It goes out without opening the chat again.
                shown = self._shown_chat(b, away)
                if not shown.spec:
                    raise _Refused(409, NO_MODEL)
                # Refused before an SSE response begins. The browser can then roll back its
                # optimistic user bubble and restore the draft instead of displaying a rejected
                # message as sent.
                chat = gw._claim(shown)
                if name and gw.is_named(name):  # another window sent it in the same moment
                    if chat is not None:
                        chat.lock.release()
                    self._sent_already(shown.id, name)
                    return
                if chat is None:
                    raise _Refused(409, STILL_WORKING, "busy")
                if away and not _goes_on(chat.engine.messages):
                    chat.lock.release()
                    raise _Refused(409, NOT_ANSWERED, "held")
            # A client that cannot draw charts says so, and the model is never told they
            # exist. Absent means "can render them", so existing clients are unaffected.
            raw_panels = b.get("panels")
            panels = raw_panels if isinstance(raw_panels, bool) else None
            spoken = b.get("spoken") is True
            if chat is None:
                self._stream_session(session_id, message, panels, name, spoken)
            else:
                self._stream_chat(message, chat, panels, name, spoken)
            return
        if path == "/api/chat/edit":
            b = self._body()
            message_id, index = str(b.get("id") or ""), self._index(b)
            # The turn first: an edit that was stopped puts the old message back as it ends.
            chat = gw._interrupt_turn(self._shown_chat(b))
            if chat is None:
                raise _Refused(409, STILL_WORKING)
            if message_id and _find_user_message(chat.engine.messages, -1, message_id) is None:
                # Answered before the stream begins, so the page can leave the chat as it is.
                chat.lock.release()
                raise _Refused(409, NOT_IN_CHAT)
            message = str(b.get("message", "")).strip()
            self._stream_chat_edit(index, message, chat, message_id, str(b.get("reply") or ""))
            return
        if path == "/api/chat/version":
            b = self._body()
            version = self._index(b, "version")
            self._json(gw.show_version(str(b.get("id") or ""), version, self._shown_chat(b)))
            return
        if path == "/api/chat/delete-msg":
            b = self._body()
            chat = self._shown_chat(b)
            self._json(gw.delete_message(self._index(b), str(b.get("id") or ""), chat))
            return
        if path == "/api/answer":
            b = self._body()
            self._answered(gw.deliver_answer(str(b.get("answer") or ""), str(b.get("id") or "")))
            return
        if path == "/api/permission":
            b = self._body()
            self._answered(
                gw.deliver_permission(
                    str(b.get("answer", "no")),
                    str(b.get("id") or ""),
                    str(b["rule"]) if b.get("rule") else None,
                )
            )
            return
        # Collama-compat session routes — same chats, different paths and
        # response shapes.
        if path == "/api/session/new":
            b = self._body()
            try:
                project = (
                    gw.validate_project(b.get("project")) if b.get("client") == "collama" else None
                )
            except WorkspaceError as exc:
                self._json({"error": str(exc)}, status=exc.status)
                return
            if b.get("client") == "collama" and project is None:
                self._json({"error": "a project is required for Collama requests"}, status=400)
                return
            current = gw.new_chat(project)
            self._json(
                {
                    "ok": True,
                    "id": current["id"],
                    "session": current,
                    "current": current,
                }
            )
            return
        if path == "/api/session/load":
            b = self._body()
            self._json(gw.load_chat(str(b.get("id", ""))))
            return
        if path == "/api/session/delete":
            b = self._body()
            gw.delete_chat(str(b.get("id", "")))
            self._json({"ok": True})
            return
        if path == "/api/workspace":
            b = self._body()
            try:
                self._json(gw.set_workspace(b.get("path")))
            except WorkspaceError as exc:
                self._json({"error": str(exc)}, status=exc.status)
            return
        if path == "/api/effort":
            b = self._body()
            res = gw.set_effort(str(b.get("effort", "")))
            self._json(res, status=200 if res.get("ok") else 400)
            return
        if path == "/api/github/file":
            self._json(gw.github_file_put(self._body()))
            return
        if path == "/api/chats/new":
            b = self._body()
            try:
                project = (
                    gw.validate_project(b.get("project")) if b.get("client") == "collama" else None
                )
            except WorkspaceError as exc:
                self._json({"error": str(exc)}, status=exc.status)
                return
            if b.get("client") == "collama" and project is None:
                self._json({"error": "a project is required for Collama requests"}, status=400)
                return
            self._json({"current": gw.new_chat(project), "chats": gw.list_chats()})
            return
        if path == "/api/chats/load":
            b = self._body()
            cur = gw.load_chat(str(b.get("id", "")), str(b.get("job") or ""))
            self._json({"current": cur, "chats": gw.list_chats()})
            return
        if path == "/api/chats/shown":
            # A window that is being used: what is chosen in it (the model) is for its chat, and
            # another window or a phone may have chosen another one for that meanwhile.
            chat = self._shown_chat(self._body())
            self._json({"ok": True, "chat": chat.id, "model": gw._as_listed(chat.spec)})
            return
        if path == "/api/chats/config":
            b = self._body()
            self._json(
                gw.set_chat_config(
                    str(b.get("id") or ""),
                    mode=b.get("mode"),
                    profile=b.get("profile"),
                )
            )
            return
        if path == "/api/chats/delete":
            b = self._body()
            self._json(gw.delete_chat(str(b.get("id", "")), b.get("shown") is True))
            return
        if path == "/api/chats/delete-all":
            # The page confirms first; the flag keeps a stray or replayed POST from
            # emptying the history.
            if self._body().get("confirm") is not True:
                self._json({"error": "confirmation required"}, status=400)
                return
            result = gw.delete_all_chats()
            self._json(result, status=409 if result.get("error") else 200)
            return
        if path == "/api/data/erase":
            # Same guard as delete-all: a stray or replayed POST must not empty
            # everything.
            if self._body().get("confirm") is not True:
                self._json({"error": "confirmation required"}, status=400)
                return
            result = gw.erase_all_data()
            self._json(result, status=409 if result.get("error") else 200)
            return
        if path in ("/api/servers", "/api/accounts"):
            # One starts a program, and the other takes passwords.
            if not self._from_this_screen():
                self._json(
                    {"error": "This can only be changed on the computer Cagentic runs on."},
                    status=403,
                )
                return
            change = gw.change_server if path == "/api/servers" else gw.change_account
            result = change(self._body())
            self._json(result, status=400 if result.get("error") else 200)
            return
        if path == "/api/files/show":
            if not self._from_this_screen():
                self._json(
                    {"error": "Files open on the computer Cagentic runs on, not from here."},
                    status=403,
                )
                return
            b = self._body()
            chat = self._shown_chat(b, away=True)
            result, status = gw.show_file(str(b.get("path") or ""), str(b.get("how") or ""), chat)
            self._json(result, status=status)
            return
        if path == "/api/files/undo":
            b = self._body()
            result = gw.undo_edit(str(b.get("edit") or ""), self._shown_chat(b, away=True))
            self._json(result, status=400 if result.get("error") else 200)
            return
        if path == "/api/chats/rename":
            b = self._body()
            self._json(gw.rename_chat(str(b.get("id", "")), str(b.get("title", ""))))
            return
        if path == "/api/settings":
            result = gw.update_settings(self._body())
            self._json(result, status=400 if result.get("error") else 200)
            return
        if path in (
            "/api/memory/forget",
            "/api/memory/restore",
            "/api/memory/undo",
            "/api/memory/update",
            "/api/skills/delete",
            "/api/background",
            "/api/notices",
            "/api/planned",
            "/api/skills/restore",
        ):
            handler = {
                "/api/memory/forget": gw.memory_forget,
                "/api/memory/restore": gw.memory_restore,
                "/api/memory/undo": gw.memory_undo,
                "/api/memory/update": gw.memory_update,
                "/api/skills/delete": gw.skill_delete,
                "/api/background": gw.stop_beside,
                "/api/notices": gw.answer_notice,
                "/api/planned": gw.change_planned,
                "/api/skills/restore": gw.skill_restore,
            }[path]
            result = handler(self._body())
            self._json(result, status=400 if result.get("error") else 200)
            return
        if path == "/api/models/pull":
            data = self._body()
            result, status = self._gw().start_pull(
                str(data.get("model") or ""),
                str(data.get("label") or ""),
                data.get("anyway") is True,
                data.get("setup") is True,
            )
            self._json(result, status=status)
            return
        if path == "/api/models/pull/cancel":
            self._json(self._gw().cancel_pull(str(self._body().get("model") or "")))
            return
        if path == "/api/models/pull/dismiss":
            self._json(self._gw().dismiss_pull(str(self._body().get("model") or "")))
            return
        if path == "/api/providers/check":
            result = gw.check_provider(str(self._body().get("provider") or ""))
            self._json(result, 400 if "error" in result else 200)
            return
        if path == "/api/ollama/start":
            problem = gw.start_ollama()
            self._json({"error": problem} if problem else {"ok": True}, 502 if problem else 200)
            return
        if path == "/api/models/load":
            result, status = gw.load_model(str(self._body().get("model") or ""))
            self._json(result, status=status)
            return
        if path == "/api/models/ahead":
            gw.read_ahead(self._shown_chat(self._body(), away=True))
            self._json({"ok": True})
            return
        if path.startswith("/api/images/"):
            asked = str(self._body().get("model") or "")
            result, status = gw.change_image_models(path.removeprefix("/api/images/"), asked)
            self._json(result, status=status)
            return
        if path == "/api/models/engine":
            data = self._body()
            result, status = gw.run_with(
                str(data.get("model") or ""), str(data.get("engine") or "")
            )
            self._json(result, status=status)
            return
        if path == "/api/models/context":
            data = self._body()
            result, status = gw.set_model_context(str(data.get("model") or ""), data.get("tokens"))
            self._json(result, status=status)
            return
        if path == "/api/ollama/context-memory":
            result, status = gw.set_context_memory(self._body().get("kind"))
            self._json(result, status=status)
            return
        if path == "/api/models/unload":
            data = self._body()
            result, status = gw.unload_model(
                str(data.get("model") or ""),
                everything=data.get("all") is True,
                unless_needed=data.get("unless_needed") is True,
            )
            self._json(result, status=status)
            return
        if path == "/api/models/delete":
            data = self._body()
            result, status = self._gw().delete_local_model(
                str(data.get("model") or ""), str(data.get("then") or "")
            )
            self._json(result, status=status)
            return
        if path == "/api/model":
            data = self._body()
            self._json(gw.set_model(str(data.get("model", "")), self._shown_chat(data)))
            return
        if path == "/api/projects/create":
            b = self._body()
            self._json(gw.create_project(str(b.get("name", "")), b.get("color")))
            return
        if path == "/api/projects/delete":
            self._json(gw.delete_project(str(self._body().get("id", ""))))
            return
        if path == "/api/projects/rename":
            b = self._body()
            self._json(gw.rename_project(str(b.get("id", "")), str(b.get("name", ""))))
            return
        if path == "/api/projects/add_chat":
            b = self._body()
            self._json(
                gw.add_chat_to_project(str(b.get("project_id", "")), str(b.get("chat_id", "")))
            )
            return
        if path == "/api/projects/remove_chat":
            b = self._body()
            self._json(
                gw.remove_chat_from_project(str(b.get("project_id", "")), str(b.get("chat_id", "")))
            )
            return
        if path == "/api/projects/config":
            b = self._body()
            self._json(
                gw.update_project_config(
                    str(b.get("id", "")),
                    str(b.get("system_prompt") or ""),
                    str(b.get("context") or ""),
                    str(b.get("name") or ""),
                )
            )
            return
        if path == "/api/context/page":
            b = self._body(self._MAX_UPLOAD_BODY)
            payload, status = gw.add_page(b, self._shown_chat(b, away=True))
            self._json(payload, status=status)
            return
        if path == "/api/chats/search":
            b = self._body()
            self._json(gw.search_chats(str(b.get("query") or "")))
            return
        if path == "/api/upload":
            b = self._body(max_bytes=self._MAX_UPLOAD_BODY)
            # A large one can arrive when its chat has been left. That doesn't open it again.
            chat = self._shown_chat(b, away=True)
            result, status = gw.save_upload(
                str(b.get("name") or ""), str(b.get("data") or ""), chat
            )
            self._json(result, status=status)
            return
        if path == "/api/cmd":
            b = self._body()
            self._shown_chat(b)
            self._json(
                gw.handle_cmd(
                    str(b.get("cmd", "")),
                    str(b.get("arg1", "")),
                    str(b.get("arg2", "")),
                )
            )
            return
        raise _Refused(404, NO_SUCH_ROUTE)

    def _answered(self, accepted: bool) -> None:
        """Reply to an answered approval or question, honestly: a page that shows
        "Approved" for a prompt nobody is waiting on any more is lying."""
        if accepted:
            self._json({"ok": True})
        else:
            self._json({"error": "This was no longer waiting for an answer."}, status=409)

    def _shown_chat(self, body: dict, away: bool = False) -> _Chat:
        """The chat the window shows, by what its page says (see `open_shown_chat`)."""
        find = self._gw().shown_chat if away else self._gw().open_shown_chat
        return find(str(body.get("chat") or ""), bool(body.get("empty")))

    def _chat_asked_for(self) -> tuple[str, bool]:
        """The same from the address of a request that has no body."""
        asked = parse_qs(urlparse(self.path).query)
        return (asked.get("chat") or [""])[0], (asked.get("empty") or [""])[0] == "1"

    def _begin_sse(self) -> _Stream:
        """Set up SSE response headers and return an emit callback."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        self._emit = _Stream(self)
        return self._emit

    def _sent_already(self, chat_id: str, name: str) -> bool:
        """Whether the reply of that name has been begun. Two windows can send the same waiting
        message, and one that got no answer sends it again: it is answered once."""
        if not name or not self._gw().is_named(name):
            return False
        reply = self._gw().reply_in(chat_id, name)
        if reply is None:
            raise _Refused(409, "This message has been sent already.", "sent")
        self._follow(reply)
        return True

    def _follow(self, reply: Reply, after: int = 0) -> None:
        """Send the page *reply*, from event *after* on, until it is over or the page is gone.

        The page going away ends this and nothing else. It used to end the reply.
        """
        self._skip_unread()  # or what is left of the request looks like a page that is there
        page = self._begin_sse()
        quiet = time.monotonic()
        reply.pages.append(page)
        try:
            for event in reply.read(after):
                if event is not None:
                    page.send(event)
                elif page.gone():
                    return
                elif time.monotonic() - quiet < QUIET:
                    continue
                else:
                    page.ping()
                quiet = time.monotonic()
        finally:
            reply.pages.remove(page)
        if not page.gone():  # it can have ended before this page was reading it
            self._gw()._seen(reply.chat)

    def _refuse_message(self, why: str) -> None:
        """Answer a message that begins no reply, the way a reply would."""
        self._begin_sse()("error", {"text": why, "refused": True})

    def _stream_chat(
        self,
        message: str,
        chat: _Chat,
        panels: bool | None = None,
        name: str = "",
        spoken: bool = False,
    ) -> None:
        """Answer a message in a chat whose lock is taken; it is given back in every case."""
        gw = self._gw()
        if not message:
            chat.lock.release()
            self._refuse_message("empty message")
            return
        reply = Reply(chat.id, message, name)
        gw._write_reply(reply, lambda emit: gw.run_turn(message, emit, chat, panels, spoken))
        self._follow(reply)

    def _stream_session(
        self,
        session_id: str,
        message: str,
        panels: bool | None = None,
        name: str = "",
        spoken: bool = False,
    ) -> None:
        """Answer a message of a client that says which chat it is for (a phone)."""
        chat, why = self._gw()._chat_for(session_id)
        if chat is None:
            self._refuse_message(why)
            return
        self._stream_chat(message, chat, panels, name, spoken)

    def _stream_chat_edit(
        self, index: int, message: str, chat: _Chat, message_id: str = "", name: str = ""
    ) -> None:
        """Run an edit in a chat whose lock is taken; it is given back in every case."""
        gw = self._gw()
        why = "empty message" if not message else "" if chat.spec else NO_MODEL
        if why:
            chat.lock.release()
            self._refuse_message(why)
            return
        reply = Reply(chat.id, message, name)
        gw._write_reply(
            reply, lambda emit: gw.edit_and_resend(index, message, emit, message_id, chat)
        )
        self._follow(reply)


# ---------------------------------------------------------------- the page --
# Cagentic — AI Assistant
# Full HUD interface for Cagentic.
def _asset_text(name: str) -> str:
    """Load packaged gateway assets once; package-data keeps wheel installs working."""
    from importlib.resources import files

    return files("cagentic.gateway_assets").joinpath(name).read_text(encoding="utf-8")


_HTML = _asset_text("index.html")
_CSS = _asset_text("app.css")
_JS = _asset_text("app.js")
_PAIR_HTML = _asset_text("pair.html")
_PAIR_JS = _asset_text("pair.js")
# Pictures, voice chat, and the part of that which runs on the browser's own thread for sound.
_SCRIPTS = {f"/{name}": _asset_text(name) for name in ("pictures.js", "voice.js", "voice-mic.js")}
_PAGE = ("/", "/app.css", "/app.js", "/pair.js", "/app-icon.png", *_SCRIPTS)


@functools.lru_cache(maxsize=1)
def _app_icon() -> bytes:
    """What a phone shows when the page is put on its home screen."""
    from importlib.resources import files

    return files("cagentic.desktop_assets").joinpath("cagentic.png").read_bytes()


# Three, because the page's theme is its own setting and not the operating system's: the
# media-query one is what the markup links so the tab is right before any script runs, and the
# explicit pair is what the theme switch points at once the reader has chosen.
_FAVICONS = {
    f"/{name}": _asset_text(name)
    for name in ("favicon.svg", "favicon-light.svg", "favicon-dark.svg")
}


def _load_fonts() -> dict[str, bytes]:
    """The web copies of the app's typefaces, read once at import.

    Shared byte-for-byte with iOS so both surfaces are set in the same letterforms. Loaded eagerly
    like the rest of the page assets: they are a few hundred KB in total and a browser only asks
    for the weights a page actually renders.
    """
    from importlib.resources import files

    directory = files("cagentic.gateway_assets").joinpath("fonts")
    out: dict[str, bytes] = {}
    try:
        for entry in directory.iterdir():
            if entry.name.endswith(".woff2"):
                out[f"/fonts/{entry.name}"] = entry.read_bytes()
    except (FileNotFoundError, NotADirectoryError):  # pragma: no cover - packaging guard
        _log.warning("bundled web fonts are missing; the page will fall back to system type")
    return out


_FONTS = _load_fonts()
