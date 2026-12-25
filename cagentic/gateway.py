"""The gateway — the desktop app's server, and the way in for everything else.

It runs inside the Cagentic desktop app, whether its window is open or it is
sitting in the tray (`desktop.py`, `desktop_background.py`). There is no
standalone gateway any more: no `--serve`, no login service, no container, and
the terminal never hosts one. The desktop app *is* the gateway.

From that one process it serves:

- the app's own window (pywebview pointed at this server);
- the Chrome extension's side panel, which frames the same page;
- phones and other devices on the LAN, opt-in (``gateway.lan``), found over
  mDNS (`discovery.py`) and paired with a short code (``/token``).

It runs the full agent behind a polished chat UI: the same tools, notes,
reminders, MCP servers and browser control as the terminal REPL, over the same
shared AppState. Each turn streams token-by-token, and tools that need approval
surface an Approve / Deny prompt in the page. Loopback only unless LAN mode is
switched on, and every /api/* request needs the secret token either way.
"""

from __future__ import annotations

import contextlib
import errno
import json
import logging
import math
import os
import re
import secrets
import select
import socket
import socketserver
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlparse

from . import (
    command_utils,
    hang_up,
    hardware,
    inbox,
    local_models,
    magnitude,
    model_hub,
    model_memory,
    ollama_support,
    paired_devices,
    permissions,
    personal_os,
    proactive,
    projects,
    reasoning,
    routines,
    sessions,
    tuning,
)
from . import config as _config
from . import learn as _learn
from .background import BackgroundExecutor
from .engine import process_user_input
from .fmt import fmt_bytes
from .ollama_client import can_chat
from .providers import (
    MissingKeyError,
    abilities,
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
from .providers import resolve_model_selector as _resolve_model_selector
from .providers import (
    sent_to as _sent_to,
)
from .providers import (
    warm_model_cache as _warm_model_cache,
)
from .services.compact import (
    SUMMARY_MARKER,
    approx_schema_tokens,
    approx_tokens,
    auto_compact,
)
from .token_count import count_messages
from .tools import DEFAULT_GROUPS, TOOL_GROUPS
from .workspaces import WorkspaceError, WorkspacePolicy

if TYPE_CHECKING:
    from .discovery import ServiceAdvertiser

_log = logging.getLogger(__name__)


def _sandbox_windows_enabled(config: object) -> bool:
    from . import sandbox as _sandbox

    return _sandbox.windows_sandbox_enabled(config)


def _sandbox_backend(config: object) -> str:
    from . import sandbox as _sandbox

    return _sandbox.backend(config)


# Why network access can't be switched on from the app for now. Shared by the
# settings page, the web /token and the terminal's /token so they say one thing.
LAN_PAUSED = (
    "Pairing over Wi-Fi is paused: those connections aren't encrypted yet, so anyone on "
    "the same network could read the key. It comes back, encrypted, with the phone app."
)

# The events that show that a reply has begun: from then on others get their turn, too.
_FIRST_WORDS = {"delta", "thinking", "tool_call", "assistant", "done", "error"}
# What a message gets after the last model on this computer was deleted.
NO_MODEL = "No model is selected. Choose or download one first."
# How many seconds a new chat's first reply waits for the chat's name.
TITLE_PATIENCE = 5.0
# And a routine for a model somebody is using to leave the memory.
ROUTINE_PATIENCE = 2 * 3600.0
CANNOT_SEE = (
    "{name} can't see pictures, so it only knows that you attached one. "
    "Choose a model that can to ask about it."
)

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
    ("yolo", "[on|off]", "Run tools without asking each time"),
    ("notes", "", "List saved notes"),
    ("mcp", "[server]", "List connected MCP servers and their tools"),
    ("name", "[name]", "Show or set your name"),
    ("host", "[url]", "Show or change the Ollama address"),
    ("token", "[off]", "Pair a phone with this computer"),
    ("config", "", "Show the configuration, with secrets hidden"),
    ("set", "<key> <value>", "Change one configuration value"),
    ("diag", "", "Show diagnostics for troubleshooting"),
)
# Settings > Personalization > Response style. Like the effort dial, it steers a
# model with no native knob by adding a short section to the system prompt;
# "default" adds nothing, so an untouched install sends the prompt it always did.
_MODEL_GROUP_LABELS = (
    ("local", "On this computer"),
    ("openai", "OpenAI"),
    ("anthropic", "Anthropic"),
)
_PROVIDER_NAMES = dict(_MODEL_GROUP_LABELS[1:])  # the ones that need a key
_HF_PREFIXES = ("hf.co/", "huggingface.co/")


def model_display_name(spec: str) -> tuple[str, str]:
    """What the picker shows for a model spec: ``(name, owner)``.

    A provider prefix is dropped because the group heading already says it. A Hugging Face tag
    (`hf.co/<owner>/<repo>-GGUF:<quant>`) is named by its repository, with the owner returned
    separately: the full tag is too long for a menu row and its quantization is shown as a
    fact beside the name. Anything that doesn't have that shape is shown as it is spelled.
    """
    name = re.sub(r"^(anthropic|openai|ollama):", "", spec or "")
    if name.startswith("magnitude:"):
        # `hf:<owner>/<repo>/<file>.gguf` or `local:<label>:<hash>`. The first is named like the
        # same repository in Ollama, below.
        repo = local_models.hub_parts(name)[0]
        if not repo:
            return name.split(":", 2)[-1].rsplit(":", 1)[0], ""
        name = f"hf.co/{repo}"
    for prefix in _HF_PREFIXES:
        if name.startswith(prefix):
            parts = name[len(prefix) :].split("/")
            if len(parts) != 2 or not all(parts):
                return name, ""
            repo = parts[1].split(":", 1)[0]
            repo = re.sub(r"[-_.]gguf$", "", repo, flags=re.IGNORECASE) or repo
            return repo, parts[0]
    return name, ""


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
_CHAT_BUSY = (
    "It is still being answered in another window. Stop it there, or wait until it is done."
)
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


def _gateway_help_text() -> str:
    usages = [f"/{name}{f' {args}' if args else ''}" for name, args, _ in GATEWAY_COMMANDS]
    width = max(len(usage) for usage in usages) + 2
    lines = ["Commands:"]
    for usage, (_name, _args, hint) in zip(usages, GATEWAY_COMMANDS):
        lines.append(f"  {usage:<{width}}{hint}")
    return "\n".join(lines)


def _gateway_usage(name: str) -> str:
    args = _GATEWAY_ARGUMENTS.get(name, "")
    return f"usage: /{name}{f' {args}' if args else ''}"


_HIDDEN_USER_PREFIXES = (
    "Tool result for ",
    "[background] ",
    "STOP. ",
    "You called ",
    "[older context, compacted]",
)


def _visible_user_indices(messages: list[dict]) -> list[int]:
    """Indices whose user messages are actually rendered in the web chat."""
    return [
        index
        for index, message in enumerate(messages)
        if message.get("role") == "user"
        and bool(str(message.get("content") or "").strip())
        and not str(message.get("content") or "").strip().startswith(_HIDDEN_USER_PREFIXES)
    ]


class _GatewayHTTPServer(ThreadingHTTPServer):
    # Makes a quick stop/start reliable when the old listener is in TIME_WAIT. Windows doesn't need
    # that, and the option means something else there: two programs may listen on the same port,
    # and which of them answers the window is left to chance.
    allow_reuse_address = os.name != "nt"

    def server_bind(self) -> None:
        if (exclusive := getattr(socket, "SO_EXCLUSIVEADDRUSE", None)) is not None:  # Windows
            self.socket.setsockopt(socket.SOL_SOCKET, exclusive, 1)
        # Not HTTPServer's, which looks this computer up by name first. Where the network's name
        # server is slow that takes seconds, with the window waiting, for a name nobody uses.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = str(self.server_address[0]), self.server_address[1]


class _Stream:
    """Server-sent events for one page: call it to send one."""

    def __init__(self, handler: _Handler) -> None:
        self._handler = handler

    def __call__(self, kind: str, data: dict) -> None:
        payload = json.dumps({"kind": kind, "data": data})
        try:
            self._handler.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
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


class _ClientGone(Exception):
    """Raised when the browser hangs up mid-stream."""


class _NoReply(Exception):
    """There won't be an answer to this message, and why, in words for the person."""


from .engine import _PLAN_RX, _extract_plan, normalize_messages_for_api

_STEP_RX = re.compile(r"<step\s+\d+(?:\s*/\s*\d+)?\s*>", re.IGNORECASE)

# Browser attachments live inside the workspace so the existing @path mention
# pipeline can read them back; see Gateway.save_upload.
UPLOAD_DIR = ".cagentic/uploads"
MAX_UPLOAD_BYTES = 16 * 1024 * 1024
# One page of browser context; a whole article would swamp the turn.
MAX_PAGE_CONTEXT = 8000
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
_UNSAFE_NAME_RX = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_upload_name(name: str) -> str:
    """Reduce a browser-supplied filename to something safe to join onto a path.

    Deliberately strict rather than clever: strip every directory component,
    collapse anything outside [A-Za-z0-9._-], and refuse names that are only
    dots. `_resolve_contained` is still the real boundary — this just means a
    hostile name never gets that far.
    """
    base = str(name or "").replace("\\", "/").split("/")[-1].strip()
    base = _UNSAFE_NAME_RX.sub("_", base).strip("._")
    if not base:
        return ""
    return base[:120]


def _search_snippet(messages: list, needle: str, width: int = 90) -> str:
    """A short window of text around the first match, for the search results."""
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            continue
        content = str(m.get("content") or "")
        at = content.lower().find(needle)
        if at < 0:
            continue
        lo = max(0, at - width // 3)
        text = " ".join(content[lo : lo + width].split())
        return ("…" if lo else "") + text + ("…" if lo + width < len(content) else "")
    return ""


def _percent(row: dict) -> int:
    """How much of a download is here; 100 only when it is ready."""
    return min(99, 100 * int(row["completed"]) // int(row["total"])) if row["total"] else 0


def _upload_kind(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in _IMAGE_SUFFIXES:
        return "image"
    if suffix in {".pdf", ".docx"}:
        return "document"
    return "text"


def _as_title(text: str) -> str:
    """The chat title in a model's reply; "" when what it wrote isn't one."""
    line = next((ln for ln in text.splitlines() if ln.strip()), "")
    # A model often answers in Markdown even when asked for plain words, and
    # "**Binary search**" then sat in the sidebar with its asterisks.
    line = re.sub(r"[*_`#]+", "", line).strip().strip("\"'“”").rstrip(".,;:").strip()
    # Asked for 3-6 words. A template that ignores "don't think" answers with the start of its
    # reasoning, unmarked: "Okay, the user is asking for the capital of France. I need t".
    return line if len(line.split()) <= 10 and len(line) <= 80 else ""


def _exported(message: dict) -> str:
    """What a person would call this message's text: "" for tool results and the like."""
    if message.get("role") == "user":
        return str(message.get("content") or "")
    if message.get("role") == "assistant":
        return reasoning.answer_of(str(message.get("content") or ""))
    return ""


class _PartialReply:
    """What has reached the screen of a reply that the engine has not recorded yet.

    The engine appends a reply only once its stream completes, so a stopped turn left the user's
    message with nothing after it: the half-written answer vanished on reload, and the next
    message sat directly after the first, where context collapse merged the two into one bubble.
    """

    def __init__(self) -> None:
        self._forget()

    def _forget(self) -> None:
        self._thinking = self._answer = ""
        self._clock = reasoning.Clock()

    def note(self, event) -> None:
        text = str(event.data.get("text") or "")
        if event.kind == "delta":
            self._answer += text
            self._clock.note(reasoning.TEXT)
        elif event.kind == "thinking" and event.data.get("delta"):
            self._thinking += text
            if event.data.get("reclaim"):
                self._answer = ""
            self._clock.note(reasoning.RECLAIM if event.data.get("reclaim") else reasoning.THINKING)
        elif event.kind in ("assistant", "tool_call", "context", "done"):
            self._forget()  # the engine has recorded it itself, or starts the next step

    def keep(self, messages: list[dict]) -> None:
        """Add it to a stopped chat. Only when the user's message is still the last one: a turn
        stopped between a tool call and its result must keep the engine's own pairing."""
        thinking, answer = self._thinking.strip(), self._answer.strip()
        if not (thinking or answer) or not messages or messages[-1].get("role") != "user":
            return
        message: dict[str, Any] = {"role": "assistant", "content": answer}
        if thinking:
            message["thinking"] = thinking
            message["thinking_ms"] = max(1, self._clock.stop())
        messages.append(message)


def _clean(text: str) -> str:
    text = _PLAN_RX.sub("", reasoning.answer_of(text))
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


def _tool_details(tool_calls: list[dict], messages: list[dict], start: int) -> list[dict]:
    """Pair an assistant message's stored tool_calls with the result
    messages recorded right after it, in call order.

    Results are stored as {"role": "tool", "name": ..., "content": ...} or
    user messages of the form "Tool result for <name>:\\n<result>". Returns
    one {name, summary, ok, first_line} dict per call; ok is None when no
    result was found (e.g. the turn was aborted mid-call).
    """
    from .engine import _summarize_args
    from .tool_labels import label_pair

    results: list[tuple[str, str]] = []  # (tool name, result text)
    for m in messages[start : start + len(tool_calls) * 2]:
        role = m.get("role")
        content = m.get("content") or ""
        if role == "tool":
            results.append((m.get("name", "?"), content))
        elif role == "user" and content.startswith("Tool result for "):
            header, _, rest = content.partition("\n")
            results.append((header[len("Tool result for ") :].rstrip(":"), rest))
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
        first_line = ""
        for j, (rname, result) in enumerate(results):
            if rname == name:
                ok = not result.startswith("ERROR")
                first_line = result.splitlines()[0][:120] if result else ""
                results.pop(j)
                break
        details.append(
            {
                "name": name,
                "label": label_pair(name)[0],
                "label_plural": label_pair(name)[1],
                "summary": _summarize_args(name, args),
                "ok": ok,
                "first_line": first_line,
            }
        )
    return details


# Taught to the gateway's engine only — lets the model create visual output by
# emitting fenced ```hud blocks of JSON. The web UI parses these out of the
# reply, renders them in a dedicated workspace, and
# strips them from the chat text. Purely optional sugar — plain replies still
# work — but it makes the interface feel alive.
_HUD_INSTRUCTIONS = """=== Visual workspace ===
Besides your normal reply, you MAY render visual output in the workspace by emitting one or more
fenced code blocks with the language tag `hud`, each containing a single JSON
object. Use them when a visual would help — comparisons, status, search hits,
images, locations, key numbers, charts. Keep prose short when you show a panel.

Panel schemas (pick the type that fits; all fields optional except shown):
  {"panel":"stats","title":"...","items":[{"label":"...","value":"...","accent":"ok|warn|hot"}]}
  {"panel":"metric","title":"...","value":"42","unit":"%","sub":"...","trend":"up|down|flat"}
  {"panel":"list","title":"...","items":["...","..."]}
  {"panel":"table","title":"...","columns":["A","B"],"rows":[["1","2"],["3","4"]]}
  {"panel":"image","title":"...","url":"https://...","caption":"..."}
  {"panel":"web","title":"...","results":[{"title":"...","url":"https://...","snippet":"..."}]}
  {"panel":"alert","level":"info|warn|critical","title":"...","text":"..."}
  {"panel":"progress","title":"...","items":[{"label":"...","pct":75}]}
  {"panel":"map","title":"...","lat":34.05,"lon":-118.24,"label":"..."}
  {"panel":"bar","title":"...","labels":["Jan","Feb"],"values":[42,87],"color":"#7cc4ff"}
  {"panel":"line","title":"...","labels":["Mon","Tue"],"datasets":[{"label":"CPU","values":[30,80],"color":"#7cc4ff"}]}
  {"panel":"pie","title":"...","labels":["A","B","C"],"values":[40,35,25]}
  {"panel":"clear"}   ← clears the output workspace when you want a fresh display

Interactive panels render INLINE in the conversation so the user can act on
them in context; their choice is sent back to you as a reply:
  {"panel":"actions","title":"...","buttons":[{"label":"Yes, proceed","prompt":"Yes, go ahead"},{"label":"Cancel","prompt":"Cancel that"}]}
  {"panel":"choices","title":"...","prompt":"I choose ","options":["Red","Green","Blue"]}
  {"panel":"form","title":"...","fields":[{"name":"city","label":"City","placeholder":"e.g. Paris"}],"submit":"What's the weather in {city}?","button":"Check"}
  {"panel":"checklist","title":"...","items":["First step","Second step","Third step"]}

Rules:
- Emit `hud` blocks ONLY for things worth visualizing. Don't wrap every reply.
- Each block = exactly one JSON object, valid JSON, double quotes.
- Use charts (bar/line/pie) for numeric comparisons, trends, and distributions.
- Use interactive panels when you want the user to pick, confirm, or fill in
  something — clicking a button/choice or submitting a form sends that text
  back to you as their next message, so phrase prompts as the user would reply.
- For `form`, the `submit` string is a template; {name} placeholders are filled
  with the matching field values when the user submits.
- Emit {"panel":"clear"} before new panels when replacing the previous display.
- After tool calls that return structured data, a matching panel is a nice touch.
- Still write a brief natural-language reply alongside the panels.
- Data panels appear in the output workspace; interactive panels appear inline
  in the chat so the user can act on them in context.
"""


# Long enough for any real procedure; a runaway file is cut rather than shipped
# whole to the Settings page on every open.
_SKILL_STEPS_CHARS = 6000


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


def client_problem(provider: str, exc: Exception) -> str:
    """Why no model of *provider* can be used, as a sentence for the page."""
    if isinstance(exc, MissingKeyError):
        return f"{_PROVIDER_NAMES[provider]} needs an API key. Add it in Settings > Models."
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
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.error: str | None = None
        configured_model = str(config.get("model") or "").strip()
        _, configured_name = _parse_model(configured_model)
        self._model_spec = (
            agent.state.active_model_spec
            or (configured_model if configured_name and configured_name == agent.model else None)
            or agent.model
        )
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
        # Set by the Mac desktop app: its window's page may use eval (see _CSP_DESKTOP_EVAL).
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

        # Simple in-memory rate limit for the email-verification endpoint:
        # list of monotonic timestamps of recent sends.
        self._turn_lock = threading.Lock()
        # The call each turn is on, by the id of the `emit` it talks to the page through.
        self._calls: dict[int, hang_up.Call] = {}
        # Turns whose model hasn't said a word yet, and what makes way for them: see `_errand`.
        self._unanswered: set[int] = set()
        self._errands: set[hang_up.Errand] = set()
        self._slow_to_name: set[str] = set()  # models that aren't asked for a chat's name
        # The open chat's turn is waiting for its model to be loaded, so nothing is asked yet.
        self._waiting = False
        # Held while a scheduled routine runs; separate from the turn lock so a
        # routine never makes chat answer "still working" (see
        # _run_proactive_routine), but still visible to is_busy.
        self._routine_lock = threading.Lock()
        self._routine_waits: dict[str, float] = {}  # since when, by id: see _routine_may_load
        self._actors_lock = threading.Lock()
        self._actors: dict[str, dict] = {}
        self._thread_context = threading.local()
        self._active_emit = None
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
            closes="Cagentic",
        )
        self.pulls.recall()
        self.model_memory = model_memory.ModelMemory(
            self._ollama_client,
            make_room=lambda hold: self._make_room("ollama", hold),
            answering=self._in_use,
            start_ollama=self.start_ollama,
        )
        # The same two for the models Magnitude runs. The page sees one of each: see local_models.
        self.big_pulls = local_models.Downloads(
            on_change=self._refresh_model_list,
            on_ready=self._choose_if_first,
            fallback=self._pull_with_ollama,
            closes="Cagentic",
        )
        self.big_pulls.recall()
        self.big_memory = local_models.Memory(
            make_room=lambda *hold: self._make_room("magnitude", *hold)
        )

        # Permission prompt bridge. Each prompt gets a unique id; the client
        # must echo that id back when answering, so a stale/duplicate answer
        # can't resolve a different prompt (avoids the old set-before-clear
        # race on a single process-global answer).
        self._perm_cv = threading.Condition()
        self._perm_id: str | None = None  # id of the prompt currently awaiting an answer
        self._perm_pending: set[str] = set()
        self._perm_answers: dict[str, str] = {}  # prompt_id -> answer
        # prompt_id -> the rule strings that prompt offered, so an answer
        # can only install a rule the user was actually shown.
        self._perm_rules: dict[str, tuple[str, ...]] = {}
        # `ask_user_question` needs an answer from whoever is watching. Kept apart from the
        # permission prompts above: a question is not an approval, it can be outstanding at the
        # same time as one, and answering the wrong kind must not satisfy the other.
        self._ask_cv = threading.Condition()
        self._ask_pending: set[str] = set()
        self._ask_answers: dict[str, str] = {}

        # Page context queued by the extension side panel, folded into the
        # next message the user sends.
        self._context_lock = threading.Lock()
        self._pending_context: list[str] = []

        # The gateway's own engine — a separate conversation, but the SAME
        # shared state (notes, reminders, browser bridge, MCP, workspace).
        from .engine import QueryEngine

        self.engine = QueryEngine(
            client=agent.client,
            state=agent.state,
            model=agent.model,
            temperature=agent.engine.temperature,
            config=config,
            permission_resolver=self._resolve,
            stream=agent.engine.stream,
        )
        # Teach this engine (gateway only) to drive the holographic HUD. The
        # user's custom system prompt (if any) is kept separate from the HUD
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
        self._rebuild_suffix()
        # Wire up widget action callback — emits SSE widget events
        self._setup_widget_action()
        # The current chat is a session record (shared store with the REPL).
        self.session = sessions.make(self._model_spec)
        self.engine.session_id = self.session["id"]
        self._backgrounds: dict[str, BackgroundExecutor] = {}  # by the id of their chat
        self._own_background()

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
            # Windows keeps whole blocks of a hundred for itself (Hyper-V, WSL) and refuses all of
            # them, so in the end whichever one is free.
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
        return True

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
        self._stop_learning()
        for errand in list(self._errands):  # a routine that isn't done is due at the next start
            errand.hang_up()
        self.proactive_monitor.stop()
        backup_stop = getattr(self, "_backup_stop", None)
        if backup_stop is not None:
            backup_stop.set()
        for pulls in (self.pulls, self.big_pulls):
            pulls.stop(0)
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
        emit = getattr(self._thread_context, "emit", None) or self._active_emit
        if emit is None:
            return "no"
        import uuid

        from .engine import _summarize_args
        from .permissions import describe_change, suggest_rule

        prompt_id = str(uuid.uuid4())
        with self._perm_cv:
            self._perm_answers.pop(prompt_id, None)
            self._perm_pending.add(prompt_id)
            self._perm_id = prompt_id
        payload: dict[str, object] = {
            "id": prompt_id,
            "tool": name,
            "summary": _summarize_args(name, args),
        }
        # Same patch the REPL shows before a y/n — plain text, since ANSI
        # escapes would be rendered literally in the browser.
        patch = describe_change(name, args, state, colorize=False)
        if patch:
            payload["diff"] = patch
        # The narrow standing approval the terminal already offers. Without it
        # the browser's only durable choice is "always allow this whole tool",
        # which is exactly the coarse grant Phase 1d set out to replace.
        rule = suggest_rule(name, args)
        if rule:
            payload["rule"] = rule
            with self._perm_cv:
                self._perm_rules[prompt_id] = (rule,)
        # Say which confinement a shell command will actually run under —
        # "approve this command" means something different with the sandbox off.
        if name in ("run_bash", "bash_async") or (
            name == "powershell" and _sandbox_backend(self.config) == "appcontainer"
        ):
            from . import sandbox as _sandbox

            shell_cfg = self.config.get("shell") if isinstance(self.config, dict) else None
            shell_cfg = shell_cfg if isinstance(shell_cfg, dict) else {}
            if str(shell_cfg.get("sandbox", "auto")).lower() == "off":
                payload["sandbox"] = "unconfined (shell.sandbox=off)"
            else:
                net = bool(args.get("network")) or (
                    str(shell_cfg.get("network", "deny")).lower() == "allow"
                )
                payload["sandbox"] = _sandbox.describe(self.config) + (
                    " · network allowed" if net else " · no network"
                )
            payload["network"] = bool(args.get("network"))
        from .permissions import FETCH_TOOLS, NOVEL_FETCH_NOTE

        if name in FETCH_TOOLS:
            # It only reaches the prompt when the address is new (see
            # permissions.fetch_is_novel), so say why it is being asked.
            payload["note"] = NOVEL_FETCH_NOTE
        # A plain-words name for the prompt's heading ("Run a command"); `tool`
        # stays as it was, because the extension reads it.
        from .tool_labels import permission_label

        payload["label"] = permission_label(name)
        emit("permission", payload)
        try:
            with self._perm_cv:
                deadline = time.monotonic() + 300
                while prompt_id not in self._perm_answers:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or self._was_stopped(emit):
                        return "no"
                    self._perm_cv.wait(min(remaining, 0.25))
                return self._perm_answers.pop(prompt_id)
        finally:
            with self._perm_cv:
                if self._perm_id == prompt_id:
                    self._perm_id = next(iter(self._perm_pending - {prompt_id}), None)
                self._perm_pending.discard(prompt_id)
                self._perm_rules.pop(prompt_id, None)

    def ask_user(self, question: str, options: list[str] | None = None) -> str:
        """Put a question to whoever is watching this turn and block until they answer.

        The same shape as `_resolve`: emit, park the turn thread on a condition variable, and let
        an HTTP handler wake it. `ask_user_question` used to be terminal-only — it reads stdin,
        which belongs to the REPL, so on the gateway it returned an error telling the model to ask
        in its reply instead. That works, but it turns a question with defined options into free
        text somebody has to parse back out of a sentence.
        """
        emit = getattr(self._thread_context, "emit", None) or self._active_emit
        if emit is None:
            return "ERROR: nobody is watching this turn to answer."
        import uuid

        choices = [str(o) for o in (options or []) if str(o).strip()]
        prompt_id = str(uuid.uuid4())
        with self._ask_cv:
            self._ask_answers.pop(prompt_id, None)
            self._ask_pending.add(prompt_id)
        emit("question", {"id": prompt_id, "question": question, "options": choices})
        try:
            with self._ask_cv:
                # The same five minutes a permission prompt gets. Past that the turn has to be
                # able to continue rather than hold the lock forever.
                deadline = time.monotonic() + 300
                while prompt_id not in self._ask_answers:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return "ERROR: no answer — the question timed out."
                    if self._was_stopped(emit):
                        # Stop used to answer permissions only, so a reply stopped at a question
                        # kept every new message out for the rest of its five minutes.
                        return "ERROR: the reply was stopped before the question was answered."
                    self._ask_cv.wait(min(remaining, 0.25))
                return self._ask_answers.pop(prompt_id)
        finally:
            with self._ask_cv:
                self._ask_pending.discard(prompt_id)

    def deliver_answer(self, answer: str, prompt_id: str | None = None) -> None:
        """Record an answer for a pending question and wake the turn waiting on it."""
        with self._ask_cv:
            if prompt_id is None:
                prompt_id = next(iter(self._ask_pending), None)
            # A stale id is ignored rather than applied to whatever is pending now: answering a
            # question that has already timed out must not silently answer the next one.
            if prompt_id is None or prompt_id not in self._ask_pending:
                return
            self._ask_answers[prompt_id] = str(answer)
            self._ask_cv.notify_all()

    def deliver_permission(
        self, answer: str, prompt_id: str | None = None, rule: str | None = None
    ) -> None:
        """Record an answer for a pending permission prompt.

        When `prompt_id` is given it must match the prompt currently awaiting
        an answer; a mismatched/stale id is ignored. When omitted (e.g. an
        internal abort), the answer is applied to whatever prompt is active.

        `answer == "rule"` means "allow, and remember this narrow pattern" —
        the browser's equivalent of the terminal resolver's `rule` choice. The
        rule is session-scoped; persisting it stays an explicit /rules call so
        a single click can't silently edit config on disk.
        """
        if answer == "rule" and rule:
            rules = dict(getattr(self.agent.state, "permission_rules", None) or {})
            allow = list(rules.get("allow") or [])
            # Only accept a rule this prompt actually offered, so a crafted
            # request can't inject an arbitrary standing approval.
            if rule in self._perm_rules.get(prompt_id or "", ()):
                if rule not in allow:
                    allow.append(rule)
                rules["allow"] = allow
                self.agent.state.update(permission_rules=rules)
            else:
                _log.warning("ignoring permission rule that was not offered for this prompt")
            answer = "yes"
        answer = answer if answer in ("yes", "no", "always", "never") else "no"
        with self._perm_cv:
            target = prompt_id or self._perm_id
            if target is None:
                return
            if prompt_id is not None and prompt_id not in self._perm_pending:
                _log.warning("ignoring permission answer for stale/unknown prompt id")
                return
            self._perm_answers[target] = answer
            self._perm_cv.notify_all()

    @property
    def panels_enabled(self) -> bool:
        """Whether the model is invited to draw charts and tables in the page.

        Off means the instructions never reach the prompt, so the model stops
        producing them at all rather than producing them for nobody: only the web
        page renders panels, and the phone strips them out of the reply.
        """
        raw_gw = self.config.get("gateway") if isinstance(self.config, dict) else None
        gw_cfg = raw_gw if isinstance(raw_gw, dict) else {}
        return command_utils.boolean_value(gw_cfg.get("panels", True), True)

    def _composed_suffix(
        self, *, system_prompt: str | None = None, panels: bool | None = None
    ) -> str:
        """Build the live gateway prompt without a per-turn device tail.

        `system_prompt` replaces the user's standing one for a single turn, which is how a chat
        profile takes effect. Passed in rather than assigned onto `self` because saved-session
        turns run concurrently under their own locks — a shared field would let one chat's persona
        leak into another's.
        """
        parts: list[str] = []
        prompt = self._user_system_prompt if system_prompt is None else system_prompt
        if prompt:
            parts.append(prompt)
        style = _RESPONSE_STYLE_PROMPTS.get(self._response_style)
        if style:
            parts.append(style)
        if self.panels_enabled if panels is None else panels:
            parts.append(_HUD_INSTRUCTIONS)
        parts.append(personal_os.system_context())
        parts.append(inbox.system_context())
        parts.append(routines.system_context())
        return "\n\n".join(parts)

    @staticmethod
    def chat_config(session: dict | None) -> dict:
        """A chat's own profile and approval mode, normalised.

        Stored on the session so it travels with the chat: reopening it on the phone, the web page
        or the terminal all find the same setting, and it survives a restart.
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
            "mode": permissions.normalize_mode(raw.get("mode")),
            "profile": {
                "name": str(profile.get("name") or "").strip(),
                "system_prompt": str(profile.get("system_prompt") or "").strip(),
                "temperature": temperature,
                "effort": effort if effort in EFFORT_LEVELS else "",
            },
        }

    @contextlib.contextmanager
    def _chat_settings_applied(self, session: dict, engine, state, *, panels: bool | None = None):
        """Apply a chat's profile and mode for one turn, then put everything back.

        Restoring is not optional. The primary engine and its `AppState` are shared with the
        terminal REPL and the web page, so a chat that ran unrestricted must not leave approvals
        disarmed for the next thing that talks to this gateway. Saved-session turns get their own
        state and engine, but go through the same path so there is only one set of rules.
        """
        config = self.chat_config(session)
        profile = config["profile"]
        previous_panels = getattr(state, "panels_enabled", True)
        previous_temperature = getattr(engine, "temperature", None)
        previous_effort = getattr(state, "effort", None)
        previous_flags = {
            field: getattr(state, field, False) for field in permissions.CHAT_MODES["restricted"]
        }

        # Panels are a property of the *client*, not the chat: only the web page draws them, and
        # the phone strips them out of the reply. A client that says it cannot render them gets a
        # model that is never told about them and is not offered the tool, rather than one that
        # produces charts for nobody.
        if panels is not None:
            state.update(panels_enabled=panels)
        engine.system_suffix = self._composed_suffix(
            system_prompt=profile["system_prompt"] or None,
            panels=panels,
        )
        if profile["temperature"] is not None:
            engine.temperature = profile["temperature"]
        if profile["effort"]:
            state.update(effort=profile["effort"])
        state.update(**permissions.mode_flags(config["mode"]))
        # After the state changes, so the effort dial reaches the prompt it is injected into.
        engine.refresh_system_prompt()
        try:
            yield config
        finally:
            if previous_temperature is not None:
                engine.temperature = previous_temperature
            if previous_effort is not None and profile["effort"]:
                state.update(effort=previous_effort)
            state.update(**previous_flags)
            if panels is not None:
                state.update(panels_enabled=previous_panels)

    def set_chat_config(self, chat_id: str, mode=None, profile=None) -> dict:
        """Pin a profile and/or approval mode to one chat."""
        target = self.session if not chat_id or chat_id == self.session.get("id") else None
        data = target if target is not None else sessions.load(chat_id)
        if not data:
            return {"error": f"chat {chat_id} not found"}

        existing = self.chat_config(data)
        merged = {
            "mode": permissions.normalize_mode(existing["mode"] if mode is None else mode),
            "profile": existing["profile"] if profile is None else profile,
        }
        data["chat_config"] = merged
        normalised = self.chat_config(data)
        data["chat_config"] = normalised
        if target is None:
            sessions.save(data)
        return {"ok": True, "chat_config": normalised}

    def _rebuild_suffix(self) -> None:
        """Refresh the primary gateway engine's live, device-neutral context."""
        # The same setting decides both halves: the instructions in the prompt and
        # whether the tool is offered at all.
        self.agent.state.update(panels_enabled=self.panels_enabled)
        self.engine.system_suffix = self._composed_suffix()
        self.engine.refresh_system_prompt()

    def _setup_widget_action(self) -> None:
        """Wire up the widget_action callback on the engine's tool executor."""
        gw = self

        def widget_action(widget_type: str, title: str, data: dict) -> str | None:
            """Callback for show_widget tool. Emits SSE widget event."""
            emit = getattr(gw._thread_context, "emit", None) or gw._active_emit
            if emit is None:
                return None  # No active stream — tool returns text fallback
            emit("widget", {"type": widget_type, "title": title, "data": data})
            return "emitted"

        self.engine.executor.widget_action = widget_action
        self.engine.executor.ask_user = self.ask_user

    def _refresh_shared_prompts(self) -> None:
        """Refresh both engines after changing their shared AppState."""
        self.engine.refresh_system_prompt()
        if self.agent.engine is not self.engine:
            self.agent.engine.refresh_system_prompt()

    def _apply_shared_runtime_setting(self, key: str, value) -> bool:
        """Apply one global setting to the web and terminal engines."""
        applied = command_utils.apply_runtime_setting(self.agent.state, self.engine, key, value)
        if self.agent.engine is not self.engine:
            applied = (
                command_utils.apply_runtime_setting(self.agent.state, self.agent.engine, key, value)
                or applied
            )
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

    def _persist_command_config(self) -> str | None:
        try:
            _config.save(self.config)
            return None
        except (OSError, TypeError, ValueError) as exc:
            _log.warning("gateway command could not save config", exc_info=True)
            reason = getattr(exc, "strerror", None) or exc
            return f"This works now, but it couldn't be saved ({reason}), so it is gone once Cagentic is closed."

    # -- chats --------------------------------------------------------------

    def _save_current(self, *, allow_empty: bool = False) -> None:
        msgs = [
            m
            for m in self.engine.messages
            if m.get("role") != "system" or SUMMARY_MARKER in str(m.get("content") or "")
        ]
        if not msgs and not allow_empty:
            return  # don't persist empty chats
        self.session["model"] = self._model_spec
        self.session["messages"] = msgs
        sessions.save(self.session)

    def _detach_current_session(self) -> None:
        """Drop the loaded chat without persisting it.

        Every chat switch — `_new_chat_unlocked`, `_load_chat_unlocked`, even `list_chats`
        — begins by flushing the loaded session to disk. A caller that has just removed a
        chat's stored copy therefore has to clear the in-memory one as well, or the very
        next switch writes it straight back and the delete silently undoes itself.
        `_save_current` skips a chat with no messages, so emptying the engine is what makes
        those flushes no-ops.
        """
        self.engine.reset()
        self.session["messages"] = []

    def _interrupt_turn(self, timeout: float = 15.0) -> bool:
        """Abort any in-flight turn and wait for it to finish saving into the
        current session. Chat switching must hold the turn lock — otherwise a
        live turn keeps appending into the freshly swapped-in session and its
        final save writes the old conversation into the new chat.

        Returns True when the lock was acquired (caller must release)."""
        if self._turn_lock.acquire(blocking=False):
            return True  # no turn running
        deadline = time.monotonic() + timeout
        got = False
        while not got and time.monotonic() < deadline:
            # Again and again: a turn that is just beginning has no call to hang up yet, and it
            # clears the engine's flag, which took this Stop with it.
            self._stop(self.engine)
            got = self._turn_lock.acquire(timeout=0.25)
        if got:
            # We own the lock now, so the turn is finished; clear the flag so
            # the next turn can run. If we DIDN'T get the lock the turn is
            # still live — leave the abort flag set so it stops ASAP and
            # don't pretend we interrupted it.
            self.engine._abort_turn = False
        return got

    def end_replies(self, timeout: float = 3.0) -> None:
        """Quitting: stop every reply, and wait until what there is of it is in its chat.

        A process that just ended took along a message whose model was still loading. The locks
        are kept, because nothing may begin any more: a reply's next step would have the model
        loaded again for nobody.
        """
        deadline = time.monotonic() + timeout
        with self._actors_lock:
            actors = list(self._actors.values())
        for actor in actors:
            self._stop(actor["engine"])
        self._interrupt_turn(timeout)
        for actor in actors:
            actor["lock"].acquire(timeout=max(0.0, deadline - time.monotonic()))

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

    def _was_stopped(self, emit) -> bool:
        """Has the turn that talks through *emit* been stopped? For what it waits for besides a
        model, whichever thread that is on."""
        call = self._calls.get(id(emit))
        return call is not None and call.ended

    @contextlib.contextmanager
    def _stoppable(self, engine, emit) -> Iterator[hang_up.Call]:
        """Everything *engine*'s turn asks a model goes over one call, which `_stop` hangs up.

        So does the page by closing the connection. That used to be noticed when something was
        written to it, and a model that is being loaded or reads a long chat writes nothing for
        minutes: a page that was reloaded meanwhile was told "still working on the previous
        message" for as long, about an answer nobody would see. It also makes up for a Stop
        pressed so soon after Send that it got here first, because the page hangs up as well.
        """
        call = hang_up.turns[engine] = self._calls[id(emit)] = hang_up.Call()
        # A Stop left over from the last turn would end this one unseen.
        engine._abort_turn = False
        over = threading.Event()
        gone: Callable[[], bool] | None = getattr(emit, "gone", None)

        def watch() -> None:
            while gone is not None and not over.wait(0.5):
                if gone():
                    self._stop(engine)
                    return

        watcher = threading.Thread(target=watch, name="cagentic-page-watch", daemon=True)
        watcher.start()
        try:
            with hang_up.on(call):
                yield call
        finally:
            over.set()
            watcher.join()  # or it could still stop the turn after this one
            hang_up.turns.pop(engine, None)
            self._calls.pop(id(emit), None)

    def is_busy(self) -> bool:
        """Is a turn in flight, on the main engine or any saved-session actor?

        What anything that would restart the app (an update, say) should ask
        first. Non-blocking and best-effort: a false negative costs at most one
        dropped reply.
        """
        # A restart would kill a model download mid-stream. Ollama keeps the
        # layers, but the user would see their progress bar silently vanish.
        return self._answering() or self.pulls.active() or self.big_pulls.active()

    def _answering(self) -> bool:
        return self._routine_lock.locked() or self._replying()

    def _replying(self) -> bool:
        """Is somebody waiting for a reply, in whichever chat?"""
        if self._turn_lock.locked():
            return True
        with self._actors_lock:
            actors = list(self._actors.values())
        return any(a["lock"].locked() for a in actors)

    def _at_work(self, spec: str) -> bool:
        """Is this very model needed right now, for a reply or for an errand?"""
        # The one the reply began with; another can have been chosen for the next message.
        writing = self.agent.state.active_model_spec if self._active_emit is not None else ""
        with self._actors_lock:
            others = [a["model_spec"] for a in self._actors.values() if a["lock"].locked()]
        others += [errand.model for errand in list(self._errands)]
        return self._model_id(spec) in [self._model_id(m) for m in (writing, *others) if m]

    def _in_use(self, spec: str) -> bool:
        """At work, or learning from the reply it has just written? Then it isn't freed yet."""
        learning = [e.learner.using for e in self._engines()]
        models = [_spec_for(*using) for using in learning if using is not None]
        return self._at_work(spec) or self._model_id(spec) in map(self._model_id, models)

    def _engines(self) -> list:
        with self._actors_lock:
            return [self.engine, *(a["engine"] for a in self._actors.values())]

    def _stop_learning(self) -> None:
        """What a model learns from a chat never keeps anybody waiting for the model."""
        for engine in self._engines():
            engine.learner.stop()

    @contextlib.contextmanager
    def _errand(self, engine, busy: Callable[[], bool]) -> Iterator[hang_up.Call]:
        """What *engine* asks its model on this thread is something nobody sits waiting for.

        *busy* says when it has to wait itself: see `hang_up.Errand`. A cloud model answers
        everybody at once, and there it is an ordinary call.
        """
        spec = self._spec_of(engine)

        def ready() -> bool:
            row, known = self._in_memory(spec)
            return not known or (row.get("state") == "loaded" and not row.get("reload"))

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
        self._stop_learning()
        for errand in list(self._errands):
            if self._model_id(errand.model) == self._model_id(spec):
                errand.make_way()
            else:
                errand.hang_up()  # its next request would push this model out again

    def _end_errands(self, why: str, spec: str = "") -> None:
        """Somebody has decided about the memory, or about *spec* alone, so what goes on unseen
        there is over. Waits until it is, because it can be in the middle of a tool."""
        self._stop_learning()
        ended = [
            errand
            for errand in list(self._errands)
            if not spec or self._model_id(errand.model) == self._model_id(spec)
        ]
        for errand in ended:
            errand.why = why
            errand.hang_up()
        patience = time.monotonic() + 2
        while any(errand in self._errands for errand in ended) and time.monotonic() < patience:
            time.sleep(0.02)

    def list_chats(self) -> list[dict]:
        self._save_current()
        out = []
        for s in sessions.list_all():
            out.append(
                {
                    "id": s["id"],
                    "title": s["title"] if s["title"] not in (None, "", "untitled") else "New chat",
                    "updated_at": s["updated_at"],
                    "turns": s["turns"],
                    "project_id": s.get("project_id", ""),
                    "project": s.get("project"),
                }
            )
        return out

    def render_messages(self, messages: list[dict]) -> list[dict]:
        """Turn stored messages into display items for the web UI."""
        out: list[dict] = []
        visible_users = set(_visible_user_indices(messages))
        for i, m in enumerate(messages):
            role = m.get("role")
            if role == "system":
                continue
            content = (m.get("content") or "").strip()
            if role == "user":
                if i in visible_users:
                    out.append({"role": "user", "content": _display_user_content(m)})
            elif role == "assistant":
                tool_calls = m.get("tool_calls") or []
                tools = [(tc.get("function") or {}).get("name", "?") for tc in tool_calls]
                thinking, content = reasoning.split(content, m.get("thinking") or "")
                plan, _without_plan = _extract_plan(content)
                cleaned = _clean(content)
                if cleaned or tools or thinking or plan:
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
                    if tool_calls:
                        # Rich per-call info (args summary + outcome) so
                        # clients can re-render tool chips after a reload.
                        msg["tool_details"] = _tool_details(tool_calls, messages, i + 1)
                    out.append(msg)
        return out

    def add_page_context(self, text: str) -> dict:
        """Queue browser page context to ride along with the next message.

        Used by the extension's side panel "Add page" button. Held rather than
        sent immediately because context on its own isn't a turn — the user
        still has to say what they want done with it.
        """
        text = (text or "").strip()
        if not text:
            return {"ok": False, "error": "empty context"}
        if len(text) > MAX_PAGE_CONTEXT:
            text = text[:MAX_PAGE_CONTEXT] + "\n…(truncated)"
        with self._context_lock:
            self._pending_context.append(text)
            del self._pending_context[:-4]  # keep the last few, not a backlog
            pending = len(self._pending_context)
        return {"ok": True, "pending": pending}

    def _consume_pending_context(self, message: str) -> str:
        """Prepend and clear any queued page context. Called once per turn."""
        with self._context_lock:
            if not self._pending_context:
                return message
            blocks = list(self._pending_context)
            self._pending_context.clear()
        return "\n\n".join(blocks) + "\n\n" + message

    def search_chats(self, query: str, limit: int = 40) -> dict:
        """Title+content search over saved chats, for the sidebar's search box.

        Reuses `sessions.search` (the same index behind `/search` and
        `--search`) so the three surfaces can't disagree about what matches.
        """
        query = (query or "").strip()
        if not query:
            return {"query": "", "results": []}
        try:
            found = sessions.search(query, limit=limit)
        except Exception:
            _log.warning("chat search failed", exc_info=True)
            return {"query": query, "results": []}
        needle = query.lower()
        results = []
        for data in found:
            if not isinstance(data, dict) or not data.get("id"):
                continue
            results.append(
                {
                    "id": data.get("id"),
                    "title": data.get("title") or "Untitled",
                    "project_id": data.get("project_id"),
                    "snippet": _search_snippet(data.get("messages") or [], needle),
                }
            )
        return {"query": query, "results": results}

    # -- attachments ---------------------------------------------------------

    def save_upload(self, name: str, data_b64: str) -> tuple[dict, int]:
        """Persist a browser upload inside the workspace; return (payload, status).

        Files land under `.cagentic/uploads/<chat-id>/` so the model can reach
        them through the *existing* `@path` mention pipeline — that already
        extracts PDF/DOCX text and, as of this phase, inlines images for vision
        models. Routing uploads through it means one attachment code path
        serves the terminal and the browser instead of two that drift.
        """
        import base64

        from .tools import PathEscapeError, _resolve_contained

        safe = _safe_upload_name(name)
        if not safe:
            return {"error": "invalid file name"}, 400
        try:
            raw = base64.b64decode(data_b64 or "", validate=True)
        except (ValueError, TypeError):
            return {"error": "attachment was not valid base64"}, 400
        if not raw:
            return {"error": "attachment was empty"}, 400
        if len(raw) > MAX_UPLOAD_BYTES:
            limit = MAX_UPLOAD_BYTES // (1024 * 1024)
            return {"error": f"attachment is larger than {limit}MB"}, 413

        chat_id = str(self.session.get("id") or "chat")
        rel = f"{UPLOAD_DIR}/{_safe_upload_name(chat_id) or 'chat'}/{safe}"
        workspace = self.agent.state.workspace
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
            return {"error": f"could not save attachment: {exc}"}, 500

        try:
            # Compare against the RESOLVED workspace: _resolve_contained hands
            # back a realpath, so on macOS (/tmp -> /private/tmp) and anywhere
            # with a symlinked project root the naive relative_to fails and the
            # chip ends up showing an absolute path.
            mention = str(target.relative_to(workspace.resolve())).replace("\\", "/")
        except ValueError:  # pragma: no cover - _resolve_contained guarantees it
            mention = str(target)
        return {
            "ok": True,
            "name": target.name,
            "path": mention,
            "size": len(raw),
            "kind": _upload_kind(target),
        }, 200

    def context_status(self) -> dict:
        """The context meter for the open chat, whether or not a reply is running."""
        with self._model_lock:
            if self._active_emit is None:  # what Ollama said about the model since it was chosen
                self._fit_to_model(self.engine, ask=False)
        return {"id": self.session["id"], **self.engine.context_usage()}

    def current_chat(self) -> dict:
        current = {
            "id": self.session["id"],
            "title": self.session.get("title") or "New chat",
            "model": self._model_spec,
            "messages": self.render_messages(self.engine.messages),
        }
        if self.session.get("project") is not None:
            current["project"] = self.session["project"]
        # So a client can show which profile and approval mode this chat is on without
        # having to remember what it last asked for.
        current["chat_config"] = self.chat_config(self.session)
        return current

    def new_chat(self, project: dict | None = None) -> dict:
        locked = self._interrupt_turn()
        if not locked:
            return {"error": "Cagentic is still working on the previous message."}
        try:
            return self._new_chat_unlocked(project)
        finally:
            self._turn_lock.release()

    def _own_background(self) -> None:
        """What a chat has started in the background tells its result to that chat alone.

        It goes in front of the next message. There was one background for all chats, so that
        could be another chat's, and what a local model had found out was read by the company
        whose model answers there (Dec 2026).
        """
        chat = str(self.session["id"])
        self._backgrounds = {k: b for k, b in self._backgrounds.items() if not b.idle()}
        mine = self._backgrounds.setdefault(chat, BackgroundExecutor(tasks=self.engine.task_graph))
        mine.errand = lambda: self._errand(self.engine, lambda: bool(self._unanswered))
        self.engine.background = self.engine.executor.background = mine

    def _new_chat_unlocked(self, project: dict | None = None) -> dict:
        self._save_current()
        if project is not None:
            project = self.validate_project(project)
        self.session = sessions.make(self._model_spec, project=project)
        self.engine.project_system_prompt = ""
        self.engine.project_context = ""
        self.engine.reset()
        self.engine.session_id = self.session["id"]
        self._own_background()
        self._activate_session_project()
        if project is not None:
            sessions.save(self.session)
        return self.current_chat()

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

    def pin_collama_project(self, project) -> dict:
        """Validate and assign once; callers must hold the turn/switch lock."""
        requested = self.validate_project(project)
        existing = self.session.get("project")
        if existing is not None and existing != requested:
            raise WorkspaceError("session project is immutable", 409)
        if existing is None:
            self.session["project"] = requested
            try:
                self._activate_session_project()
            except Exception:
                self.session["project"] = None
                raise
            sessions.save(self.session)
        else:
            self._activate_session_project()
        return requested

    def _activate_session_project(self) -> None:
        project = self.session.get("project")
        workspace = self._default_workspace
        repository = None
        boundary = None
        context_parts = []
        pid = self.session.get("project_id")
        if pid:
            local_project = projects.load(pid)
            if local_project and local_project.get("context"):
                context_parts.append(local_project["context"])
        if project and project.get("kind") == "gatewayFolder":
            workspace = self.workspace_policy.validate(project.get("value"))
            boundary = workspace
            context_parts.append(
                f"Pinned gateway folder project: {workspace}. Use it as the working directory."
            )
        elif project and project.get("kind") == "repository":
            repository = project.get("value")
            context_parts.append(
                f"Pinned GitHub repository project: {repository}. Use it as the default repository for GitHub operations."
            )
        self.agent.state.update(
            workspace=workspace,
            default_repository=repository,
            workspace_boundary=boundary,
            worktree_stack=[],
        )
        self.engine.project_context = "\n\n".join(context_parts)
        self.engine.refresh_system_prompt()

    def load_chat(self, chat_id: str) -> dict:
        locked = self._interrupt_turn()
        if not locked:
            return {"error": "Cagentic is still working on the previous message."}
        try:
            return self._load_chat_unlocked(chat_id)
        finally:
            self._turn_lock.release()

    def _load_chat_unlocked(self, chat_id: str) -> dict:
        self._save_current()
        with self._actors_lock:
            actor = self._actors.get(chat_id)
            if actor is not None and actor["lock"].locked():
                return {"error": _CHAT_BUSY}
        data = sessions.load(chat_id)
        if not data:
            return {"error": _CHAT_GONE}
        if data.get("project") is not None:
            try:
                data["project"] = self.validate_project(data["project"])
            except WorkspaceError as exc:
                return {"error": f"cannot load chat project: {exc}"}
        chat_model = self._model_for_chat(data.get("model") or "")
        model_error = self._activate_model(chat_model) if chat_model else None
        if model_error:
            return {"error": f"cannot load chat model: {model_error}"}
        self.session = data
        self.engine.load_messages(data.get("messages", []))
        self.engine.session_id = self.session["id"]
        self._own_background()
        # Apply project config if chat belongs to a project
        pid = data.get("project_id", "")
        if pid:
            proj = projects.load(pid)
            if proj:
                self.engine.project_system_prompt = proj.get("system_prompt", "")
                self.engine.project_context = proj.get("context", "")
            else:
                self.engine.project_system_prompt = ""
                self.engine.project_context = ""
        else:
            self.engine.project_system_prompt = ""
            self.engine.project_context = ""
        self._activate_session_project()
        return self.current_chat()

    def delete_chat(self, chat_id: str) -> dict:
        locked = self._interrupt_turn()
        if not locked:
            return {"error": "Cagentic is still working on the previous message."}
        try:
            with self._actors_lock:
                actor = self._actors.get(chat_id)
                if actor is not None and actor["lock"].locked():
                    return {"error": _CHAT_BUSY}
                self._actors.pop(chat_id, None)
            sessions.delete(chat_id)
            # Remove from any project
            for proj in projects.list_all():
                if chat_id in proj.get("chats", []):
                    projects.remove_chat(proj["id"], chat_id)
            if chat_id == self.session.get("id"):
                # This is the chat on screen. Detach it before switching away, or the
                # switch's own save resurrects the rows just deleted.
                self._detach_current_session()
                remaining = self.list_chats()
                # Deleting a chat should not manufacture one. Fall back to the most recent
                # survivor and only start something new when there is nothing left to open.
                if not remaining or "error" in self._load_chat_unlocked(remaining[0]["id"]):
                    self._new_chat_unlocked()
            return {
                "chats": self.list_chats(),
                "current": self.current_chat(),
                "projects": self.list_projects(),
            }
        finally:
            self._turn_lock.release()

    @staticmethod
    def _needs_autotitle(session: dict, messages: list[dict]) -> bool:
        """Return True only before the first authored turn in an unnamed chat."""
        if session.get("title") not in (None, "", "untitled", "New chat"):
            return False
        return not any(m.get("role") == "user" for m in messages)

    @staticmethod
    def _ask_title(client, model: str, msgs: list[dict]) -> str:
        """Ask *model* for a 3-6 word title; "" when it can't give one."""
        convo = "\n".join(f"{m['role']}: {_clean(m.get('content') or '')[:300]}" for m in msgs[:4])
        prompt = (
            "Give this conversation a short title: 3-6 plain words, no "
            "quotes, no trailing punctuation. Reply with the title only.\n\n" + convo
        )
        try:
            # A new chat is named before its first reply starts, so this call is time the user
            # waits through: a local model is asked not to reason about five words first.
            if hasattr(client, "short_answer"):
                reply = client.short_answer(model, prompt)
            else:
                ask = [{"role": "user", "content": prompt}]
                reply = client.chat(model, ask, options={"temperature": 0.2}).get("content")
            return _as_title(_clean(reply or ""))
        except Exception:
            if not hang_up.stopped():
                _log.warning("autotitle: model call failed, falling back", exc_info=True)
            return ""

    def _title_before_reply(self, engine, session: dict, message: str, emit, call) -> bool:
        """Name a new chat and put it in the sidebar before its first reply.

        Mete's call (Dec 21): the title used to be written after the reply, and
        before the stream ended, so on a large local model a finished reply kept
        Stop up for minutes. Now it comes first, from the user's message alone.
        It is no reason to wait long for an answer, though: a model that needs more than
        TITLE_PATIENCE is hung up on, and its chats are named by their first words from then on.
        Not every client's request can be hung up on, so it runs on its own thread while
        this waits for Stop: New chat still answers at once.
        Returns False when the turn was stopped while waiting.
        """
        result: dict[str, str] = {}
        client, model, spec = engine.client, engine.model, self._spec_of(engine)
        # An attachment by its name. Its whole path ended up in the sidebar.
        message = re.sub(rf'@"?{re.escape(UPLOAD_DIR)}/[^/\s]+/([^\s"]+)"?', r"\1", message)
        first = [{"role": "user", "content": message}]
        asking = hang_up.Call()

        def work() -> None:
            with hang_up.on(asking):
                result["title"] = self._ask_title(client, model, first)

        worker = threading.Thread(target=work, name="cagentic-chat-title", daemon=True)
        if spec not in self._slow_to_name:
            worker.start()
        patience = time.monotonic() + TITLE_PATIENCE
        while worker.is_alive() and not call.ended:
            if time.monotonic() > patience:
                self._slow_to_name.add(spec)
                break
            worker.join(0.1)
        asking.hang_up()
        if call.ended:
            return False
        title = result.get("title") or sessions.derive_title(first)
        session["title"] = title
        # Saved with the user's message so the sidebar lists it; the save after
        # the turn replaces this copy with the whole conversation.
        sessions.save({**session, "messages": list(session.get("messages") or []) or first})
        emit("chat_titled", {"id": session.get("id"), "title": title})
        return True

    def rename_chat(self, chat_id: str, title: str) -> dict:
        title = (title or "").strip()
        if chat_id == self.session.get("id"):
            self.session["title"] = title or "New chat"
            self._save_current()
        else:
            data = sessions.load(chat_id)
            if data:
                data["title"] = title or "New chat"
                sessions.save(data)
        return {"chats": self.list_chats()}

    # -- projects ------------------------------------------------------------

    def list_projects(self) -> list[dict]:
        return projects.list_all()

    def create_project(self, name: str, color: str | None = None) -> dict:
        proj = projects.create(name, color)
        return {"project": proj, "projects": self.list_projects()}

    def delete_project(self, project_id: str) -> dict:
        projects.delete(project_id)
        return {"projects": self.list_projects()}

    def rename_project(self, project_id: str, name: str) -> dict:
        proj = projects.rename(project_id, name)
        return {"project": proj, "projects": self.list_projects()}

    def add_chat_to_project(self, project_id: str, chat_id: str) -> dict:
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
        # Also update the session's project_id
        data = sessions.load(chat_id)
        if data:
            data["project_id"] = project_id
            sessions.save(data)
        # If this is the current chat, apply project config
        if self.session.get("id") == chat_id:
            # The open chat lives in memory, and every list/switch flushes that
            # copy back to disk (`_save_current`) — so without this the write
            # above was overwritten at once and filing the open chat did nothing.
            self.session["project_id"] = project_id
            if proj:
                self.engine.project_system_prompt = proj.get("system_prompt", "")
                self.engine.project_context = proj.get("context", "")
            self.engine.refresh_system_prompt()
        return {
            "project": proj,
            "projects": self.list_projects(),
            "chats": self.list_chats(),
        }

    def remove_chat_from_project(self, project_id: str, chat_id: str) -> dict:
        proj = projects.remove_chat(project_id, chat_id)
        data = sessions.load(chat_id)
        if data and data.get("project_id") == project_id:
            data["project_id"] = ""
            sessions.save(data)
        # If this is the current chat, clear project config
        if self.session.get("id") == chat_id:
            # Same in-memory copy as in add_chat_to_project: clear it too, or
            # the next flush files the chat straight back.
            if self.session.get("project_id") == project_id:
                self.session["project_id"] = ""
            self.engine.project_system_prompt = ""
            self.engine.project_context = ""
            self.engine.refresh_system_prompt()
        return {
            "project": proj,
            "projects": self.list_projects(),
            "chats": self.list_chats(),
        }

    def update_project_config(self, project_id: str, system_prompt: str, context: str) -> dict:
        proj = projects.update_config(project_id, system_prompt, context)
        # If the current chat belongs to this project, refresh the system prompt
        if self.session.get("project_id") == project_id:
            self.engine.project_system_prompt = system_prompt
            self.engine.project_context = context
            self.engine.refresh_system_prompt()
        return {"project": proj, "projects": self.list_projects()}

    # -- personal OS --------------------------------------------------------

    def _run_proactive_routine(self, routine: dict) -> str | None:
        """Run one due routine as an unattended agent turn (routine_agent.py).

        Returns None to defer: while a chat turn is running the routine waits
        for the next monitor tick instead of competing with it for the model.
        It used to take the turn lock and, when that was busy, record the
        canned fallback as the day's run — so chatting at 8:00 silently cost
        you the morning plan. It no longer holds the turn lock either: a
        routine that can call tools takes long enough that the user's next
        message would have bounced off "still working" for the whole run. Such a
        message goes first, and the routine carries on after the reply.
        """
        if self._replying() or not self._model_spec:
            return None
        if not self._routine_lock.acquire(blocking=False):
            return None
        try:
            from . import routine_agent, subagent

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
            with self._errand(worker, self._replying) as call:
                try:
                    if self._runs_here(worker):
                        if not self._routine_may_load(str(routine.get("id") or ""), spec):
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
                        )
                except Exception as e:
                    if not call.ended:
                        raise RuntimeError(str(e)) from e
            if run is None or (call.ended and not run.actions):
                if call.why:
                    raise RuntimeError(call.why)
                return None  # a chat needed the memory, or the app is quitting
            run.text = _clean(run.text)
            return run.render()
        finally:
            self._routine_lock.release()

    def _routine_may_load(self, routine: str, spec: str) -> bool:
        """Whether a routine can have its model now: it is in memory, or nothing else is.

        Loading it unseen would push out a model somebody is using, here or in another program.
        That one leaves by itself some time after its last use, so the routine waits for that.
        """
        key = self._model_id(spec)
        inside = [row for row in self.memory_status()["models"] if row["state"] != "error"]
        if not inside or any(self._model_id(row["name"]) == key for row in inside):
            self._routine_waits.pop(routine, None)
            return True
        if time.time() - self._routine_waits.setdefault(routine, time.time()) < ROUTINE_PATIENCE:
            return False
        del self._routine_waits[routine]
        there, wanted = (model_display_name(m)[0] for m in (inside[0]["name"], spec))
        raise RuntimeError(f"{there} stayed in memory, so {wanted} wasn't loaded for it.")

    def get_settings(self) -> dict:
        # Collect models from all configured providers, flattened to one list.
        all_provider_models = _all_models(self.config, cached_only=True)
        models: list[str] = []
        for _provider, mlist in all_provider_models.items():
            models.extend(mlist)
        # Current model shown with provider prefix if cloud.
        current = self._model_spec
        models = list(dict.fromkeys(models))
        if current and current not in models:
            models.insert(0, current)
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
            "model": current,
            "models": models,
            "temperature": self.engine.temperature,
            "tuning": tuning.values(self.config),
            "tuning_defaults": tuning.defaults(),
            "user_name": self.agent.state.user_name or "",
            "stream": self.engine.stream,
            "yolo": self.agent.state.yolo,
            "gateway_port": gateway_port,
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
            "memory_enabled": "memory"
            in set(
                self.agent.state.tool_groups
                if self.agent.state.tool_groups is not None
                else DEFAULT_GROUPS
            ),
            "memory_learn": _learn.enabled(self.config),
            "providers": self._provider_settings(all_provider_models),
            "lan": command_utils.boolean_value(gw_cfg.get("lan", False), False),
            "lan_active": self.lan,
            "lan_url": self.lan_url() if self.lan else "",
            "workspace": str(self.agent.state.workspace),
            "version": __import__("cagentic").__version__,
        }

    # The settings page shows the tool groups by what they let the assistant do,
    # not by their internal names. A group missing from this table still appears
    # (under its own name), so adding one to TOOL_GROUPS cannot hide it.
    _TOOL_GROUP_LABELS: dict[str, tuple[str, str]] = {
        "files": ("Files", "Read, search and edit files in the workspace"),
        "web": ("Web", "Search the web and fetch pages"),
        "shell": ("Shell", "Run commands, each one confined to the workspace"),
        "coding": ("Coding", "Code-aware edits, diffs and project checks"),
        "git": ("Git", "Status, diffs, commits and branches"),
        "github": ("GitHub", "Issues, pull requests and repository files"),
        "workspace": ("Workspaces", "Switch folders and work in isolated copies"),
        "tasks": ("Tasks", "Keep a task list for longer jobs"),
        "planning": ("Planning", "Draft a plan before acting"),
        "subagent": ("Sub-agents", "Hand part of a job to a helper"),
        "teams": ("Teams", "Long-lived teammates with their own inbox"),
        "memory": ("Memory", "Remember things about you between chats"),
        "notes": ("Notes", "Save and search notes and past chats"),
        "reminders": ("Reminders", "Set and manage reminders"),
        "life": ("Goals and calendar", "Goals, deadlines and calendar events"),
        "browser": ("Browser", "See and act in Chrome through the extension"),
        "mcp": ("MCP servers", "Tools from the MCP servers you configured"),
        "interaction": ("Questions", "Ask you a question when a choice is yours"),
        "widgets": ("Charts and tables", "Draw charts, tables and cards in replies"),
        "system": ("System", "Time, diagnostics and environment facts"),
    }

    def _tool_group_settings(self) -> list[dict]:
        active = (
            self.agent.state.tool_groups
            if self.agent.state.tool_groups is not None
            else DEFAULT_GROUPS
        )
        groups = []
        for name, names in TOOL_GROUPS.items():
            label, hint = self._TOOL_GROUP_LABELS.get(name, (name.capitalize(), ""))
            groups.append(
                {
                    "name": name,
                    "label": label,
                    "hint": hint,
                    "tools": len(names),
                    "enabled": name in active,
                }
            )
        return groups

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
                "models": len(models.get("ollama") or []),
            }
        }
        for provider, env in (("openai", "OPENAI_API_KEY"), ("anthropic", "ANTHROPIC_API_KEY")):
            env_key = os.environ.get(env)
            saved = _config.get_value(cfg, f"providers.{provider}.api_key")
            key = env_key or saved
            out[provider] = {
                "configured": bool(isinstance(key, str) and key.strip()),
                "key_hint": self._key_hint(key),
                "from_env": bool(env_key),
                "models": len(models.get(provider) or []),
            }
        base_url = _config.get_value(cfg, "providers.openai.base_url", "")
        out["openai"]["base_url"] = (
            base_url
            if isinstance(base_url, str) and base_url.strip()
            else "https://api.openai.com/v1"
        )
        return out

    # -- model browser --------------------------------------------------------

    def _ensure_ollama_running(self) -> bool:
        """Start a local, installed Ollama that isn't answering, and wait for it.

        A download or a load is where nothing answering has an obvious fix: Ollama's tray app
        quits, or restarts to update itself, in the middle of it.
        """
        from . import desktop

        return desktop.wake_ollama(_build_client(self.config, "ollama")) == ""

    def start_ollama(self) -> str:
        """Start the Ollama this chat uses, for a load, a message or the button on the page.

        Returns "" once it answers, else why it doesn't, as a sentence for a person.
        """
        from . import desktop

        return desktop.wake_ollama(self._ollama_client())

    def _refresh_model_list(self) -> None:
        """Re-ask every provider for its models, so a fresh download shows up."""
        _all_models(self.config, max_age=0)

    def installed_models(self) -> dict:
        """The models on this computer with size and quantization, for the browser.

        `available` and `reason` are about Ollama; Magnitude's models are listed either way. An
        Ollama that is only slow is available, with the models it had and `reason` to say so.
        """
        found = _on_this_computer(self.config)
        big = [{**m, "can_chat": can_chat(m)} for m in found.magnitude]
        if not found.running:
            return {
                "available": False,
                "reason": found.problem,
                "models": big,
                "active": self._model_spec,
            }
        client = _build_client(self.config, "ollama")
        models = []
        for m in found.ollama:
            raw_details = m.get("details")
            details: dict = raw_details if isinstance(raw_details, dict) else {}
            name = str(m.get("name"))
            models.append(
                {
                    "name": name,
                    "size": int(m.get("size") or 0),
                    "modified": m.get("modified_at") or "",
                    "family": details.get("family") or "",
                    "params": details.get("parameter_size") or "",
                    "quant": details.get("quantization_level") or "",
                    "format": details.get("format") or "",
                    # Listed by Ollama but run on its servers, so never in this PC's memory.
                    "remote": bool(m.get("remote_host")),
                    # An embedding model takes up room like any other, but is no use in a chat.
                    "can_chat": can_chat(m),
                    "source": "huggingface"
                    if name.startswith(("hf.co/", "huggingface.co/"))
                    else "ollama",
                    # Ollama's own library only offers what Ollama runs, so it isn't asked.
                    "unsupported": ollama_support.installed_problem(
                        client, name, str(details.get("family") or "")
                    )
                    if name.startswith(("hf.co/", "huggingface.co/"))
                    else "",
                }
            )
        models.sort(key=lambda x: x["modified"], reverse=True)
        # Magnitude keeps no dates, and what somebody fetched for it they fetched on purpose.
        return {
            "available": True,
            "reason": found.problem,
            "models": big + models,
            "active": self._model_spec,
        }

    def model_catalog(self) -> dict:
        """Every model that can be chatted with, grouped by where it runs, for the picker.

        Unlike `installed_models` this never fails as a whole and never waits long: without an
        answer from Ollama its models are the ones it had earlier (`local_problem` says why, and
        `local_available` is False while it isn't running), because the cloud models and the one
        in use still have to be choosable.
        """
        listed = _all_models(self.config, cached_only=True)
        found = _on_this_computer(self.config, hurry=True)
        facts: dict[str, dict] = {m["name"]: m for m in found.magnitude}
        for m in found.ollama:
            raw_details = m.get("details")
            details: dict = raw_details if isinstance(raw_details, dict) else {}
            facts[str(m.get("name"))] = {
                "size": int(m.get("size") or 0),
                "params": details.get("parameter_size") or "",
                "quant": details.get("quantization_level") or "",
                "remote": bool(m.get("remote_host")),
            }

        specs: dict[str, list[str]] = {
            "local": [str(m["name"]) for m in [*found.magnitude, *found.ollama] if can_chat(m)],
            "openai": list(listed.get("openai") or []),
            "anthropic": list(listed.get("anthropic") or []),
        }
        current = self._model_spec
        if current and not any(current in group for group in specs.values()):
            # The model in use always has a row, or the menu would show nothing ticked.
            prefix = current.split(":", 1)[0]
            specs[prefix if prefix in specs else "local"].insert(0, current)

        machine = hardware.detect()
        groups = []
        for group_id, label in _MODEL_GROUP_LABELS:
            rows = []
            for spec in specs[group_id]:
                name, owner = model_display_name(spec)
                bare = re.sub(r"^ollama:", "", spec)
                known = facts.get(bare) or {}
                rows.append(
                    {
                        "spec": spec,
                        "name": name,
                        "owner": owner,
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
                        # Magnitude sizes its own models; the usual rule would call them too big.
                        "fit": ""
                        if group_id != "local" or known.get("remote") or local_models.is_big(bare)
                        else hardware.fit(machine, known.get("size", 0)),
                        "missing": spec == current
                        and self._is_gone(spec, set(facts), ollama_answered=not found.problem),
                    }
                )
            if rows:
                groups.append({"id": group_id, "label": label, "models": rows})
        return {
            "active": current,
            "effort": self.agent.state.effort or "",
            "local_available": found.running,
            "local_problem": found.problem,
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
        from .desktop import _is_local_host

        context = int(tuning.read(self.config, "num_ctx") or hardware.DEFAULT_CONTEXT)
        # With Ollama on another computer, this one's memory says nothing about what fits.
        if not _is_local_host(str(_build_client(self.config, "ollama").host)):
            return hardware.Hardware(elsewhere=True), context
        return hardware.detect(), context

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

    def _models_here(self) -> list[dict]:
        """The installed models of both engines, as far as they say so at once.

        For a page that only marks what is here: it isn't worth waiting for an engine that is slow.
        """
        found: list[dict] = []

        def ask() -> None:
            here = _on_this_computer(self.config, hurry=True)
            found.extend([*here.ollama, *here.magnitude])

        asking = threading.Thread(target=ask, name="cagentic-models-here", daemon=True)
        asking.start()
        asking.join(1.5)
        return list(found)

    def hub_search(self, query: str, sort: str) -> dict:
        try:
            # Three times the rows that are shown: what can't chat is left out and re-uploads of
            # one model fold into a single entry, and a page of thirty must not shrink to a handful.
            found = model_hub.search_hf(query, sort, limit=100)
            return {"results": model_hub.group_repos(found)[:30]}
        except model_hub.HubError as exc:
            return {"error": str(exc), "results": []}

    def hub_files(self, repo: str) -> dict:
        try:
            hw, context = self._computer()
            info = model_hub.repository(repo)
            architecture = info["architecture"]
            about = {"context": context, "longest": info["context_length"]}
            info = local_models.route_quants(
                model_hub.fit_quants(info, hw, architecture=architecture, **about),
                architecture,
                hw,
                {m["name"] for m in self.installed_models()["models"]},
                self.big_pulls.refused,
                **about,
            )
            if info["cannot_chat"]:
                return {**info, "unsupported": info["cannot_chat"], "recommended": ""}
            # What Ollama can't run says nothing about the files Magnitude would.
            ours = {q["model"] for q in info["quants"] if not local_models.is_big(q["model"])}
            client = _build_client(self.config, "ollama")
            info = model_hub.mark_unreadable(
                info,
                lambda model: ollama_support.unreadable(client, model) if model in ours else "",
            )
            problems = [q.get("unsupported") or "" for q in info["quants"]]
            return {
                **info,
                "unsupported": (self._unsupported(architecture) if ours else "")
                # Every file has a problem of its own: then it is the whole model's.
                or (problems[0] if problems and all(problems) else ""),
            }
        except model_hub.HubError as exc:
            return {"error": str(exc), "quants": []}

    def library_search(self, query: str) -> dict:
        return {"results": model_hub.search_library(query, *self._computer())}

    def _unsupported(self, architecture: str) -> str:
        """Why the installed Ollama can't run this kind of model; "" if it can or may."""
        if not architecture:
            return ""
        return ollama_support.why_not(_build_client(self.config, "ollama"), architecture)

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
        isn't here yet, and a second program is only installed after somebody said yes (`setup`).
        """
        try:
            if not local_models.is_big(model):
                entry = self.pulls.start(model, label, anyway)
            elif magnitude.executable() is None and not setup:
                return {"needs_setup": True, "pulls": self.list_pulls()}, 200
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
        if not rows:
            return ""
        if not any(p["completed"] for p in rows):
            lost = "If you quit now, it has to be started again."
        else:
            lost = "If you quit now, what has arrived is deleted."
        if len(rows) > 1:
            names = [f"{p['label']} ({_percent(p)}%)" for p in rows[:3]]
            if len(rows) > 3:
                names.append(f"{len(rows) - 3} more")
            listed = f"{', '.join(names[:-1])} and {names[-1]}"
            return f"{len(rows)} models are still downloading: {listed}. {lost}"
        row = rows[0]
        if not row["completed"]:
            return f"{row['label']} is still downloading. {lost}"
        so_far = f"{fmt_bytes(row['completed'])} of {fmt_bytes(row['total'])}"
        return f"{row['label']} is still downloading: {_percent(row)}%, {so_far}. {lost}"

    def cancel_pull(self, model: str) -> dict:
        (self.big_pulls if local_models.is_big(model) else self.pulls).cancel(model)
        return {"pulls": self.list_pulls()}

    def dismiss_pull(self, model: str) -> dict:
        (self.big_pulls if local_models.is_big(model) else self.pulls).dismiss(model)
        return {"pulls": self.list_pulls()}

    def _pull_with_ollama(self, spec: str, label: str) -> bool:
        """Magnitude won't take this model. Let Ollama have it, if it could run it at all."""
        repo, path = local_models.hub_parts(spec)
        if not repo:
            return False
        info = model_hub.fit_quants(model_hub.hf_files(repo), hardware.detect())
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

        client = self.engine.client
        return client if isinstance(client, OllamaClient) else _build_client(self.config, "ollama")

    def load_model(self, model: str) -> tuple[dict, int]:
        """Start putting a local model in memory; the page follows it in `model_memory.status`."""
        provider, name = _parse_model((model or "").strip())
        big = provider == "magnitude"
        if not (big or provider == "ollama") or re.search(r"[:-]cloud$", name):
            return {"error": "That model runs in the cloud, so there is nothing to load."}, 400
        if not (magnitude.valid_model(name) if big else model_hub.valid_model_name(name)):
            return {"error": "That isn't a valid model name."}, 400
        self._end_errands("Another model was loaded meanwhile.")
        (self.big_memory if big else self.model_memory).load(name)
        return self.memory_status(), 200

    def memory_status(self) -> dict:
        """What is in memory, whichever engine put it there. `available` is about Ollama."""
        status = self.model_memory.status()
        if magnitude.executable() is None:
            return {**status, "big": False}
        rows = [*status["models"], *self.big_memory.rows()]
        return {**status, "big": True, "models": rows, "total": sum(r["size"] for r in rows)}

    def unload_model(self, model: str, everything: bool = False) -> tuple[dict, int]:
        from .ollama_client import OllamaError

        provider, name = _parse_model((model or "").strip())
        big = provider == "magnitude" and magnitude.valid_model(name)
        if not (everything or big) and (
            provider != "ollama" or not model_hub.valid_model_name(name)
        ):
            return {"error": "That isn't a model on this computer."}, 400
        self._end_errands("Its model was unloaded meanwhile.", "" if everything else model)
        try:
            if everything:
                self.big_memory.unload_all()
                self.model_memory.unload_all()
            else:
                (self.big_memory if big else self.model_memory).unload(name)
        except (OllamaError, RuntimeError) as exc:
            return {"error": str(exc)}, 502
        return self.memory_status(), 200

    def _make_room(self, engine: str, hold: Callable[[str], bool] = lambda why: True) -> None:
        """Before a load by *engine*: have the other one free what it holds, as Ollama does among
        its own models, and wait until it has.

        Each engine sizes a model against the memory that is free, and neither can ask the other
        to move over: 12 GB still in Ollama would push most of a big model to the SSD for as long
        as it stays loaded. A model that is answering somebody finishes first, as in Ollama. *hold*
        is told what the load waits for, and says whether it is still wanted.
        """
        other: Any = self.model_memory if engine == "magnitude" else self.big_memory
        asked: set[str] = set()
        answering = False
        patience = time.monotonic() + model_memory.UNLOAD_GRACE
        while hold("reply" if answering else "room"):
            inside = answering = False
            for row in other.rows():
                needed = self._at_work(row["name"])
                if row["state"] not in ("loaded", "loading", "unloading"):
                    continue
                if needed and row["state"] == "loading":
                    continue  # for somebody else's message; waiting for each other would never end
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
            time.sleep(0.1)

    def delete_local_model(self, model: str) -> tuple[dict, int]:
        from .ollama_client import OllamaError

        model = (model or "").strip()
        big = local_models.is_big(model)
        if not (
            magnitude.valid_model(local_models.bare(model))
            if big
            else model_hub.valid_model_name(model)
        ):
            return {"error": "That isn't a valid model name."}, 400

        def remove() -> None:
            if big:
                # Only it knows which files are the model's, so it has to be running.
                if not magnitude.engine.ensure():
                    raise OllamaError("Magnitude, which runs this model, didn't start. Try again.")
                magnitude.engine.delete(local_models.bare(model))
                return
            client = _build_client(self.config, "ollama")
            # Ollama deletes the files without freeing the model first, and Windows won't
            # remove a file a running model still has open.
            self.model_memory.free(model)
            client.delete_model(model)

        try:
            changed, status = self._delete_model(model, remove)
        except (OllamaError, RuntimeError) as exc:
            return {"error": str(exc)}, 502
        if status != 200:
            return changed, status
        return {**self.installed_models(), "settings": self.get_settings(), **changed}, 200

    @staticmethod
    def _model_id(spec: str) -> str:
        """One key per model: "qwen3", "ollama:qwen3" and "qwen3:latest" are the same one."""
        provider, name = _parse_model((spec or "").strip())
        return model_memory.model_key(name) if provider == "ollama" else f"{provider}:{name}"

    def _delete_model(self, spec: str, remove: Callable[[], None]) -> tuple[dict, int]:
        """Delete a local model with *remove*, switching to another if it is the selected one.

        Only a reply being written counts as "in use". Until Dec 2026 being the selected model
        did, and one always is, so somebody with a single model could never delete it. The turn
        lock is held throughout, so no message can start on a model that is going away.
        """
        key = self._model_id(spec)
        busy = {"error": "This model is writing a reply. Stop it or let it finish, then delete."}
        selected = key == self._model_id(self._model_spec)
        if selected and not self._turn_lock.acquire(blocking=False):
            return busy, 409
        try:
            with self._actors_lock:
                mine = {
                    k: a for k, a in self._actors.items() if self._model_id(a["model_spec"]) == key
                }
                if any(a["lock"].locked() for a in mine.values()):
                    return busy, 409
                for chat_id in mine:
                    del self._actors[chat_id]
            self._end_errands("Its model was deleted meanwhile.", spec)
            remove()
            if not selected:
                return {}, 200
            following = self._model_after(key)
            if following:
                error = self.set_model(following).get("error")
                if error:
                    _log.warning("switching to %s after a delete: %s", following, error)
            else:
                self._select_no_model()
            return {"switched": True, "model": self._model_spec}, 200
        finally:
            if selected:
                self._turn_lock.release()
            self._refresh_model_list()

    def _model_after(self, deleted: str) -> str:
        """The model to select once *deleted* is gone, or "" when no other is on this computer.

        Never a cloud one: that would send the next message off this computer, and maybe bill
        for it, because of a delete.
        """
        # From the list people see: Magnitude also knows the files in Ollama's folder, and
        # picking its copy would select a model that no list shows.
        models = [
            m["name"]
            for m in self.installed_models()["models"]
            if m["can_chat"] and not (m.get("remote") or m["unsupported"])
        ]
        # The engine that ran the deleted one first: it is already going.
        models.sort(key=lambda m: local_models.is_big(m) != local_models.is_big(deleted))
        return next((m for m in models if self._model_id(m) != deleted), "")

    def _select_no_model(self) -> None:
        """The last model is gone. An empty choice is one the app opens with, where the deleted
        one's name would only fail."""
        with self._model_lock:
            self._model_spec = self.agent.model = ""
            if self._active_emit is None:
                self._use_chosen_model()
        self.config["model"] = ""
        self._persist_command_config()

    @property
    def model(self) -> str:
        """The chosen model's spec, "" while there is none."""
        return self._model_spec

    def choose_first_model(self, spec: str) -> bool:
        """Choose *spec* if there is no model yet. Whoever asked for one meanwhile was first."""
        with self._model_lock:
            if self._model_spec or not spec:
                return False
            return not self.set_model(spec).get("error")

    def _model_for_chat(self, spec: str) -> str:
        """A saved chat's own model, or the selected one if its model has been deleted.

        The same without a key for it: the chat can still be read, and go on with another model.
        """
        spec = str(spec or "").strip()
        if not spec or self._model_id(spec) == self._model_id(self._model_spec):
            return self._model_spec
        provider, name = _parse_model(spec)
        if provider in _PROVIDER_NAMES:
            try:
                _build_client(self.config, provider)
            except MissingKeyError:
                return self._model_spec
        if provider == "magnitude":
            known = [m["id"] for m in magnitude.engine.known_models()]
            return spec if name in known else self._model_spec
        if provider != "ollama":
            return spec
        key = self._model_id(spec)
        cached = _all_models(self.config, cached_only=True).get("ollama") or []
        if any(self._model_id(m) == key for m in cached):
            return spec
        try:
            names = _build_client(self.config, "ollama").list_models()
        except Exception:
            return spec  # Ollama is down: that says nothing about the model
        return spec if any(self._model_id(m) == key for m in names) else self._model_spec

    # -- pairing ------------------------------------------------------------

    BACKUP_CHECK_SECONDS = 6 * 3600

    def _start_backups(self) -> None:
        """Daily database copies while the app runs (storage.maybe_backup).

        Its own thread rather than the proactive monitor's, because the monitor
        can be switched off and backups shouldn't go with it. Checks every few
        hours; the copy itself happens at most once a day. What model downloads cut off
        by a quit or a power cut left behind is cleared on the same round.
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
            "address": self.lan_url(),
            "lan": self.lan,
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
        self, supplied: str, client: str = "", device_name: str = ""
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
        supplied = "".join(ch for ch in str(supplied) if ch.isdigit())
        client = str(client or "")
        with self._pair_lock:
            expired = self._pair_code is None or time.monotonic() > self._pair_expires_at
            if expired:
                self._pair_code = None
                return {"error": "no pairing is in progress; run /token on the computer"}, 409
            if self._pair_attempts_by_client.get(client, 0) >= self.PAIR_MAX_ATTEMPTS:
                return {"error": "too many attempts; run /token on the computer again"}, 429
            self._pair_attempts += 1
            tries = self._pair_attempts_by_client.get(client, 0) + 1
            self._pair_attempts_by_client[client] = tries
            if self._pair_attempts > self.PAIR_MAX_TOTAL_ATTEMPTS:
                self._pair_code = None
                return {"error": "too many attempts; run /token on the computer again"}, 429
            if not secrets.compare_digest(supplied, str(self._pair_code)):
                remaining = self.PAIR_MAX_ATTEMPTS - tries
                _log.warning("rejected an incorrect pairing code")
                return {"error": f"that code is not right ({remaining} tries left)"}, 403
            self._pair_code = None
            self._pair_expires_at = 0.0
        token, device = paired_devices.pair(device_name)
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

    def lan_url(self) -> str:
        """The address a phone should use, rather than the loopback one."""
        from .discovery import local_ipv4

        address = local_ipv4()
        if address is None:
            return self.url()
        return f"http://{address}:{self.port}"

    def abort_generation(self) -> None:
        """Abort the current streaming generation."""
        self._stop(self.engine)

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
        if "temperature" in data:
            try:
                raw_temperature = data["temperature"]
                if isinstance(raw_temperature, bool):
                    raise ValueError
                t = float(raw_temperature)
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
            default_temperature = float(_config.default("temperature"))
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
        if "yolo" in data:
            enabled = incoming_bool("yolo")
            if enabled is not None:
                self.agent.state.update(yolo=enabled)
                cfg["yolo"] = enabled
        if "gateway_port" in data:
            try:
                raw_port = data["gateway_port"]
                if isinstance(raw_port, bool):
                    raise ValueError
                port = int(raw_port)
                if 1 <= port <= 65535:
                    _config.set_value(cfg, "gateway.port", port)
            except (TypeError, ValueError):
                _log.warning("ignoring invalid gateway_port %r", data.get("gateway_port"))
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
                _config.set_value(cfg, "gateway.panels", enabled)
                # The instructions live in the system prompt, so the change only takes
                # effect once that prompt is rebuilt.
                self._rebuild_suffix()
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
        providers_changed = False
        if "ollama_host" in data:
            error = self._update_ollama_host(data["ollama_host"])
            if error:
                errors.append(error)
            else:
                providers_changed = True
        for provider in ("openai", "anthropic"):
            field = f"{provider}_api_key"
            if field not in data:
                continue
            raw_key = data[field]
            if raw_key is not None and not isinstance(raw_key, str):
                errors.append(f"{field} must be text")
                continue
            # Empty removes the saved key. The key is stored and never sent back.
            key = (raw_key or "").strip() or None
            if key and (len(key) > 512 or any(ch.isspace() for ch in key)):
                errors.append("That doesn't look like an API key.")
                continue
            _config.set_value(cfg, f"providers.{provider}.api_key", key)
            providers_changed = True
        if "openai_base_url" in data:
            base_url = str(data.get("openai_base_url") or "").strip()
            if not base_url:
                base_url = "https://api.openai.com/v1"
            if urlparse(base_url).scheme in ("http", "https") and urlparse(base_url).netloc:
                _config.set_value(cfg, "providers.openai.base_url", base_url.rstrip("/"))
                providers_changed = True
            else:
                errors.append("The OpenAI base URL must start with http:// or https://")
        if providers_changed:
            # Ask every provider again, so a new key's models are in the picker by
            # the time this request returns rather than a minute later.
            self._refresh_model_list()
            self._use_new_key()
        save_error = self._persist_command_config()
        if save_error:
            errors.append(save_error)
        result = self.get_settings()
        if errors:
            result["error"] = "; ".join(dict.fromkeys(errors))
        return result

    def _update_tuning(self, changes: object) -> list[str]:
        """Save and apply the Settings > Tuning dials: ``{name: value}``, None for automatic."""
        if not isinstance(changes, dict):
            return ["tuning must map a setting to its value"]
        errors: list[str] = []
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
            self._apply_shared_runtime_setting(dial.key, tuning.read(self.config, dial.name))
        return errors

    def tuning_status(self) -> dict:
        """What the active local model allows, and how it is loaded right now.

        This is what makes the dials more than guesses: the longest context the
        model supports, how many layers it has, the values its author set, and
        whether it currently fits on the graphics card.
        """
        provider, name = _parse_model(self._model_spec)
        if provider != "ollama" or not name:
            return {"local": False, "model": name}
        from .ollama_client import _is_apple_silicon

        client = _build_client(self.config, "ollama")
        return {
            "local": True,
            "unified": _is_apple_silicon(),
            "model": name,
            "limits": client.model_limits(name),
            "loaded": client.model_vram_status(name),
        }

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
                    "kind_label": _memory.KINDS.get(m.kind, m.kind),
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

    def memory_update(self, data: dict) -> dict:
        from . import memory as _memory

        try:
            _memory.update(str(data.get("id") or ""), str(data.get("text") or ""))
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
        for client in {id(c): c for c in (self.agent.client, self.engine.client)}.values():
            if isinstance(client, OllamaClient):
                client.host = host
        return None

    def delete_all_chats(self) -> dict:
        """Delete every saved chat and start a fresh one. There is no undo."""
        locked = self._interrupt_turn()
        if not locked:
            return {"error": "Cagentic is still working on the previous message."}
        try:
            with self._actors_lock:
                if any(actor["lock"].locked() for actor in self._actors.values()):
                    return {"error": "a chat is busy in another request"}
                self._actors.clear()
            # Detach the chat on screen first, or the save that precedes opening a
            # new one would write it straight back (the same trap delete_chat avoids).
            self._detach_current_session()
            removed = 0
            for entry in sessions.list_all():
                chat_id = entry["id"]
                if sessions.delete(chat_id):
                    removed += 1
                for proj in projects.list_all():
                    if chat_id in proj.get("chats", []):
                        projects.remove_chat(proj["id"], chat_id)
            self._new_chat_unlocked()
            return {
                "removed": removed,
                "chats": self.list_chats(),
                "current": self.current_chat(),
                "projects": self.list_projects(),
            }
        finally:
            self._turn_lock.release()

    def export_chats(self) -> dict:
        """Every saved chat as one JSON document, for the settings page's export."""
        self._save_current()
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
                        {"role": m["role"], "content": text}
                        for m in session.get("messages") or []
                        if (text := _exported(m))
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
    _EXPORT_SKIP = frozenset({paired_devices.NAMESPACE})

    def export_everything(self) -> dict:
        """The whole local store as one document (Settings > Data > Export everything).

        "Export chats" covered conversations only; memories, goals, calendar,
        inbox, tasks and notes had no way out but copying the database (audit
        gap 7). Every secret-named field is dropped, so the file carries no
        passwords or keys, and settings come with their secrets masked.
        """
        from . import notes as _notes
        from . import storage as _storage

        self._save_current()

        def scrub(value):
            if isinstance(value, dict):
                return {k: scrub(v) for k, v in value.items() if not _config.is_secret_key(str(k))}
            if isinstance(value, list):
                return [scrub(v) for v in value]
            return value

        notes_out: dict[str, str] = {}
        try:
            for path in sorted(_notes.notes_dir(create=False).glob("*.md")):
                try:
                    notes_out[path.stem] = path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
        except OSError:
            pass
        return {
            "app": "Cagentic",
            "kind": "everything",
            "version": __import__("cagentic").__version__,
            "exported_at": int(time.time()),
            "store": scrub(_storage.export_all(exclude=self._EXPORT_SKIP)),
            "notes": notes_out,
            "settings": _config.redact_secrets(self.config),
        }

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
    )
    _ERASE_FILES = ("reminders.json", "history")

    def erase_all_data(self) -> dict:
        """Delete every chat, memory, note, skill, task, goal, event, inbox item,
        routine, paired device and backup on this computer (audit gap 8).

        "Delete all chats" removed chats only, and the uninstaller leaves the
        folder behind, so there was no one place to start over from.
        """
        import shutil

        from . import storage as _storage

        locked = self._interrupt_turn()
        if not locked:
            return {"error": "Cagentic is still working on the previous message."}
        try:
            with self._actors_lock:
                if any(actor["lock"].locked() for actor in self._actors.values()):
                    return {"error": "a chat is busy in another request"}
                self._actors.clear()
            self._detach_current_session()
            root = _config.config_dir()
            failed: list[str] = []
            # Files first: the JSON mirrors would otherwise be migrated straight
            # back into the database the next time something lists them.
            for name in self._ERASE_DIRS:
                target = root / name
                if target.exists():
                    shutil.rmtree(target, ignore_errors=True)
                    if target.exists():
                        failed.append(name)
            for name in self._ERASE_FILES:
                target = root / name
                try:
                    target.unlink()
                except FileNotFoundError:
                    pass
                except OSError:
                    failed.append(name)
            # The log is held open by its handler (and Windows won't unlink an
            # open file), so empty it in place instead.
            for log in (root / "logs").glob("*.log*") if (root / "logs").is_dir() else ():
                try:
                    with open(log, "w", encoding="utf-8"):
                        pass
                except OSError:
                    failed.append(f"logs/{log.name}")
            removed = _storage.erase_all()
            paired_devices.forget_cache()
            self._new_chat_unlocked()
            if failed:
                _log.warning("erase left behind: %s", ", ".join(failed))
            return {
                "removed": removed,
                "left_behind": failed,
                "chats": self.list_chats(),
                "current": self.current_chat(),
                "projects": self.list_projects(),
            }
        finally:
            self._turn_lock.release()

    def set_model(self, model: str) -> dict:
        """Switch the active model instantly (used by the header dropdown).

        Accepts plain model names (Ollama) or 'provider:model' strings
        (e.g. 'openai:gpt-4o', 'anthropic:claude-opus-4-8').
        """
        model = (model or "").strip()
        if not model:
            return {"model": self._model_spec}
        error = self._activate_model(model)
        if error:
            return {"error": error, "model": self._model_spec}
        self.config["model"] = self._model_spec
        save_error = self._persist_command_config()
        if save_error:
            return {"error": save_error, "model": self._model_spec}
        if self._active_emit is not None and not self._waiting:
            # The reply on screen is still the other model's, so the page can say from when on.
            return {"model": self._model_spec, "after_reply": True}
        return {"model": self._model_spec}

    def _activate_model(self, model_spec: str) -> str | None:
        """Choose a model, which answers from the next message on."""
        model_spec = str(model_spec or "").strip()
        provider, model_name = _parse_model(model_spec)
        if not model_name:
            return "model name is required"
        try:
            new_client = _build_client(self.config, provider)
        except RuntimeError as exc:
            return client_problem(provider, exc)
        with self._model_lock:
            self.agent.client = self.agent.engine.client = new_client
            self.agent.model = model_name
            self._model_spec = model_spec if provider != "ollama" else model_name
            if self._active_emit is None:
                self._use_chosen_model()
        return None

    def _use_new_key(self) -> None:
        """Give the chosen cloud model the key and address that were just saved.

        Its client kept the ones it was made with until the app was restarted: a corrected key
        went on being refused, and a removed one went on being used (Dec 2026).
        """
        with self._actors_lock:  # these hold a client of their own
            self._actors = {k: a for k, a in self._actors.items() if a["lock"].locked()}
        # Without its key at the start the app runs without a model, and the choice is still there.
        chosen = self._model_spec or str(self.config.get("model") or "")
        if _parse_model(chosen)[0] not in _PROVIDER_NAMES:
            return
        if self._activate_model(chosen) is None:
            self.start_problem = ""
            return
        if not self._model_spec:
            return
        # Without a key none of its models can answer, as if this one had been deleted.
        following = self._model_after(self._model_spec)
        if not following or self.set_model(following).get("error"):
            self._select_no_model()

    def _use_chosen_model(self) -> None:
        """Give the chat's engine the chosen model.

        Only between replies (`_begin_reply`, `_end_reply`). A choice used to go through at once:
        a reply that was using tools carried on with the new model after its next one, and what
        the first model couldn't do was saved as the second one's shortcoming (Dec 2026).
        """
        before = str(self.agent.state.active_model_spec or "")
        if self.engine.client is self.agent.client and before == self._model_spec:
            self.engine.model = self.agent.model
            return
        if _sent_to(self._model_spec) not in ("", _sent_to(before)):
            # The pass that looks for something to remember reads what was said since the last
            # one. Left to the new model, a private chat with a local one went to a company
            # when New chat was pressed (Dec 2026). The model that was told can still do it.
            self.engine.maybe_learn(ending=True)
            self.engine.learner.restart(self.engine.messages)
        self.engine.client = self.agent.client
        self.engine.model = self.agent.model
        self.agent.state.update(active_model_spec=self._model_spec)
        self._fit_to_model(self.engine, ask=False)
        self._refresh_shared_prompts()

    @staticmethod
    def _spec_of(engine) -> str:
        """The model that answers in *engine*, which another choice doesn't change meanwhile."""
        return str(engine.state.active_model_spec or engine.model or "")

    @staticmethod
    def _fit_to_model(engine, *, ask: bool = True) -> None:
        """Have *engine* offer its tools in the way its model can take them.

        Named in the instructions instead of defined beside them when the model doesn't know
        tools: it refuses the whole message over them. And when the definitions leave no room for
        the chat: they are 4,400 tokens of what may be 8,000, where the names are a hundred.
        """
        native = takes_tools(Gateway._spec_of(engine), engine.config or {}, ask=ask)
        if native:
            window = engine.context_window()
            fixed = approx_schema_tokens(engine._tool_schemas()) + approx_tokens(
                [m for m in engine.messages if m.get("role") == "system"]
            )
            native = window - fixed >= max(2048, window // 4)
        if native != engine.state.tools_enabled:
            engine.state.update(tools_enabled=native)
            engine.refresh_system_prompt()

    def _begin_reply(self, emit: Any) -> None:
        with self._model_lock:
            self._active_emit = emit
            self._use_chosen_model()
        self._thread_context.emit = emit

    def _end_reply(self) -> None:
        with self._model_lock:
            self._active_emit = None
            self._thread_context.emit = None
            self._use_chosen_model()  # another one may have been chosen meanwhile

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

    def bootstrap(self) -> dict:
        settings = self.get_settings()
        return {
            "version": __import__("cagentic").__version__,
            "user_name": self.agent.state.user_name,
            "model": self._model_spec,
            "chats": self.list_chats(),
            "current": self.current_chat(),
            "settings": settings,
            "projects": self.list_projects(),
            # The composer lists these when "/" is typed, from the same catalogue
            # _handle_cmd answers to.
            "commands": [
                {"name": name, "args": args, "hint": hint} for name, args, hint in GATEWAY_COMMANDS
            ],
            # Collama-compat keys, kept for existing API clients.
            "workspace": str(self.agent.state.workspace),
            "effort": getattr(self.agent.state, "effort", "medium"),
            "yolo": self.agent.state.yolo,
            "models": settings.get("models") or [],
        }

    # -- Collama-compat surface (alternate paths/shapes) ---------------------

    def set_workspace(self, path: object) -> dict:
        p = self.workspace_policy.validate(path)
        self._default_workspace = p
        self._activate_session_project()
        try:
            self.engine.refresh_system_prompt()
        except Exception:
            _log.warning("failed to refresh prompt after workspace switch", exc_info=True)
        return {"ok": True, "workspace": str(p.resolve())}

    def browse_workspace(self, path: str) -> dict:
        return self.workspace_policy.browse(path)

    def begin_collama_turn(self, project) -> None:
        """Preflight a Collama turn while retaining the turn lock for streaming."""
        if not self._turn_lock.acquire(blocking=False):
            raise WorkspaceError("Cagentic is still working on the previous message.", 409)
        try:
            if project is None and self.session.get("project") is None:
                raise WorkspaceError("a project is required for Collama requests")
            if project is not None:
                self.pin_collama_project(project)
            else:
                self._activate_session_project()
        except Exception:
            self._turn_lock.release()
            raise

    def compact_context(
        self, session_id: str, project, threshold: object = 0.90
    ) -> tuple[dict, int]:
        """Atomically compact one pinned Collama session."""
        if not self._turn_lock.acquire(blocking=False):
            return {"error": "session is busy; try compaction again after the turn finishes"}, 409
        actor_lock = None
        actor_lock_acquired = False
        try:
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

            is_current = session_id == self.session.get("id")
            target: dict | None
            actor: dict | None = None
            if is_current:
                target = dict(self.session)
                working = [dict(message) for message in self.engine.messages]
            else:
                actor = self._session_actor(session_id)
                if actor is None:
                    # Reserve 404 for clients probing an unsupported endpoint.
                    return {"error": f"session {session_id!r} does not exist"}, 400
                actor_lock = actor["lock"]
                if not actor_lock.acquire(blocking=False):
                    return {"error": "session is busy"}, 409
                actor_lock_acquired = True
                target = actor["session"]
                working = [dict(message) for message in actor["engine"].messages]

            assert target is not None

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
            before = count_messages(working, target_model)
            report = auto_compact(
                working,
                max_tokens=max_tokens,
                keep_recent=6,
                summarize_with_model=lambda older: self._summarize_compaction(older, target_model),
            )
            after = count_messages(working, target_model) if report.triggered else before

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
                if is_current:
                    self.session = target
                    self.engine.messages = working
                else:
                    assert actor is not None
                    actor["engine"].messages = working

            return {
                "id": target["id"],
                "messages": self.render_messages(working),
                "before": before,
                "after": after,
                "usage": {"input": after},
                "project": requested_project,
            }, 200
        finally:
            if actor_lock is not None and actor_lock_acquired:
                actor_lock.release()
            self._turn_lock.release()

    def _summarize_compaction(self, older: list[dict], model_spec: str) -> str | None:
        """Create a durable handoff summary using the session's provider."""
        provider, model_name = _parse_model(model_spec)
        client = (
            self.engine.client
            if model_spec == self._model_spec
            else _build_client(self.config, provider)
        )
        if not local_models.in_memory(client, model_name):
            return None  # it isn't worth pushing out the model in use; the plain summary will do
        transcript = json.dumps(normalize_messages_for_api(older), ensure_ascii=False, default=str)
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

        state = self.agent.state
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

        repo = repo or self.agent.state.default_repository or ""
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

        repo = str(data.get("repo") or self.agent.state.default_repository or "")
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

    def edit_and_resend(self, index: int, message: str, emit) -> None:
        """Truncate history after the *index*-th user message, replace its text
        with *message*, and re-run the turn from that point."""
        # Like delete_message and the other history-mutators, interrupt any
        # in-flight turn first so it can't keep appending into the history we
        # are about to rewrite.
        if not self._interrupt_turn():
            emit("error", {"text": "Cagentic is still working on the previous message."})
            return
        # Find user messages in the engine's message list
        user_indices = _visible_user_indices(self.engine.messages)
        if index < 0 or index >= len(user_indices):
            self._turn_lock.release()
            emit("error", {"text": f"invalid message index {index}"})
            return
        target = user_indices[index]
        # Truncate to before the target user message so submit_message adds it fresh
        self.engine.messages = self.engine.messages[:target]
        self._run_on_main(message, message, emit)

    def delete_message(self, index: int) -> dict:
        """Delete the *index*-th user message and everything after it."""
        locked = self._interrupt_turn()
        if not locked:
            return {"error": "Cagentic is still working on the previous message."}
        try:
            user_indices = _visible_user_indices(self.engine.messages)
            if index < 0 or index >= len(user_indices):
                return {"error": f"invalid message index {index}"}
            target = user_indices[index]
            # Truncate everything from this user message onward
            self.engine.messages = self.engine.messages[:target]
            self._save_current()
            return self.current_chat()
        finally:
            self._turn_lock.release()

    def run_turn(
        self, message: str, emit, prelocked: bool = False, panels: bool | None = None
    ) -> None:
        if not prelocked and not self._turn_lock.acquire(blocking=False):
            emit("error", {"text": "Cagentic is still working on the previous message."})
            return
        self._run_on_main(self._consume_pending_context(message), message, emit, panels)

    def _run_on_main(self, message: str, shown: str, emit, panels: bool | None = None) -> None:
        """A turn of the chat that is open, for a caller that holds the turn lock; it is released
        here."""
        try:
            self._begin_reply(emit)
            self._answer(self.engine, self.session, message, shown, emit, panels)
        finally:
            try:
                self._end_reply()
                self._save_current()
            except Exception:
                _log.warning("failed to finish a turn", exc_info=True)
            self._turn_lock.release()
            self.model_memory.reply_over()

    def _in_memory(self, spec: str) -> tuple[dict, bool | None]:
        """What the model menu says about a local model ({} when it isn't in memory), and whether
        its engine tells at all: None while it is only slow to say."""
        big = local_models.is_big(spec)
        status = {} if big else self.model_memory.status()
        rows = self.big_memory.rows() if big else status["models"]
        key = self._model_id(spec)
        row = next((r for r in rows if self._model_id(r["name"]) == key), {})
        if big or status["ollama"] != "slow":
            return row, True
        return row, None if self.model_memory.still_asking() else False

    def _bring_in_model(self, engine, emit, call: hang_up.Call) -> None:
        """Have this turn's local model in memory before anything is asked of it.

        Asked while it isn't, its engine loads it first and says nothing until that is done:
        minutes for a model bigger than the graphics card. Until Dec 2026 the page said "Thinking"
        all that time, and a model that can't be loaded was tried twice, for the chat's name and
        for the reply. So it is loaded the way the Load button does it: once, where the model menu
        shows it and can cancel it, and with the reason when it fails. The page is told with
        `model` events. Raises _NoReply when no answer will come.
        """
        spec = waiting = began = ""
        told: dict[str, Any] = {}

        def tell(state: str, waits_for: str = "", size: int = 0) -> None:
            nonlocal told
            name = model_display_name(spec)[0]
            now: dict[str, Any] = {"state": state, "waits_for": waits_for, "model": spec}
            now["name"] = name
            now["size"] = size or (told.get("size", 0) if told.get("model") == spec else 0)
            if now != told:
                told = now
                emit("model", dict(now))

        try:
            while not call.ended:
                if engine is self.engine:
                    # Somebody tired of waiting picks another model, and wants the answer from
                    # that. Under the lock, or it could be the one with the client of the other.
                    with self._model_lock:
                        self._use_chosen_model()
                chosen = self._spec_of(engine)
                if chosen != spec:
                    if began:
                        self._stop_loading(began)
                    spec, waiting, began = chosen, "", ""
                    if not spec:
                        raise _NoReply(NO_MODEL)
                    if not self._runs_here(engine):
                        break
                    if not isinstance(call, hang_up.Errand):
                        self._go_first(spec)
                row, known = self._in_memory(spec)
                state = row.get("state", "")
                if state == "loaded" and (waiting or not row.get("reload")):
                    break
                if known is False and not row:
                    break  # a server that doesn't say what is loaded: just ask the model
                if waiting and state == "error":
                    raise _NoReply(row["error"])
                if waiting and known and not row:
                    name = model_display_name(spec)[0]
                    raise _NoReply(f"Loading {name} was cancelled, so there is no answer.")
                if state == "loading":
                    waiting = spec
                    tell("loading", row.get("waits_for") or "", row.get("file_size") or 0)
                elif not waiting and (known or row):
                    waiting = began = spec
                    self._memory_of(spec).load(_parse_model(spec)[1])
                    continue
                call.wait(1.0 if local_models.is_big(spec) else 0.25)
        except _ClientGone:
            call.hang_up()  # nobody is left to read an answer
            raise
        finally:
            if call.ended and began:
                self._stop_loading(began)
        if call.ended:
            return
        if began and not local_models.is_big(spec):
            engine.client.use_briefly(engine.model)  # also when a Stop comes before the reply
        if told:
            tell("ready")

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

    def _stop_loading(self, spec: str) -> None:
        try:
            self._memory_of(spec).unload(_parse_model(spec)[1])
        except Exception:
            _log.warning("could not stop loading %s", spec, exc_info=True)

    def _answer(
        self, engine, session: dict, message: str, shown: str, emit, panels: bool | None = None
    ) -> None:
        """One message and its reply, the same whichever way it was sent.

        *shown* is what the person typed; *message* can carry more, for the model. However this
        ends, the message and what was written of the reply stay in the chat.
        """
        taken = completed = False
        partial = _PartialReply()
        self._unanswered.add(id(engine))
        with self._stoppable(engine, emit) as call:
            try:
                if engine is self.engine:
                    # Refresh the user's live goals/calendar context before every turn.
                    self._rebuild_suffix()
                nameless = self._needs_autotitle(session, engine.messages)
                self._waiting = engine is self.engine
                try:
                    self._bring_in_model(engine, emit, call)
                finally:
                    self._waiting = False
                if call.ended:
                    return
                own_session = getattr(engine.client, "_session", None)
                if own_session is not None:  # a cloud model's: its requests end with a Stop, too
                    hang_up.listen(own_session)
                # Inside the turn lock, so the chat's own profile and approval mode apply to this
                # turn and are put back before anything else uses the shared engine.
                with self._chat_settings_applied(session, engine, engine.state, panels=panels):
                    self._fit_to_model(engine)
                    if nameless and not self._title_before_reply(
                        engine, session, shown, emit, call
                    ):
                        return
                    blind = "vision" not in (
                        abilities(self._spec_of(engine), self.config) or ["vision"]
                    )
                    before = engine.messages[-1:]
                    for ev in engine.submit_message(message, display_prompt=shown):
                        # The first event comes just before the message is in the chat.
                        taken = taken or ev.kind != "user"
                        if ev.kind in _FIRST_WORDS:
                            self._unanswered.discard(id(engine))
                        if blind and engine.messages[-1:] != before:
                            blind = False
                            if engine.messages[-1].get("images"):
                                name = model_display_name(self._spec_of(engine))[0]
                                emit("warn", {"text": CANNOT_SEE.format(name=name)})
                        if call.ended:
                            # The engine clears its flag as it starts, which loses a Stop from
                            # right before. And whatever it complains about now is only the
                            # request we hung up on.
                            engine._abort_turn = True
                            if ev.kind in ("warn", "error", "assistant"):
                                continue
                        if ev.kind == "done":
                            completed = True
                        partial.note(ev)
                        emit(ev.kind, ev.data)
                    taken = True
            except _ClientGone:
                raise
            except _NoReply as e:
                emit("error", {"text": str(e)})
            except Exception as e:
                # The emit callback may discard this (a headless caller, a dead SSE
                # client, a test stub), so log the traceback too. Flattening every
                # failure into an "error" event once hid a broken submit_message call
                # signature behind a test that failed on a missing chat title instead.
                _log.warning("gateway turn failed", exc_info=True)
                emit("error", {"text": f"{type(e).__name__}: {e}"})
            finally:
                if not taken:
                    self._keep_question(engine, message, shown)
                if not completed:
                    partial.keep(engine.messages)
                self._unanswered.discard(id(engine))
                if call.ended:  # Stop is for everything the model does
                    self._stop_learning()

    @staticmethod
    def _keep_question(engine, message: str, shown: str) -> None:
        """Put the message in the chat when the turn ended before the engine did.

        A Stop while the model is loading comes that early. What was typed is there after a reload
        then, and can be edited and sent again like any other.
        """
        asked = process_user_input(message, engine.state.workspace, engine.state.home)
        asked.pop("_attachment_count", None)
        if str(asked.get("content") or "") != shown:
            asked["_display_content"] = shown
        engine.messages.append(asked)

    def _session_actor(self, session_id: str) -> dict | None:
        """Build an isolated engine/runtime for a saved-session API actor."""
        with self._actors_lock:
            cached = self._actors.get(session_id)
            if cached is not None:
                return cached
            data = sessions.load(session_id)
            if data is None:
                return None
            from .engine import QueryEngine
            from .state import AppState

            model_spec = self._model_for_chat(data.get("model") or "")
            if not model_spec:
                return None
            provider, model_name = _parse_model(model_spec)
            try:
                client = _build_client(self.config, provider)
            except RuntimeError:
                return None
            shared = self.agent.state
            shared_groups = set(shared.tool_groups) if shared.tool_groups else set()
            state = AppState(
                workspace=self._default_workspace,
                home=shared.home,
                user_name=shared.user_name,
                github_token=shared.github_token,
                yolo=shared.yolo,
                insecure_ssl=shared.insecure_ssl,
                tools_enabled=shared.tools_enabled,
                effort=shared.effort,
                tool_groups=shared_groups or None,
                mcp=shared.mcp,
                browser=shared.browser,
                active_model_spec=model_spec,
            )
            project = data.get("project")
            context = ""
            if project and project.get("kind") == "gatewayFolder":
                folder = self.workspace_policy.validate(project.get("value"))
                state.update(workspace=folder, workspace_boundary=folder)
                context = f"Pinned gateway folder project: {folder}."
            elif project and project.get("kind") == "repository":
                state.update(default_repository=project.get("value"))
                context = f"Pinned GitHub repository project: {project.get('value')}."
            engine = QueryEngine(
                client=client,
                state=state,
                model=model_name,
                temperature=self.engine.temperature,
                config=self.config,
                permission_resolver=self._resolve,
                stream=True,
            )
            engine.executor.widget_action = self.engine.executor.widget_action
            engine.executor.ask_user = self.ask_user
            engine.background.errand = lambda: self._errand(engine, lambda: bool(self._unanswered))
            engine.system_suffix = self._composed_suffix()
            engine.project_context = context
            engine.load_messages(data.get("messages", []))
            engine.session_id = session_id
            actor = {
                "lock": threading.Lock(),
                "engine": engine,
                "session": data,
                "model_spec": model_spec,
            }
            self._actors[session_id] = actor
            return actor

    def validate_session_turn(self, session_id: str, project) -> tuple[dict, int]:
        actor = self._session_actor(session_id)
        if actor is None:
            return {"error": f"session {session_id!r} does not exist"}, 400
        try:
            requested = self.validate_project(project)
        except WorkspaceError as exc:
            return {"error": str(exc)}, exc.status
        if actor["session"].get("project") != requested:
            return {"error": "project does not match the session's pinned project"}, 409
        if actor["lock"].locked():
            return {"error": "session is busy"}, 409
        return {"ok": True}, 200

    def run_session_turn(
        self, session_id: str, message: str, emit, panels: bool | None = None
    ) -> None:
        actor = self._session_actor(session_id)
        if actor is None:
            missing = sessions.load(session_id) is None
            emit("error", {"text": _CHAT_GONE if missing else NO_MODEL})
            return
        if not actor["lock"].acquire(blocking=False):
            emit("error", {"text": _CHAT_BUSY})
            return
        engine = actor["engine"]
        data = actor["session"]
        self._thread_context.emit = emit
        try:
            # A saved-session actor has its own engine and state, so its chat's profile and mode
            # apply here without touching the primary engine at all.
            self._answer(engine, data, message, message, emit, panels)
        finally:
            self._thread_context.emit = None
            data["model"] = actor["model_spec"]
            data["messages"] = [
                item
                for item in engine.messages
                if item.get("role") != "system" or SUMMARY_MARKER in str(item.get("content") or "")
            ]
            sessions.save(data)
            actor["lock"].release()
            self.model_memory.reply_over()

    # -- slash command handler for web UI -----------------------------------

    def handle_cmd(self, cmd: str, arg1: str = "", arg2: str = "") -> dict:
        """Run a web slash command without letting one failure drop the API connection."""
        try:
            return self._handle_cmd(cmd, arg1, arg2)
        except Exception as exc:
            _log.warning("gateway slash command failed: /%s", cmd, exc_info=True)
            return {"ok": False, "text": f"command failed: {type(exc).__name__}: {exc}"}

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
            return {"ok": True, "text": _gateway_help_text()}

        if cmd == "new":
            cur = self.new_chat()
            if cur.get("error"):
                return {"ok": False, "text": cur["error"]}
            if full_arg:
                self.session["title"] = full_arg
                cur = self.current_chat()
            return {"ok": True, "text": "new chat started", "current": cur}

        if cmd == "clear":
            if not self._interrupt_turn():
                return {
                    "ok": False,
                    "text": "Cagentic is still working on the previous message.",
                }
            try:
                self.engine.reset()
                self._save_current(allow_empty=True)
                return {
                    "ok": True,
                    "text": "chat cleared",
                    "current": self.current_chat(),
                }
            finally:
                self._turn_lock.release()

        if cmd == "model":
            if not full_arg:
                return {
                    "ok": True,
                    "text": (
                        f"current model: {self._model_spec or 'none'}\n"
                        "use /models, then /model <number|unique words>"
                    ),
                }
            try:
                available_models = agent.client.list_models()
            except Exception:
                available_models = []
            resolved, matches = _resolve_model_selector(full_arg, available_models)
            if resolved is None and matches:
                lines = [f"'{full_arg}' matches more than one model:"]
                for index, model_name in enumerate(available_models, 1):
                    if model_name in matches:
                        lines.append(f"  {index}. {model_name}")
                lines.append("add another word, or use /model <number>")
                return {"ok": False, "text": "\n".join(lines), "models": matches}
            if resolved is None and available_models and _parse_model(full_arg)[0] == "ollama":
                return {
                    "ok": False,
                    "text": f"no installed model matches '{full_arg}' — use /models",
                }
            selected_model = resolved or full_arg
            result = self.set_model(selected_model)
            if "error" in result:
                return {"ok": False, "text": result["error"]}
            return {
                "ok": True,
                "text": f"model → {result['model']}",
                "model": result["model"],
            }

        if cmd == "models":
            try:
                models = agent.client.list_models()
            except Exception as e:
                return {"ok": False, "text": f"could not list models: {e}"}
            if not models:
                return {
                    "ok": True,
                    "text": "no models reported by the current provider",
                    "models": [],
                }
            lines = ["available models:"]
            for index, model in enumerate(models, 1):
                _, bare_name = _parse_model(model)
                active = model == self._model_spec or bare_name == self.engine.model
                lines.append(f"  {index}. {model}{'  (active)' if active else ''}")
            return {"ok": True, "text": "\n".join(lines), "models": models}

        if cmd == "diag":
            groups = (
                agent.state.tool_groups if agent.state.tool_groups is not None else DEFAULT_GROUPS
            )
            lines = [f"model:     {self._model_spec or 'none'}"]
            lines.append(f"name:     {agent.state.user_name or '(not set)'}")
            lines.append(f"workspace: {agent.state.workspace}")
            lines.append(
                f"tools:    {'native' if agent.tools_enabled else 'text-protocol fallback'}"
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
            mcp_servers = list(command_utils.mcp_server_config(cfg))
            lines.append(
                f"mcp:      {len(mcp_servers)} configured ({', '.join(mcp_servers) or 'none'})"
            )
            return {"ok": True, "text": "\n".join(lines)}

        if cmd == "tools":
            mode = "native" if agent.tools_enabled else "text-protocol fallback"
            known = set(_all_tools())
            active_groups = (
                agent.state.tool_groups if agent.state.tool_groups is not None else DEFAULT_GROUPS
            )
            from .engine import _PANEL_TOOLS

            # A tool the engine withholds is not active, whatever the groups say —
            # listing it here would promise the model an ability it does not have.
            withheld = set() if self.panels_enabled else set(_PANEL_TOOLS)
            active_names = {
                name
                for group in active_groups
                for name in TOOL_GROUPS.get(group, ())
                if name in known and name not in withheld
            }
            lines = [f"{len(active_names)} of {len(known)} tools active ({mode}):"]
            for group in sorted(active_groups):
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
                    mark = "✓" if g in active else "✗"
                    lines.append(f"  {mark} {g} ({len(names)} tools)")
                return {"ok": True, "text": "\n".join(lines)}
            action = arg1.lower()
            group = arg2.lower()
            if action == "enable" and group:
                if group not in TOOL_GROUPS:
                    return {"ok": False, "text": f"unknown tool group '{arg2}'"}
                groups = set(active)
                groups.add(group)
                agent.state.update(tool_groups=groups)
                _cfg.set_value(cfg, "tool_groups", sorted(groups))
                save_error = self._persist_command_config()
                if save_error:
                    return {"ok": False, "text": save_error}
                self._refresh_shared_prompts()
                return {
                    "ok": True,
                    "text": f"enabled '{group}' — {len(groups)} group(s) active",
                }
            if action == "disable" and group:
                if group not in TOOL_GROUPS:
                    return {"ok": False, "text": f"unknown tool group '{arg2}'"}
                groups = set(active)
                groups.discard(group)
                agent.state.update(tool_groups=groups)
                _cfg.set_value(cfg, "tool_groups", sorted(groups))
                save_error = self._persist_command_config()
                if save_error:
                    return {"ok": False, "text": save_error}
                self._refresh_shared_prompts()
                return {
                    "ok": True,
                    "text": f"disabled '{group}' — {len(groups)} group(s) active",
                }
            return {
                "ok": False,
                "text": "usage: /groups  |  /groups enable <name>  |  /groups disable <name>",
            }

        if cmd == "yolo":
            enabled = command_utils.switch_value(arg1, agent.state.yolo)
            if enabled is None:
                return {"ok": False, "text": "usage: /yolo [on|off]"}
            agent.state.update(yolo=enabled)
            cfg["yolo"] = agent.state.yolo
            save_error = self._persist_command_config()
            if save_error:
                return {"ok": False, "text": save_error}
            return {
                "ok": True,
                "text": f"yolo mode: {'ON (auto-approve)' if agent.state.yolo else 'OFF (ask every time)'}",
            }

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
            enabled = command_utils.switch_value(arg1, agent.state.plan_mode)
            if enabled is None:
                return {"ok": False, "text": "usage: /plan [on|off]"}
            agent.state.update(plan_mode=enabled)
            self._refresh_shared_prompts()
            return {
                "ok": True,
                "text": f"plan mode: {'ON (read-only)' if agent.state.plan_mode else 'OFF'}",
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
            if not self.lan:
                return {"ok": False, "text": LAN_PAUSED}
            pairing = self.begin_pairing()
            minutes = max(1, pairing["expires_in"] // 60)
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

            all_notes = _notes.list_all()
            if not all_notes:
                return {"ok": True, "text": "no notes"}
            lines = [note.short() for note in all_notes[:40]]
            if len(all_notes) > 40:
                lines.append(f"…and {len(all_notes) - 40} more")
            return {"ok": True, "text": "\n".join(lines)}

        if cmd == "mcp":
            from .mcp_client import MCPManager

            if agent.state.mcp is None:
                agent.state.update(mcp=MCPManager(cfg))
            manager = agent.state.mcp
            if not full_arg:
                names = manager.names()
                if not names:
                    return {"ok": True, "text": "no MCP servers configured"}
                return {
                    "ok": True,
                    "text": "MCP servers:\n" + "\n".join(f"  {name}" for name in names),
                }
            try:
                tools = manager.list_tools(full_arg)
            except Exception as exc:
                return {"ok": False, "text": str(exc)}
            if not tools:
                return {"ok": True, "text": f"server '{full_arg}' exposes no tools"}
            lines = [f"{full_arg}: {len(tools)} tool(s)"]
            for tool in tools[:40]:
                name = tool.get("name", "?")
                description = str(tool.get("description") or "").splitlines()[0][:140]
                lines.append(f"  {name} — {description}")
            return {"ok": True, "text": "\n".join(lines)}

        if cmd == "config":
            # Redact ALL secret-bearing values (github token, provider api_keys,
            # SMTP/email password, MCP env secrets) before exposing the config.
            safe = _cfg.redact_secrets(cfg)
            return {"ok": True, "text": json.dumps(safe, indent=2)}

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
            visible_index = len(user_indices) - 1
            content = str(self.engine.messages[user_indices[-1]].get("content") or "").strip()
            return {
                "ok": True,
                "text": "retrying the most recent message",
                "action": {"type": "retry", "index": visible_index, "message": content},
            }

        return {
            "ok": False,
            "text": f"unknown command: /{cmd}. Type /help for available commands.",
        }


# ---------------------------------------------------------------- handler ---


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:
        pass

    _unread = 0  # bytes of the request's body that no route has read yet

    def handle_one_request(self) -> None:
        try:
            super().handle_one_request()
            # What a route had no use for is still on the connection, in front of the next request.
            # The page sends "{}" with Stop, and whatever it asked next was refused as "{}GET".
            while self._unread > 0:
                part = self.rfile.read(min(self._unread, 64 * 1024))
                self._unread -= len(part) or self._unread
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            # Windows often aborts connections when the browser navigates away
            # or cancels a request.  Silently ignore rather than printing a traceback.
            self.close_connection = True

    def parse_request(self) -> bool:
        parsed = super().parse_request()
        length = (self.headers.get("Content-Length") or "").strip() if parsed else ""
        self._unread = int(length) if length.isdecimal() else 0
        return parsed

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
        "frame-ancestors 'none'"
    )

    def _gw(self) -> Gateway:
        return self.server.gateway  # type: ignore[attr-defined]

    # The desktop window's page on macOS: the same policy plus 'unsafe-eval', which pywebview's
    # bridge needs there (see DesktopApp._on_gateway). Only for the page the app itself opens
    # (?shell=desktop), only when the app turned it on; a browser tab keeps the strict policy.
    _CSP_DESKTOP_EVAL = _CSP.replace("script-src 'self';", "script-src 'self' 'unsafe-eval';")

    def _security_headers(self, csp: str | None = None) -> None:
        self.send_header("Content-Security-Policy", csp or self._CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")

    def _host_is_local(self) -> bool:
        """Reject requests whose Host header isn't loopback (anti DNS-rebind)."""
        host = (self.headers.get("Host") or "").strip()
        # Strip an optional :port (and handle bracketed IPv6 literals).
        if host.startswith("["):
            hostname = host[1:].split("]", 1)[0]
        else:
            hostname = host.rsplit(":", 1)[0] if ":" in host else host
        return hostname.lower() in _LOCAL_HOSTS

    def _origin_ok(self) -> bool:
        """If an Origin header is present, its host must be a localhost origin.

        A missing Origin (normal for top-level navigations and same-origin
        GETs) is allowed; the token + Host check still gate /api/*.
        """
        origin = self.headers.get("Origin")
        if not origin:
            return True
        try:
            parsed = urlparse(origin)
        except ValueError:
            return False
        return (parsed.hostname or "").lower() in _LOCAL_HOSTS

    def _authorized(self) -> bool:
        """Gate every /api/* request against DNS-rebinding, cross-origin
        (CSRF), and the per-process secret token. Returns True if allowed."""
        # In LAN mode (explicit opt-in) the Host header is the PC's LAN
        # address, so the loopback-Host check can't apply — the secret token
        # below is the gate. Loopback mode keeps the anti-rebinding check.
        if not self._gw().lan and not self._host_is_local():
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
        if secrets.compare_digest(str(supplied), str(expected)):
            return True
        # A paired device presents its own token (paired_devices).
        if paired_devices.token_is_paired(str(supplied)):
            return True
        _log.warning("rejected /api request with missing/invalid token")
        return False

    def _deny(self) -> None:
        self._send(b"forbidden", "text/plain", status=403)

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

    def _body(self, max_bytes: int | None = None) -> dict:
        if self._unread > (max_bytes or self._MAX_JSON_BODY):
            return {}
        raw = self.rfile.read(self._unread)
        self._unread = 0
        try:
            data = json.loads(raw or b"{}")
        except ValueError:  # bad JSON, or bytes that aren't UTF-8
            return {}
        # Every handler reads fields with .get(); a JSON list or string here was a 500.
        return data if isinstance(data, dict) else {}

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        # Static page assets bootstrap the UI (and carry the token to the
        # browser), so they aren't token-gated — but they must still be a
        # same-host request to thwart DNS-rebinding.
        if path in ("/", "/app.css", "/app.js") or path in _FAVICONS or path in _FONTS:
            if not self._host_is_local() or not self._origin_ok():
                self._deny()
                return
            if path == "/":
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
            self._json(self._gw().bootstrap())
        elif path == "/api/settings":
            self._json(self._gw().get_settings())
        elif path == "/api/tuning":
            self._json(self._gw().tuning_status())
        elif path == "/api/context":
            self._json(self._gw().context_status())
        elif path == "/api/devices":
            self._json(self._gw().list_devices())
        elif path == "/api/memory":
            self._json(self._gw().memory_overview())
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
        else:
            self._send(b"not found", "text/plain", status=404)

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        # Pairing is the single route that cannot carry the token, because
        # handing the token over is what it exists to do. It stays gated by a
        # six-digit code that is only valid inside a two-minute window the user
        # opened deliberately, by an attempt limit, and by the same cross-origin
        # check as everything else — a page in a browser must not be able to
        # walk codes on the user's behalf.
        if path == "/api/pair":
            if not self._origin_ok():
                self._deny()
                return
            body = self._body()
            result, status = self._gw().redeem_pairing_code(
                str(body.get("code", "")),
                client=str(self.client_address[0]) if self.client_address else "",
                device_name=str(body.get("name") or body.get("device") or ""),
            )
            self._json(result, status=status)
            return
        # Every other POST route lives under /api/* — require auth (token + Host
        # + Origin) before doing anything. This blocks CSRF and unauthenticated
        # access to the shell/files/browser the assistant can drive.
        if not self._authorized():
            self._deny()
            return
        gw = self._gw()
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
            gw.abort_generation()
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
            prelocked = False
            session_id = str(b.get("id") or "")
            if b.get("client") == "collama":
                if session_id and session_id != gw.session.get("id"):
                    result, status = gw.validate_session_turn(session_id, b.get("project"))
                    if status != 200:
                        self._json(result, status=status)
                        return
                else:
                    try:
                        gw.begin_collama_turn(b.get("project"))
                        prelocked = True
                    except WorkspaceError as exc:
                        self._json({"error": str(exc)}, status=exc.status)
                        return
            elif session_id and session_id != gw.session.get("id"):
                # A chat other than the open one runs on its own engine under its own
                # lock (run_session_turn). Taking the main lock here leaked it: nothing
                # on that path releases it, so every later message on this computer was
                # refused with "still working" until the app restarted.
                pass
            elif not gw._model_spec:
                self._json({"error": NO_MODEL}, status=409)
                return
            elif not gw._turn_lock.acquire(blocking=False):
                # Reject before beginning an SSE response. The browser can
                # then roll back its optimistic user bubble and restore the
                # draft instead of displaying a rejected message as sent.
                self._json(
                    {"error": "Cagentic is still working on the previous message."},
                    status=409,
                )
                return
            else:
                prelocked = True
            # A client that cannot draw charts says so, and the model is never told they
            # exist. Absent means "can render them", so existing clients are unaffected.
            raw_panels = b.get("panels")
            self._stream_chat(
                message,
                panels=bool(raw_panels) if isinstance(raw_panels, bool) else None,
                prelocked=prelocked,
                session_id=session_id or None,
            )
            return
        if path == "/api/chat/edit":
            b = self._body()
            self._stream_chat_edit(int(b.get("index", 0)), str(b.get("message", "")).strip())
            return
        if path == "/api/chat/delete-msg":
            b = self._body()
            self._json(self._gw().delete_message(int(b.get("index", 0))))
            return
        if path == "/api/answer":
            b = self._body()
            gw.deliver_answer(str(b.get("answer") or ""), str(b.get("id") or "") or None)
            self._json({"ok": True})
            return
        if path == "/api/permission":
            b = self._body()
            gw.deliver_permission(
                str(b.get("answer", "no")),
                str(b["id"]) if b.get("id") else None,
                str(b["rule"]) if b.get("rule") else None,
            )
            self._json({"ok": True})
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
                    "id": gw.session["id"],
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
            current = gw.new_chat(project)
            if current.get("error"):
                # A turn can still be winding down after an abort request.  Do
                # not disguise that conflict as a successful response with an
                # invalid nested `current` object (or read/save chats while the
                # turn still owns their lock).
                self._json({"error": current["error"]}, status=409)
                return
            self._json({"current": current, "chats": gw.list_chats()})
            return
        if path == "/api/chats/load":
            cur = gw.load_chat(str(self._body().get("id", "")))
            self._json({"current": cur, "chats": gw.list_chats()})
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
            self._json(gw.delete_chat(str(self._body().get("id", ""))))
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
            "/api/memory/update",
            "/api/skills/delete",
        ):
            handler = {
                "/api/memory/forget": gw.memory_forget,
                "/api/memory/restore": gw.memory_restore,
                "/api/memory/update": gw.memory_update,
                "/api/skills/delete": gw.skill_delete,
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
        if path == "/api/ollama/start":
            problem = gw.start_ollama()
            self._json({"error": problem} if problem else {"ok": True}, 502 if problem else 200)
            return
        if path == "/api/models/load":
            result, status = gw.load_model(str(self._body().get("model") or ""))
            self._json(result, status=status)
            return
        if path == "/api/models/unload":
            data = self._body()
            result, status = gw.unload_model(
                str(data.get("model") or ""), everything=data.get("all") is True
            )
            self._json(result, status=status)
            return
        if path == "/api/models/delete":
            data = self._body()
            result, status = self._gw().delete_local_model(str(data.get("model") or ""))
            self._json(result, status=status)
            return
        if path == "/api/model":
            self._json(gw.set_model(str(self._body().get("model", ""))))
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
                    b.get("system_prompt", ""),
                    b.get("context", ""),
                )
            )
            return
        if path == "/api/context/page":
            b = self._body()
            self._json(gw.add_page_context(str(b.get("text") or "")))
            return
        if path == "/api/chats/search":
            b = self._body()
            self._json(gw.search_chats(str(b.get("query") or "")))
            return
        if path == "/api/upload":
            b = self._body(max_bytes=self._MAX_UPLOAD_BODY)
            if not b:
                self._json({"error": "attachment too large"}, status=413)
                return
            result, status = gw.save_upload(str(b.get("name") or ""), str(b.get("data") or ""))
            self._json(result, status=status)
            return
        if path == "/api/cmd":
            b = self._body()
            self._json(
                gw.handle_cmd(
                    str(b.get("cmd", "")),
                    str(b.get("arg1", "")),
                    str(b.get("arg2", "")),
                )
            )
            return
        self._send(b"not found", "text/plain", status=404)

    def _begin_sse(self) -> _Stream:
        """Set up SSE response headers and return an emit callback."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        return _Stream(self)

    def _stream_chat(
        self,
        message: str,
        prelocked: bool = False,
        session_id: str | None = None,
        panels: bool | None = None,
    ) -> None:
        emit = self._begin_sse()
        if not message:
            try:
                emit("error", {"text": "empty message"})
            except _ClientGone:
                pass
            if prelocked:
                self._gw()._turn_lock.release()
            return
        try:
            if session_id and session_id != self._gw().session.get("id"):
                self._gw().run_session_turn(session_id, message, emit, panels=panels)
            else:
                self._gw().run_turn(message, emit, prelocked=prelocked, panels=panels)
            emit("end", {})
        except _ClientGone:
            return

    def _stream_chat_edit(self, index: int, message: str) -> None:
        emit = self._begin_sse()
        if not message:
            try:
                emit("error", {"text": "empty message"})
            except _ClientGone:
                pass
            return
        try:
            if not self._gw()._model_spec:
                emit("error", {"text": NO_MODEL})
                return
            self._gw().edit_and_resend(index, message, emit)
            emit("end", {})
        except _ClientGone:
            return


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
# Three, because the page's theme is its own setting and not the operating system's: the
# media-query one is what the markup links so the tab is right before any script runs, and the
# explicit pair is what the theme switch points at once the reader has chosen.
_FAVICONS = {
    f"/{name}": _asset_text(name)
    for name in ("favicon.svg", "favicon-light.svg", "favicon-dark.svg")
}


def _asset_bytes(name: str) -> bytes:
    from importlib.resources import files

    return files("cagentic.gateway_assets").joinpath(name).read_bytes()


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
