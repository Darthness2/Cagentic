"""An MCP server's entry in the settings, read into what it takes to start it.

There is no standard for these entries. The page of nearly every server shows a block for the
settings file of Claude Desktop, Cursor or VS Code: `mcpServers`, with the program under `command`
and what it is given under `args`. Cagentic knew one form of its own, so the block a person had
just copied was passed over without a word, or its program was started without its arguments. The
forms that are around are all read here.

The file is written by hand, so an entry can be wrong too. It then says so in words, and costs that
one server and nothing else: a quotation mark that was never closed used to keep the whole app from
opening.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
from typing import Any

# "${NOTION_TOKEN}", "${env:NOTION_TOKEN}" and "${NOTION_TOKEN:-none}".
_VARIABLE = re.compile(r"\$\{(?:env:)?([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
# "${input:token}" is a question VS Code asks, "${workspaceFolder}" the folder open in an editor.
_EDITORS_OWN = re.compile(r"\$\{(?:(?:input|command|config):[^}]*|workspace(?:Folder|Root)\w*)\}")

URL_KEYS = ("url", "serverUrl", "httpUrl")


class Unusable(ValueError):
    """Why an entry can't be started, in words for the person who wrote it."""


def servers_in(config: dict) -> dict[str, Any]:
    """Every server's entry by its name, whichever of the usual places it stands in."""
    found: dict[str, Any] = {}
    for block in _blocks(config):
        for name, entry in block.items():
            if not _is_a_block(name, entry):
                found.setdefault(str(name), entry)
    return found


def _blocks(config: dict) -> list[dict]:
    """The places that hold servers by their name."""
    mcp = config.get("mcp")
    mcp = mcp if isinstance(mcp, dict) else {}
    blocks = []
    for block in (mcp.get("servers"), mcp.get("mcpServers"), config.get("mcpServers")):
        if isinstance(block, dict):
            blocks.append(block)
            # The copied block, pasted whole into ours.
            blocks += [entry for name, entry in block.items() if _is_a_block(name, entry)]
    return blocks


def _is_a_block(name: str, entry: Any) -> bool:
    return name == "mcpServers" and isinstance(entry, dict) and not _starts_something(entry)


def switched_on(entry: Any) -> bool:
    return not isinstance(entry, dict) or (
        bool(entry.get("enabled", True)) and not entry.get("disabled")
    )


def read(entry: Any) -> dict[str, Any]:
    """What to start, as arguments for `MCPServer`. Raises `Unusable`."""
    if not isinstance(entry, dict):
        raise Unusable('It should be a group of settings in { } with a "command" or a "url".')
    url = next((entry[k] for k in URL_KEYS if isinstance(entry.get(k), str) and entry[k]), "")
    if url:
        url = _filled_in(url.strip(), "url")
        if not url.lower().startswith(("http://", "https://")):
            # Only these: anything else would hand an arbitrary scheme to the HTTP code.
            raise Unusable("Its address has to begin with https:// or http://.")
        kind = str(entry.get("type") or entry.get("transport") or "").lower()
        return {"url": url, "headers": _headers(entry.get("headers")), "sse": kind == "sse"}
    cwd = entry.get("cwd")
    return {
        "command": _command(entry),
        "env": _texts(entry.get("env"), "env"),
        "cwd": os.path.expanduser(cwd) if isinstance(cwd, str) else "",
    }


def pasted(text: str) -> dict[str, dict]:
    """The servers in a block that somebody copied from a server's page. Raises `Unusable`."""
    if address := re.fullmatch(r"\s*(https?://([^/\s:]+)\S*)\s*", text):
        # All that the page of a hosted one shows. "mcp.notion.com" is called notion.
        said = [one for one in address[2].split(".")[:-1] if one not in ("mcp", "www", "api")]
        name = said[-1] if said and not said[-1].isdigit() else address[2]
        return {name: {"url": address[1]}}
    block = _object(text)
    if isinstance(block.get("servers"), dict):  # the file that VS Code has only for servers
        block = {"mcpServers": block["servers"]}
    if _starts_something(block):
        raise Unusable('The server has no name yet. Put one in front of it: "notion": { … }')
    named = {k: v for k, v in block.items() if isinstance(v, dict) and _starts_something(v)}
    found = servers_in(block) or named
    if not found:
        raise Unusable(
            'There is no server in this. Its page shows a block that has a "command" or a '
            '"url" in it, and often begins with "mcpServers".'
        )
    for name, entry in found.items():
        try:
            read(entry)
        except Unusable as exc:
            raise Unusable(f"{name}: {exc}") from None
    return found


def _object(text: str) -> dict:
    """The block as it was meant. Pages leave out the braces around it, or put comments into it, and
    copying takes along the marks of a code block."""
    text = re.sub(r"^\s*```\w*|```\s*$", "", text.strip().lstrip("\ufeff")).strip()
    if not text:
        raise Unusable("Paste the block from the server's page first.")
    plain = text.translate({0x201C: '"', 0x201D: '"', 0xA0: " "})
    plain = re.sub(r"(?m)^\s*//.*$", "", plain)
    plain = re.sub(r",(\s*[}\]])", r"\1", plain)
    for one in (text, plain, "{" + plain.strip().rstrip(",") + "}"):
        try:
            block = json.loads(one)
        except (ValueError, RecursionError):
            continue
        if isinstance(block, dict):
            return block
    raise Unusable("This isn't a whole block. Copy all of it, from the first { to the last }.")


def put(config: dict, name: str, entry: dict) -> None:
    """Set a server up, in place of one of that name."""
    remove(config, name)
    if not isinstance(config.get("mcp"), dict):
        config["mcp"] = {}
    mcp = config["mcp"]
    if not isinstance(mcp.get("servers"), dict):
        mcp["servers"] = {}
    mcp["servers"][name] = entry


def remove(config: dict, name: str) -> None:
    for block in _blocks(config):
        block.pop(name, None)


def switch(config: dict, name: str, on: bool) -> None:
    for block in _blocks(config):
        if isinstance(entry := block.get(name), dict):
            entry.pop("disabled", None)
            entry.pop("enabled", None)
            if not on:
                entry["enabled"] = False


def split_command(line: str, *, windows: bool = os.name == "nt") -> list[str]:
    """The words of a command written as one line, as the system's own shell would part them.

    On Windows a backslash is part of a path and ' is just a character: `shlex.split` either ate
    the first or left the quotation marks around "C:\\Program Files\\nodejs\\npx.cmd".
    """
    parts = shlex.shlex(line, posix=True)
    parts.whitespace_split = True
    parts.commenters = ""
    if windows:
        parts.escape, parts.quotes = "", '"'
    try:
        return list(parts)
    except ValueError:
        raise Unusable("A quotation mark in its command is never closed.") from None


def _starts_something(entry: dict) -> bool:
    return any(key in entry for key in ("command", *URL_KEYS))


def _command(entry: dict) -> list[str]:
    command, args = entry.get("command"), entry.get("args")
    if isinstance(command, str):
        words = _program(os.path.expanduser(command.strip()), alone=args is not None)
    else:
        words = _words(command)
    if not words:
        raise Unusable('It has neither a "command" nor a "url".')
    if isinstance(args, str):
        args = split_command(args)
    return [_filled_in(word) for word in words + _words(args)]


def _program(line: str, *, alone: bool) -> list[str]:
    """The program and what follows it. *alone*: its arguments stand elsewhere."""
    # "C:\Program Files\notes\server.exe --port 3" has a space in the program itself. Windows tries
    # the longer and longer beginnings too.
    for end in [*(space.start() for space in re.finditer(r"\s+", line)), len(line)]:
        if shutil.which(line[:end]):
            return [line[:end], *split_command(line[end:])]
    # It isn't on this computer, so the message about that should name all of it.
    return [line] if alone and re.match(r'[^\s"]*[\\/]', line) else split_command(line)


def _words(value: Any) -> list[str]:
    return [_text(v) for v in value if v is not None] if isinstance(value, (list, tuple)) else []


def _texts(value: Any, key: str) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise Unusable(f'Its "{key}" should be a group of settings in {{ }}.')
    # JSON has numbers and true/false, an environment only text: a port made the start fail with
    # "expected str, bytes or os.PathLike object, not int".
    return {str(k): _filled_in(_text(v), str(k)) for k, v in value.items() if v is not None}


def _headers(value: Any) -> dict[str, str]:
    headers = {name: text.strip() for name, text in _texts(value, "headers").items()}
    for name, text in headers.items():
        # `requests` refuses a line break with a message that has the whole value in it: a token.
        if not text.isprintable() or any(ord(letter) > 255 for letter in text):
            raise Unusable(f'"{name}" under "headers" has a character that can\'t be sent.')
    return headers


def _text(value: Any) -> str:
    return str(value).lower() if isinstance(value, bool) else str(value)


def _filled_in(text: str, key: str = "") -> str:
    """*text* with the variables in it. *key* names the setting; without one a gap may stay.

    A server that got "${NOTION_TOKEN}" itself as its token could only answer "unauthorized". In
    a command it can be meant for a shell, which fills it in by itself.
    """
    if blank := _EDITORS_OWN.search(text):
        raise Unusable(
            f"{key or 'Its command'} has {blank[0]} in it, which only an editor can fill in. "
            "Put the value itself there."
        )

    def value(found: re.Match[str]) -> str:
        name, otherwise = found[1], found[2]
        if name == "userHome":
            return os.path.expanduser("~")
        if (value := os.environ.get(name) or otherwise) is not None:
            return value
        if key:
            raise Unusable(
                f"{key} takes its value from the variable {name}, and this computer has none of "
                "that name. Put the value itself there."
            )
        return found[0]

    return _VARIABLE.sub(value, text)
