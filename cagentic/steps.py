"""What a finished step of a reply says on screen, and what opens under it.

A tool answers the model: "OK: wrote notes.md +3 -0", or "ERROR: file not found: notes.md. glob with
**/part-of-the-name* finds files by name.". The chat showed the first line of that as it was, cut off
at 90 characters, and nothing led to the rest: what a command had printed, or what had been written
to a file. Here the same answer is told to a person. The model keeps its own.

It is worked out here and not in the page, because a chat that is opened again has to tell a step
the way the live reply did.
"""

from __future__ import annotations

import re
import textwrap
from typing import Any

from . import diff, open_file, research
from .mcp_text import without_next_step
from .permissions import EDIT_TOOLS, SHELL_TOOLS
from .tasks import checklist
from .tool_labels import COMMAND_ENDED, HELPER_ENDED, HELPER_UNFINISHED, step_name

# Characters of one step that the page gets. The tools cut their own answers at about as many.
LIMIT = 16_000

# What these did is in the chat itself: a chart, a question, a plan, a line about the memory.
_SHOWN_ELSEWHERE = frozenset(
    "show_widget ask_user_question enter_plan_mode exit_plan_mode memory skill_save".split()
)
# These answer with something to read. The rest is code or a list, and keeps its columns.
_PROSE = re.compile(
    r"web_|agent_|chat_|note_|browser_read|skill$|mcp_|memory$|gh_get_issue|"
    r"personal_|task_|inbox_|reminder_|goal_|calendar_|routine_|team|coordinator_"
)

# What `create_image` answers.
_MADE = re.compile(r"OK: made (.+) \((\d+ \u00d7 \d+), (.+)\)$")
_NO_MODEL = re.compile(r"no model for pictures|model for pictures on this computer can only")
_EXIT = re.compile(r"(?:PASS|FAIL) \(exit code (-?\d+)\)")
_HTTP = re.compile(r"HTTP (\d{3})\b")
_SIZE = re.compile(r".+ {2}\(([^()]+)\)(?: {2}(.+))?$")  # notes.md  (5 lines), or a time
_A_FILE = re.compile(r".+ \([\d.]+ (?:bytes|[KMG]B)\)$")  # data.json (12 KB), and no web page
_CHANGE = re.compile(r"\S+ .* \+(\d+) -(\d+)(?: |$)")  # wrote notes.md +3 -0
_ITEMS = re.compile(r"(\d+) ([\w-]+)\(s\)")  # 2 message(s):
# The number a tool gave a thing. The model names it by that later; to anybody else it is noise.
_ID = re.compile(r"\b(?:created )?(?=\w*\d)[a-z]{0,10}_?[0-9a-f]{6,}(?:  | \u2014 )")
_HAS_IDS = re.compile(
    r"(?:goal|calendar|reminder|routine|inbox|notification|email|task|team|coordinator)_"
    r"|teammate_|send_message$"
)
RAISED = re.compile(r"^[A-Z]\w*(?:Error|Exception): ")
_NOT_THERE = re.compile(r"\(no [\w ]+ (?:named|with id)\b")
# What only the model needs to hear, behind the answer: a line in brackets, or an instruction.
_FOR_THE_MODEL = re.compile(r"^\[[^\]\n]{20,}\]\n?| Tell the user\.$", re.MULTILINE)
_STREAM = re.compile(r"--- \w+(?: so far)? ---$")
_ALIAS = re.compile(r"\n?\[note: '\S+' is an alias for '\S+'\]")
_LEFT_OUT = re.compile("\u2026" + r"\[([\d,]+ (?:more )?characters)[^\]]*\]")

# These answer with one line for each thing they found.
_ROWS = {
    "glob": ("match", "matches"),
    "grep": ("line",),
    "reminder_list": ("reminder",),
    "goal_list": ("goal",),
    "calendar_event_list": ("event",),
    "task_list": ("task",),
    "inbox_list": ("item",),
    "gh_list_repos": ("repository", "repositories"),
    "gh_list_issues": ("issue",),
    "gh_list_pulls": ("pull request",),
    "gh_search_code": ("match", "matches"),
}

# An answer that only says again what the step is called.
_NOTHING_NEW = re.compile(
    r"(?:deleted|updated|dismissed)$|saved |brief '|skill '|displayed |plan mode|clicked |filled |"
    r"(?:added to|deleted) note |"
    r"opened tab|navigated to|closed tab|scrolled |captured |slept |workspace |restarted |marked ",
    re.IGNORECASE,
)

# Why a step was not run, by the reason the permission gate gave. Chats from before Dec 2026 have
# "permission denied (user denied)" for the first of them.
_NOT_RUN: tuple[tuple[str, str], ...] = (
    (r"denied by the user, who said never|permission cache: never", "You said never for this tool"),
    (r"user denied|denied by the user|the user did not approve", "You said no"),
    (r"not approved, because nobody answered", "Nobody answered in time"),
    (r"not approved, because nobody can be asked", "Nobody could be asked for a yes"),
    (r"this is not one of the tools you were given", "It wasn\u2019t given this tool"),
    (r"(?:not finished, because )?the reply was stopped", "Stopped"),
    (r"plan mode is on", "Plan mode is on"),
    (r"dry run is on", "Dry run is on"),
    (r"denied by rule (?P<why>.+)", "Your rule {why} forbids it"),
    (r"tool '\S+' is not in an enabled", "This tool is turned off in Settings"),
    (r"blocked by hook(?: \((?P<why>.+)\))?", "Your hook stopped it: {why}"),
)

# What the model reads of a call that Stop came before.
STOPPED = "not finished, because the reply was stopped."
_CUT_SHORT = "stopped by the user"  # and of a command that Stop ended (see `processes.Stopped`)

# Added to the result of a step whose change to a file was taken back. The model would go on from a
# file that isn't there any more, and the chat has to say so when it is opened again.
UNDONE = "[The person has undone this change. The file is as it was before it.]"
DELETED_AGAIN = "[The person has undone this step. The file it made is deleted again.]"

_SPEAKS = ("mcp_", "calendar_connection_", "email_connection_", "gh_", "github_")
# Stands between a helper's answer and what it did, in the result of `agent_call`. The second one
# is how chats from before Dec 26 2026 have it.
HELPER_DID = "[What the helper did]"
_HELPER_DID = re.compile(rf"\n+(?:{re.escape(HELPER_DID)}|\[what it did\])\n")

_WRONG_WAY = "The model used this tool the wrong way"
# Said to the model by every kind of tool, also by those that speak for themselves.
_MISCALLED = re.compile(r"missing argument|unsupported method|body has to be an object", re.I)
_UNREACHED = "The page couldn\u2019t be reached"

# Why a step failed, by the beginning of the tool's own message. The first match counts, and
# whatever isn't here says its first sentence. The message itself opens under the step.
_FAILED: tuple[tuple[str, str], ...] = (
    (r"there is no model for pictures", "There is no model for pictures yet"),
    (r"the model for pictures on this", "It needs another model for that"),
    (r"there wasn't enough free memory for the picture", "There wasn\u2019t enough free memory"),
    (r"(?:file|folder) not found|not found$|no such file", "It isn\u2019t there"),
    (
        r"no (?:note named|reminder|goal|(?:calendar )?event|routine|inbox item|\w+ connection|"
        r"connection|chat with id|task|background job|skill|memory|team(?:mate)?)\b",
        "It isn\u2019t there",
    ),
    (r"the helper ended without an answer: (?P<why>.+)", "{why}"),
    (r"nothing was saved: no time could be read", "It didn\u2019t understand the time"),
    (r"nothing was saved: a reminder can't repeat", "A reminder can\u2019t repeat like that"),
    (r"nothing was saved: an event here is once", "An event can\u2019t repeat here"),
    (r"one [\w ]+ at a time, each by its id", "It has to do them one by one"),
    (r"nothing was saved: .+ is over\b", "That time is already over"),
    (r"nothing was saved: (?P<why>.+)", "{why}"),
    (
        r"path escapes workspace|path is outside the allowed",
        "Outside the folder Cagentic works in",
    ),
    (r"read .+ before editing it", "It has to read the file first"),
    (r".+ changed on disk since", "The file has changed since it was read"),
    (r".+ has (?:only .+, so there is )?no line", "The file isn\u2019t that long"),
    (r"old_string and new_string are the same", "There was nothing to change"),
    (
        r"old_string (?:not found|matches)|edit #\d+ of|start_line \d+ is past",
        "It didn\u2019t find the place to change",
    ),
    (r".+ is a picture", "It\u2019s a picture, not text"),
    (r".+ is a folder", "It\u2019s a folder"),
    (r".+ is not a text file", "It isn\u2019t a text file"),
    (r".+ is a file, not a folder", "It\u2019s a file, not a folder"),
    (r"refusing to fetch .*could not resolve", _UNREACHED),
    (r"refusing to fetch internal", "It doesn\u2019t open addresses in your own network"),
    (r"all search providers failed", "The web search didn\u2019t answer"),
    (
        r"fetch failed|could not resolve|timed out connecting|too many redirects|redirect with|"
        r"the configured HTTP proxy|.+ (?:refused the connection|accepted the connection but)",
        _UNREACHED,
    ),
    (r"timed out", "Stopped, because it took too long"),
    (
        r"browser bridge|.*extension (?:is not|isn['\u2019]t) connected",
        "The Chrome extension isn\u2019t connected",
    ),
    (r"MCP manager unavailable", "The connection isn\u2019t running"),
    (r".*not (?:inside )?a git repository", "This folder has no git history"),
    (
        r"missing argument|the arguments have|unknown (?:tool|op|language)|unsupported |invalid |"
        r"provide |give the |lines are numbered|old_string is|(?:end|start)_line|\w+ requires |"
        r"nothing to (?:change|update): |to snooze it, |\w+ is one of |'.+' matches \d+, |"
        r".* (?:must be|must not be|required)\b",
        _WRONG_WAY,
    ),
)


def in_a_persons_words(tool: str) -> bool:
    """Whether only `told` can say what came of this tool: its own answer is full of numbers to ask
    by, or the list as the model wrote it."""
    return bool(_HAS_IDS.match(tool)) or tool == "checklist"


def told(tool: str, args: Any, result: str, about: str = "") -> dict[str, Any]:
    """A finished step for the page.

    `went` is "ok", "bad" or "unrun", for one that was never allowed to start. `step` names it so
    that *about*, what it was about, can follow: "Read" notes.md, "Couldn't read" notes.md.
    `outcome` is what came of it in a few words, or "", and `body` what opens under it, or None.
    """
    args = args if isinstance(args, dict) else {}
    result = _ALIAS.sub("", str(result or ""))
    if tool == "mcp_call":
        result = without_next_step(result)
    if result.endswith((UNDONE, DELETED_AGAIN)):
        gone = result.endswith(DELETED_AGAIN)
        done = result.removesuffix(DELETED_AGAIN if gone else UNDONE).rstrip()
        step = told(tool, args, done, about)
        step["outcome"] = ", ".join(filter(None, (step["outcome"], "undone")))
        body = step["body"] or {}
        body.pop("wrote", None)  # so the reply doesn't list it as made
        if gone:
            body["gone"] = True
        return step
    first = result.split("\n", 1)[0].strip()
    failed = first.startswith("ERROR")
    error = RAISED.sub("", first[6:].strip()) if failed else ""
    denied = re.sub(r"^permission denied \((.+)\)$", r"\1", error)
    refused = _reason(_NOT_RUN, denied) or (_sentence(denied) if denied != error else "")
    if refused:
        body = {"command": str(args.get("command") or "")} if tool in SHELL_TOOLS else None
        return _step(tool, "unrun", "unrun", about, refused, body)
    if error.startswith(_CUT_SHORT):
        # It was at work until then: "Couldn't run" was wrong.
        name = "ok" if tool in SHELL_TOOLS else "unrun"
        return _step(tool, "unrun", name, about, "Stopped", _body(tool, args, result, "Stopped"))
    if tool == "agent_call" and (not failed or error.startswith("the helper ")):
        return _helped(about, failed, error, result)
    if tool == "agent_call_async" and not failed:
        return _step(tool, "ok", "ok", about, _BESIDE, None)
    exit_code, http = _EXIT.match(first), _HTTP.match(first)
    if exit_code and exit_code[1] != "0":
        # It did run. Only what it ran went wrong.
        failed, outcome, name = True, f"Ended with an error (code {exit_code[1]})", "ok"
    elif _NOT_THERE.match(first):
        failed, outcome, name = True, "It isn\u2019t there", "bad"
    elif http and http[1] >= "400":
        failed, outcome, name = True, f"The page answered with an error ({http[1]})", "bad"
    elif failed:
        # A connected tool speaks for itself: its "invalid token" isn't the model's mistake. What is
        # wrong with a calendar or a mailbox is said to the person in the first place.
        known = "" if tool.startswith(_SPEAKS) else _reason(_FAILED, error)
        known = _WRONG_WAY if _MISCALLED.match(error) else known
        outcome = known or _sentence(error) or "It didn\u2019t work"
        name = "ok" if tool in SHELL_TOOLS and error.startswith("timed out") else "bad"
    else:
        outcome, name = _outcome(tool, args, first, result, about), "ok"
    return _step(
        tool, "bad" if failed else "ok", name, about, outcome, _body(tool, args, result, outcome)
    )


def _helped(about: str, failed: bool, error: str, result: str) -> dict[str, Any]:
    """A helper's step: its answer opens under it, and below that what it did."""
    answer, *did = _HELPER_DID.split(result, maxsplit=1)
    steps = [line.strip() for line in "\n".join(did).splitlines() if not line.startswith("[")]
    undone = sum(line.startswith("Not done: ") for line in steps)
    outcome = _count(undone, "step") + " not done" if undone else ""
    body: dict[str, Any] = {"prose": True, "text": ""}
    if failed:
        outcome = _reason(_FAILED, error)
        if len(whole := error.partition(": ")[2]) > len(outcome) + 1:
            body |= {"error": True, "text": whole}
    elif said := answer.partition("\n")[2].strip():
        body |= {"markdown": True, "text": said}
    if steps:
        body["note"] = "\n".join(["What it did:", *steps])
    shown = body if body["text"] or steps else None
    return _step("agent_call", "bad" if failed else "ok", "ok", about, outcome, shown)


# "It goes on in the background" stood there for good, also above "A helper finished".
_BESIDE = "In the background"
_ENDED_BY = {"cancelled": "You stopped it", "closed": "Cagentic was closed"}


def reported(message: dict) -> dict[str, Any]:
    """The step that a chat shows for a job in the background that has ended: all that an ordinary
    one has, from its call and from its result. *message* is one of `background.message`."""
    job, result = message["_job"], str(message.get("content") or "").partition("\n")[2]
    title, stopped = job["title"], _ENDED_BY.get(job["status"], "")
    failed, first = job["status"] == "failed", result.partition("\n")[0]
    did: tuple[str, ...]
    if job["kind"] == "bash":
        name, did = "command_report", COMMAND_ENDED
        said = told("run_bash", {"command": title}, result, title) | {"step": did[0]}
    else:
        name, did = "helper_report", HELPER_UNFINISHED if failed or stopped else HELPER_ENDED
        why = first[6:].strip() if failed else ""
        said = _helped(title, failed or bool(stopped), why, result)
        said["step"] = did[0]
    if stopped:
        said |= {"went": "unrun", "outcome": stopped}
    return {
        "id": job["id"],
        "job": job["id"],
        "name": name,
        "summary": title,
        "ok": not failed and not stopped,
        "first_line": first[:300],
        "result": result,
        "label": did[0],
        "label_plural": did[1],
        "did": did[-2:],
        "ask": did[0],
        "doing": did[0],
        **said,
    }


def _step(
    tool: str, went: str, name: str, about: str, outcome: str, body: dict[str, Any] | None
) -> dict[str, Any]:
    return {"went": went, "step": step_name(tool, about, name), "outcome": outcome, "body": body}


def _reason(known: tuple[tuple[str, str], ...], message: str) -> str:
    for begins, words in known:
        if found := re.match(begins, message, re.IGNORECASE):
            return words.format(why=_sentence(found.groupdict().get("why") or "")).rstrip(": ")
    return ""


def _outcome(tool: str, args: dict, first: str, result: str, about: str) -> str:
    rows = [line for line in result.splitlines() if not line.startswith("[")]
    if first.startswith("(no "):
        return "None" if "_list" in tool else "Nothing found"
    if tool in _SHOWN_ELSEWHERE or tool in SHELL_TOOLS or _HTTP.match(first):
        return _BESIDE if tool == "bash_async" else ""
    if tool == "checklist":
        marks = [mark for mark, _ in _checklist(args)]
        done = marks.count("\u2713")
        return f"{done} of {len(marks)} done" if done else _count(len(marks), "step") * bool(marks)
    if tool == "web_search":
        return _count(sum(row.startswith("- ") for row in rows), "result")
    if tool == research.TOOL:
        return _count(len(research.sources_in(result)), "page") + " read"
    if tool in _ROWS:
        return _count(len([row for row in rows if row.strip()]), *_ROWS[tool])
    said = re.sub(r"^OK:\s*", "", first)
    if tool == "create_image":
        return ""
    if size := _SIZE.match(said):
        more = size[1] + (f", {size[2]}" if size[2] else "")
        if about or not _HAS_IDS.match(tool):
            return more
        # "Updated an event", by its id: which one is only in the answer.
        return _bare(said[: size.start(1) - 1]).strip() + ", " + more
    if change := _CHANGE.match(said):
        added, removed = int(change[1]), int(change[2])
        if added and removed:
            return f"+{added:,} \u2212{removed:,}"
        return _count(added, "line") + " added" if added else _count(removed, "line") + " removed"
    if "already has exactly this text" in said:
        return "Nothing to change"
    if items := _ITEMS.match(said):
        return _count(int(items[1]), items[2])
    if checked := re.match(r"syntax check: (.+)", said):
        return _sentence(checked[1])
    said = _bare(said)
    # Anything longer opens under the step, and a title beside itself says nothing.
    told_already = _NOTHING_NEW.match(said) or (about and said.lower().startswith(about.lower()))
    return "" if told_already or not first.startswith("OK:") else _sentence(said)


def _bare(said: str) -> str:
    """The name of a thing without its mark and its number, and what was done to it."""
    return re.sub(r"^\[.\] |^(?:done|deleted|done for this time): ", "", _ID.sub("", said))


def _sentence(text: str, limit: int = 90) -> str:
    """The first sentence of *text*, with a capital letter and no more than *limit* characters."""
    text = " ".join(text.split())
    text = re.split(r"(?<=[\w)'\"])\. (?=[A-Z])", text, maxsplit=1)[0].rstrip(".")
    if len(text) > limit:
        cut = text.rfind(" ", limit // 2, limit)
        text = text[: cut if cut > 0 else limit].rstrip(" ,.;:") + "\u2026"
    return text[:1].upper() + text[1:]


def _count(n: int, one: str, many: str = "") -> str:
    return f"{n:,} {one if n == 1 else many or one + 's'}"


def _body(tool: str, args: dict, result: str, outcome: str) -> dict[str, Any] | None:
    """What opens under a step, or None when its line is all there is.

    `command` is what was run and `text` what came back. `diff` stands for `text` where a file was
    changed, and with `error` it is the tool's own message. `path` is the file that was read or,
    with `wrote`, written, and with `opens` one that a click may open. It is `gone` if that was
    undone and there was no such file before. `url` is a page, `note` a word about how a command was
    run, and `more` counts the characters that are left out. With `markdown` the text is drawn as a
    reply is.
    """
    if tool in _SHOWN_ELSEWHERE:
        return None
    shown: dict[str, Any] = {}
    first, _, rest = result.partition("\n")
    if tool in SHELL_TOOLS:
        shown["command"] = str(args.get("command") or "")
        text = _printed(result)
        if "NOTE: NOT sandboxed" in result:
            shown["note"] = "Nothing limited what this command could reach."
    elif first.startswith("ERROR"):
        text = RAISED.sub("", first[6:].strip()) + ("\n" + rest if rest else "")
        if _HAS_IDS.match(tool):
            text = _FOR_THE_MODEL.sub("", _ID.sub("", text)).rstrip("\n")
        # What a mailbox or a connected tool says after its first sentence is meant for the person.
        all_said = _sentence(text, 10_000)
        if tool.startswith(_SPEAKS) and len(" ".join(text.split()).rstrip(".")) > len(all_said):
            all_said = text
        if all_said == outcome:
            return None
        shown["error"] = shown["prose"] = True
    elif tool in EDIT_TOOLS:
        shown["wrote"], shown["diff"] = True, _change(tool, args)
        text = "" if shown["diff"] else str(args.get("content") or args.get("new_content") or "")
        if text and re.search(r"(?i)\.(?:docx|xlsx|pptx|pdf)$", str(args.get("path") or "")):
            shown["prose"] = shown["markdown"] = True  # what the document says, and looks like
    elif tool == research.TOOL:
        # What the pages say, and how to write the report, is for the model.
        head, _, _ = result.partition("\n\n")
        text = head.replace("\nSources:\n", "\n\n")
        shown["markdown"] = True
    else:
        # The first line of these is a heading, which the step has said already.
        said_already = first.startswith("OK:") or bool(
            _HTTP.match(first) or tool not in _ROWS and _SIZE.match(first)
        )
        text = rest if said_already else result
        if _HAS_IDS.match(tool):
            text = _FOR_THE_MODEL.sub("", _ID.sub("", text))
        elif tool == "note_get":
            text = re.sub(r"^--- .+ ---\n", "", text)  # the file it is kept in
        if first.startswith("(no ") and "\n" not in text.strip() or text.strip() == "(empty)":
            text = ""
        text = textwrap.dedent(text)
        if tool == "checklist":
            text = "\n".join(f"{mark} {item}" for mark, item in _checklist(args))
        shown["url"] = str(args.get("url") or "") if tool == "web_fetch" else ""
    if (tool in EDIT_TOOLS or tool == "read_file") and not first.startswith("ERROR"):
        shown["path"] = str(args.get("path") or "")
        shown["opens"] = open_file.opens(shown["path"])
    text = _LEFT_OUT.sub("\u2026 \\1 left out \u2026", text.strip("\n").rstrip())
    if len(text) > LIMIT:
        shown["more"], text = len(text) - LIMIT, text[:LIMIT]
    shown["text"] = text
    if _PROSE.match(tool):
        shown["prose"] = True
        shown["markdown"] = not shown.get("error") and _is_markdown(tool, args, first)
    if tool == "create_image":
        if made := _MADE.match(first):
            shown["text"] = str(args.get("prompt") or "")
            shown |= {"path": made[1], "opens": True, "prose": True, "picture": made[1]}
        elif _NO_MODEL.search(first):
            return {"needs": "picture model"}  # the page has a button for it
    shown = {key: value for key, value in shown.items() if value}
    return shown if shown.keys() & {"command", "text", "diff", "path", "url"} else None


def _is_markdown(tool: str, args: dict, first: str) -> bool:
    """Whether this is written the way a reply is, with headings, lists and bold words."""
    if tool == "skill":
        return args.get("op") != "list" and str(args.get("file") or ".md").endswith(".md")
    if tool in ("web_fetch", "browser_read"):
        return args.get("view") != "source" and not _A_FILE.match(first)
    return tool == "note_get"


def _checklist(args: dict) -> list[tuple[str, str]]:
    """The model's checklist, a mark and a text for each line."""
    marks = {"pending": "\u25cb", "done": "\u2713", "cancelled": "\u2717", "failed": "\u2717"}
    try:
        items = checklist(args.get("items") or [])
    except ValueError:
        return []
    return [(marks.get(item["status"], "\u2192"), item["text"]) for item in items]


def _printed(result: str) -> str:
    """What a command printed, without the lines around it that tell the model how to go on."""
    lines = result.split("\n")
    if _EXIT.match(lines[0]) or lines[0].startswith(("ERROR:", "OK:")):
        del lines[0]
    return "\n".join(
        line
        for line in lines
        if not (
            _STREAM.match(line)
            or line.startswith(("NOTE: ", "  \u21b3 "))
            or line in ("(no output)", "(no output so far)")
        )
    )


def _change(tool: str, args: dict) -> str:
    """What an edit changed, as the lines of a patch, from what the call replaced."""
    edits = args.get("edits") if tool == "multi_edit" else [args]
    patches = []
    for edit in edits if isinstance(edits, list) else []:
        if not isinstance(edit, dict):
            continue
        old, new = edit.get("old_string"), edit.get("new_string")
        if isinstance(old, str) and isinstance(new, str):
            lines = diff.render(old, new, "", max_lines=400, colorize=False).split("\n")
            # Not "--- a/" and "@@ -1 +1 @@": the lines are counted within the edit here.
            patches.append("\n".join(line for line in lines[2:] if not line.startswith("@@")))
    return "\n\n".join(patch for patch in patches if patch)
