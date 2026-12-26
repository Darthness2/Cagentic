"""Human phrasing for tool activity.

Every front end shows the same tool runs — the terminal, the web page, and the
phone — and `list_dir` means nothing to somebody who did not write it. The
phrasing lives here rather than in each renderer so the three cannot drift, and
so the gateway can ship the label alongside the event instead of asking clients
to keep their own copy of a 99-entry table.

Phrases are past tense: by the time one is rendered the tool has run.
"""

from __future__ import annotations

# Settings > Tools shows the groups by what they let the assistant do, not by their internal names,
# and the model is told the same name for one that is off. A group missing here still appears (under
# its own name), so adding one to TOOL_GROUPS cannot hide it.
GROUP_LABELS: dict[str, tuple[str, str]] = {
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
    "life": ("Goals and calendar", "Goals, events, scheduled routines and your inbox"),
    "browser": ("Browser", "See and act in your Chrome, signed in as you are there"),
    "mcp": ("MCP servers", "Tools from the MCP servers you configured"),
    "interaction": ("Questions", "Ask you a question when a choice is yours"),
    "widgets": ("Charts and tables", "Draw charts, tables and cards in replies"),
    "system": ("System", "Time, diagnostics and environment facts"),
}

# name -> (one, many). `many` carries a `{n}` slot for the collapsed form.
_LABELS: dict[str, tuple[str, str]] = {
    # -- files and code ----------------------------------------------------
    "list_dir": ("Listed folder", "Listed {n} folders"),
    "read_file": ("Read file", "Read {n} files"),
    "write_file": ("Wrote file", "Wrote {n} files"),
    "edit_file": ("Edited file", "Edited {n} files"),
    "multi_edit": ("Edited file", "Edited {n} files"),
    "replace_lines": ("Replaced lines", "Replaced lines in {n} files"),
    "notebook_edit": ("Edited notebook", "Edited {n} notebooks"),
    "glob": ("Searched for files", "Ran {n} file searches"),
    "grep": ("Searched in files", "Ran {n} searches in files"),
    "check_syntax": ("Checked syntax", "Checked syntax {n} times"),
    # -- shell -------------------------------------------------------------
    "run_bash": ("Ran command", "Ran {n} commands"),
    "bash_async": ("Started command", "Started {n} commands"),
    "powershell": ("Ran PowerShell", "Ran {n} PowerShell commands"),
    # -- web ---------------------------------------------------------------
    "web_search": ("Searched the web", "Ran {n} web searches"),
    "web_fetch": ("Fetched a page", "Fetched {n} pages"),
    # -- browser -----------------------------------------------------------
    "browser_open": ("Opened the browser", "Opened the browser {n} times"),
    "browser_close": ("Closed the browser", "Closed the browser {n} times"),
    "browser_navigate": ("Opened a page", "Opened {n} pages"),
    "browser_read": ("Read the page", "Read {n} pages"),
    "browser_click": ("Clicked the page", "Made {n} clicks"),
    "browser_click_at": ("Clicked the page", "Made {n} clicks"),
    "browser_fill": ("Filled a field", "Filled {n} fields"),
    "browser_scroll": ("Scrolled the page", "Scrolled {n} times"),
    "browser_screenshot": ("Took a screenshot", "Took {n} screenshots"),
    "browser_links": ("Listed links", "Listed links {n} times"),
    "browser_tabs": ("Listed tabs", "Listed tabs {n} times"),
    "browser_eval": ("Ran page script", "Ran {n} page scripts"),
    "browser_download": ("Downloaded a file", "Downloaded {n} files"),
    "browser_status": ("Checked the browser", "Checked the browser {n} times"),
    # -- notes -------------------------------------------------------------
    "note_write": ("Saved a note", "Saved {n} notes"),
    "note_get": ("Read a note", "Read {n} notes"),
    "note_list": ("Listed notes", "Listed notes {n} times"),
    "note_search": ("Searched notes", "Ran {n} note searches"),
    "note_delete": ("Deleted a note", "Deleted {n} notes"),
    # -- tasks -------------------------------------------------------------
    "task_create": ("Started a task", "Started {n} tasks"),
    "task_list": ("Listed tasks", "Listed tasks {n} times"),
    "task_get": ("Checked a task", "Checked {n} tasks"),
    "task_status": ("Checked a task", "Checked {n} tasks"),
    "task_output": ("Read task output", "Read output from {n} tasks"),
    "task_update": ("Updated a task", "Updated {n} tasks"),
    "task_delete": ("Deleted a task", "Deleted {n} tasks"),
    "task_stop": ("Stopped a task", "Stopped {n} tasks"),
    "task_wait": ("Waited for a task", "Waited for {n} tasks"),
    "todo_write": ("Updated the todo list", "Updated the todo list {n} times"),
    # -- goals, calendar, email, inbox -------------------------------------
    "goal_create": ("Added a goal", "Added {n} goals"),
    "goal_list": ("Listed goals", "Listed goals {n} times"),
    "goal_update": ("Updated a goal", "Updated {n} goals"),
    "goal_delete": ("Deleted a goal", "Deleted {n} goals"),
    "calendar_event_add": ("Added an event", "Added {n} events"),
    "calendar_event_list": ("Checked the calendar", "Checked the calendar {n} times"),
    "calendar_event_update": ("Updated an event", "Updated {n} events"),
    "calendar_event_delete": ("Deleted an event", "Deleted {n} events"),
    "calendar_connection_create": ("Added a calendar", "Added {n} calendars"),
    "calendar_connection_list": ("Listed calendars", "Listed calendars {n} times"),
    "calendar_connection_sync": ("Synced a calendar", "Synced {n} calendars"),
    "calendar_connection_delete": ("Removed a calendar", "Removed {n} calendars"),
    "email_connection_create": ("Added a mailbox", "Added {n} mailboxes"),
    "email_connection_list": ("Listed mailboxes", "Listed mailboxes {n} times"),
    "email_connection_sync": ("Synced a mailbox", "Synced {n} mailboxes"),
    "email_connection_delete": ("Removed a mailbox", "Removed {n} mailboxes"),
    "inbox_capture": ("Saved to the inbox", "Saved {n} items to the inbox"),
    "inbox_list": ("Checked the inbox", "Checked the inbox {n} times"),
    "inbox_update": ("Updated an inbox item", "Updated {n} inbox items"),
    "inbox_delete": ("Deleted an inbox item", "Deleted {n} inbox items"),
    # -- reminders, routines, notifications --------------------------------
    "reminder_add": ("Set a reminder", "Set {n} reminders"),
    "reminder_list": ("Checked reminders", "Checked reminders {n} times"),
    "reminder_update": ("Updated a reminder", "Updated {n} reminders"),
    "reminder_done": ("Completed a reminder", "Completed {n} reminders"),
    "reminder_delete": ("Deleted a reminder", "Deleted {n} reminders"),
    "routine_create": ("Added a routine", "Added {n} routines"),
    "routine_list": ("Listed routines", "Listed routines {n} times"),
    "routine_update": ("Updated a routine", "Updated {n} routines"),
    "routine_delete": ("Deleted a routine", "Deleted {n} routines"),
    "notification_list": ("Checked notifications", "Checked notifications {n} times"),
    "notification_update": ("Updated a notification", "Updated {n} notifications"),
    # -- chats and briefings -----------------------------------------------
    "chat_search": ("Searched past chats", "Ran {n} chat searches"),
    "chat_get": ("Read a past chat", "Read {n} past chats"),
    "brief": ("Prepared a briefing", "Prepared {n} briefings"),
    "personal_briefing": ("Prepared your briefing", "Prepared {n} briefings"),
    # -- MCP ---------------------------------------------------------------
    "mcp_call": ("Used a connected tool", "Used {n} connected tools"),
    "mcp_list_servers": ("Listed connections", "Listed connections {n} times"),
    "mcp_list_tools": ("Listed connected tools", "Listed connected tools {n} times"),
    "mcp_list_prompts": ("Listed MCP prompts", "Listed MCP prompts {n} times"),
    "mcp_get_prompt": ("Loaded an MCP prompt", "Loaded {n} MCP prompts"),
    "mcp_list_resources": ("Listed resources", "Listed resources {n} times"),
    "mcp_read_resource": ("Read a resource", "Read {n} resources"),
    "mcp_restart": ("Restarted a connection", "Restarted {n} connections"),
    # -- workspace and modes -----------------------------------------------
    "set_workspace": ("Changed workspace", "Changed workspace {n} times"),
    # -- git ---------------------------------------------------------------
    "git_status": ("Checked git status", "Checked git status {n} times"),
    "git_diff": ("Reviewed the diff", "Reviewed {n} diffs"),
    "git_log": ("Read the commit log", "Read the commit log {n} times"),
    "git_commit": ("Committed", "Made {n} commits"),
    "push_workspace": ("Switched workspace", "Switched workspace {n} times"),
    "pop_workspace": ("Returned to the previous workspace", "Returned workspace {n} times"),
    "enter_plan_mode": ("Started planning", "Started planning {n} times"),
    "exit_plan_mode": ("Finished planning", "Finished planning {n} times"),
    "config_get": ("Read a setting", "Read {n} settings"),
    "config_set": ("Changed a setting", "Changed {n} settings"),
    # -- everything else ---------------------------------------------------
    "agent_call": ("Asked a helper", "Asked {n} helpers"),
    "agent_call_async": ("Started a helper", "Started {n} helpers"),
    "ask_user_question": ("Asked you a question", "Asked you {n} questions"),
    "skill": ("Used a skill", "Used {n} skills"),
    "skill_save": ("Saved a skill", "Saved {n} skills"),
    # What it changes is shown as a line of its own; this is for looking something up.
    "memory": ("Used memory", "Used memory {n} times"),
    "tool_search": ("Looked for a tool", "Looked for tools {n} times"),
    "show_widget": ("Showed a card", "Showed {n} cards"),  # a chart, a table, the weather
    "sleep": ("Waited", "Waited {n} times"),
}

# Verbs that read naturally in the past tense when a name has to be guessed at.
_PAST_TENSE = {
    "add": "Added",
    "call": "Called",
    "cancel": "Cancelled",
    "check": "Checked",
    "clear": "Cleared",
    "close": "Closed",
    "create": "Created",
    "delete": "Deleted",
    "edit": "Edited",
    "fetch": "Fetched",
    "get": "Read",
    "list": "Listed",
    "open": "Opened",
    "read": "Read",
    "remove": "Removed",
    "run": "Ran",
    "save": "Saved",
    "search": "Searched",
    "send": "Sent",
    "set": "Set",
    "start": "Started",
    "stop": "Stopped",
    "sync": "Synced",
    "update": "Updated",
    "write": "Wrote",
}


def label_pair(name: str) -> tuple[str, str]:
    """The singular phrase and the plural template (`{n}` slot) for one tool.

    Clients need both: they collapse consecutive runs themselves, so they have to
    be able to say "Listed 4 directories" without another round trip.
    """
    key = str(name or "").strip()
    if not key:
        return ("Used a tool", "Used {n} tools")
    return _LABELS.get(key) or _derive(key)


def describe_tool(name: str, count: int = 1) -> str:
    """A human phrase for one tool, or for `count` consecutive runs of it.

    Unknown names still have to read as English: MCP servers contribute tools at
    runtime, and anybody can add one, so this never falls back to the raw
    identifier when it can help it.
    """
    one, many = label_pair(name)
    if count <= 1:
        return one
    return many.format(n=count)


def _derive(name: str) -> tuple[str, str]:
    """Best effort for a tool this table has never seen."""
    parts = [p for p in name.replace("-", "_").split("_") if p]
    if not parts:
        return ("Used a tool", "Used {n} tools")
    # `note_write` and `write_file` both occur, so check either end for a verb.
    for index in (0, -1):
        verb = _PAST_TENSE.get(parts[index].lower())
        if not verb:
            continue
        rest = parts[1:] if index == 0 else parts[:-1]
        subject = " ".join(rest)
        if subject:
            return (f"{verb} {subject}", f"{verb} {subject} ×{{n}}")
        return (verb, f"{verb} {{n}} times")
    readable = " ".join(parts)
    return (f"Used {readable}", f"Used {readable} {{n}} times")


# The one line over a reply's folded steps: "Read 2 files, ran a command". A step's own row has
# its target beside it ("Read file  notes.md"), so the table above does without an article; a
# line that stands alone can't. Steps that are the same thing to a person share a phrase here.
_DID: dict[str, tuple[str, str]] = {
    "list_dir": ("Looked in a folder", "Looked in {n} folders"),
    "read_file": ("Read a file", "Read {n} files"),
    "write_file": ("Wrote a file", "Wrote {n} files"),
    "edit_file": ("Edited a file", "Edited {n} files"),
    "multi_edit": ("Edited a file", "Edited {n} files"),
    "replace_lines": ("Edited a file", "Edited {n} files"),
    "notebook_edit": ("Edited a notebook", "Edited {n} notebooks"),
    "glob": ("Looked for files", "Looked for files"),
    "grep": ("Searched in files", "Searched in files"),
    "run_bash": ("Ran a command", "Ran {n} commands"),
    "powershell": ("Ran a command", "Ran {n} commands"),
    "bash_async": ("Started a command", "Started {n} commands"),
    "web_search": ("Searched the web", "Searched the web"),
    "web_fetch": ("Read a web page", "Read {n} web pages"),
    "browser_open": ("Used the browser", "Used the browser"),
    "browser_close": ("Used the browser", "Used the browser"),
    "browser_navigate": ("Used the browser", "Used the browser"),
    "browser_read": ("Used the browser", "Used the browser"),
    "browser_click": ("Used the browser", "Used the browser"),
    "browser_click_at": ("Used the browser", "Used the browser"),
    "browser_fill": ("Used the browser", "Used the browser"),
    "browser_scroll": ("Used the browser", "Used the browser"),
    "browser_screenshot": ("Used the browser", "Used the browser"),
    "browser_links": ("Used the browser", "Used the browser"),
    "browser_tabs": ("Used the browser", "Used the browser"),
    "browser_eval": ("Used the browser", "Used the browser"),
    "browser_status": ("Used the browser", "Used the browser"),
    "note_search": ("Searched your notes", "Searched your notes"),
    "note_list": ("Looked at your notes", "Looked at your notes"),
    "chat_search": ("Searched your chats", "Searched your chats"),
    "todo_write": ("Kept a checklist", "Kept a checklist"),
    "brief": ("Kept a short note", "Kept a short note"),
    "set_workspace": ("Changed the working folder", "Changed the working folder"),
    "push_workspace": ("Changed the working folder", "Changed the working folder"),
    "pop_workspace": ("Changed the working folder", "Changed the working folder"),
}


def activity_pair(name: str) -> tuple[str, str]:
    """How a finished step is told in the line over all of them: one, and `{n}` of them."""
    return _DID.get(str(name or "").strip()) or label_pair(name)


def is_known_tool(name: str) -> bool:
    """Whether the phrasing is curated rather than guessed."""
    return str(name or "") in _LABELS


# What an approval prompt is asking to do. The table above is past tense
# ("Ran command") because it labels finished work; a prompt is asked before the
# tool runs, so it needs the request form. Every tool that can ask is here (a test
# holds that): the fallback asks for a yes to "Use todo write".
_ASKS: dict[str, str] = {
    "read_file": "Read a file",
    "list_dir": "Look in a folder",
    "grep": "Search in files",
    "glob": "Find files",
    "git_status": "Look at the git status",
    "git_diff": "Look at the git changes",
    "git_log": "Look at the git history",
    "git_commit": "Commit to git",
    "push_workspace": "Change the working folder",
    "pop_workspace": "Go back to the previous folder",
    "enter_plan_mode": "Plan first, change nothing yet",
    "exit_plan_mode": "Start on this plan",
    "todo_write": "Update its checklist",
    "brief": "Keep a short note for itself",
    "task_create": "Add a task",
    "task_update": "Change a task",
    "task_delete": "Delete a task",
    "task_wait": "Wait for a background job",
    "task_stop": "Stop a background job",
    "skill": "Use a skill",
    "skill_save": "Save a skill",
    "memory": "Change what it remembers",
    "chat_search": "Search your chats",
    "chat_get": "Read one of your chats",
    "reminder_add": "Create a reminder",
    "reminder_done": "Tick off a reminder",
    "reminder_update": "Change a reminder",
    "reminder_delete": "Delete a reminder",
    "goal_create": "Add a goal",
    "goal_update": "Change a goal",
    "goal_delete": "Delete a goal",
    "calendar_event_add": "Add to your calendar",
    "calendar_event_update": "Change a calendar event",
    "calendar_event_delete": "Delete a calendar event",
    "calendar_connection_create": "Connect a calendar",
    "calendar_connection_sync": "Refresh a calendar",
    "calendar_connection_delete": "Disconnect a calendar",
    "notification_update": "Change a notification",
    "inbox_capture": "Add to your inbox",
    "inbox_update": "Change something in your inbox",
    "inbox_delete": "Delete something from your inbox",
    "email_connection_create": "Connect an email account",
    "email_connection_sync": "Check an email account",
    "email_connection_delete": "Disconnect an email account",
    "routine_create": "Create a routine",
    "routine_update": "Change a routine",
    "routine_delete": "Delete a routine",
    "mcp_get_prompt": "Use a prompt from a connected tool",
    "mcp_restart": "Restart a connected tool",
    "browser_scroll": "Scroll in the browser",
    "browser_close": "Close a browser tab",
    "gh_create_issue": "Create a GitHub issue",
    "github_api": "Use the GitHub API",
    "team_create": "Create a team",
    "team_delete": "Delete a team",
    "teammate_create": "Add a teammate",
    "teammate_delete": "Remove a teammate",
    "send_message": "Message a teammate",
    "coordinator_tick": "Let the team work",
    "coordinator_run": "Let the team work",
    "run_bash": "Run a command",
    "bash_async": "Run a command in the background",
    "powershell": "Run a PowerShell command",
    "write_file": "Write a file",
    "edit_file": "Edit a file",
    "multi_edit": "Edit a file",
    "replace_lines": "Edit a file",
    "notebook_edit": "Edit a notebook",
    "web_fetch": "Open a web page",
    "web_search": "Search the web",
    "browser_open": "Open the browser",
    "browser_navigate": "Open a page in the browser",
    "browser_click": "Click in the browser",
    "browser_click_at": "Click in the browser",
    "browser_fill": "Type into a page",
    "browser_eval": "Run a script in the page",
    "browser_download": "Download a file",
    "note_write": "Save a note",
    "note_delete": "Delete a note",
    "set_workspace": "Change the working folder",
    "config_set": "Change a setting",
    "mcp_call": "Use a connected tool",
    "agent_call": "Start a helper agent",
    "agent_call_async": "Start a helper agent",
}

# "Deleted a goal" is asked as "Delete a goal". It used to be "Use goal delete".
_PRESENT = {past: verb.capitalize() for verb, past in _PAST_TENSE.items()} | {
    "Asked": "Ask",
    "Changed": "Change",
    "Clicked": "Click",
    "Committed": "Commit",
    "Completed": "Complete",
    "Downloaded": "Download",
    "Filled": "Fill",
    "Finished": "Finish",
    "Loaded": "Load",
    "Looked": "Look",
    "Prepared": "Prepare",
    "Replaced": "Replace",
    "Restarted": "Restart",
    "Returned": "Return",
    "Reviewed": "Review",
    "Scrolled": "Scroll",
    "Showed": "Show",
    "Switched": "Switch",
    "Took": "Take",
    "Used": "Use",
    "Waited": "Wait",
}


def permission_label(name: str) -> str:
    """The heading of an approval prompt for one tool: "Run a command"."""
    key = str(name or "").strip()
    if key in _ASKS:
        return _ASKS[key]
    verb, space, rest = label_pair(key)[0].partition(" ")
    return _PRESENT.get(verb, verb) + space + rest


# Verbs whose last letter doubles; the rest follow the rule in `running_label`.
_DOUBLED = {"Cancel", "Commit", "Get", "Let", "Plan", "Run", "Set", "Stop"}


def running_label(name: str) -> str:
    """The same step while it is going on: "Running a command"."""
    key = str(name or "").strip()
    if key == "enter_plan_mode":
        return "Making a plan"
    verb, space, rest = permission_label(key).partition(" ")
    if verb in _DOUBLED:
        verb += verb[-1]
    elif verb.endswith("e") and not verb.endswith("ee"):
        verb = verb[:-1]
    return verb + "ing" + space + rest


def always_label(name: str) -> str:
    """What "Always allow" covers, on its button: "writing any file", not "this tool"."""
    words = running_label(name)
    words = words[0].lower() + words[1:]
    return words.replace(" a file", " any file").replace(" a connected tool", " any connected tool")
