# Cagentic

Your local personal AI assistant — a terminal companion like Claude or ChatGPT, but powered by [Ollama](https://ollama.com) running on your own machine. Everything stays local.

Cagentic **remembers things about you** across sessions, keeps a persistent reminder list, searches the web, edits files, runs shell commands, and bridges out to external services like Notion, Google Drive, and Slack through MCP (Model Context Protocol) servers. It's the friend who keeps your calendar straight and remembers the small things — and it never sends your data to someone else's cloud.

## What it can do

- **Remember things** — `note_write` / `note_get`: ask it to remember your dietary preferences, partner's birthday, or weekly schedule once, and it'll surface them when relevant.
- **Reminders that survive** — `reminder_add "call mom" when="tomorrow"` — persistent, separate from per-session todos.
- **Web search & fetch** — DuckDuckGo search, full-page fetch with optional HTML-strip for readability.
- **Files & shell** — read/edit/create files, run shell commands (each one asks for approval unless you `/yolo`).
- **Reads PDFs & Word docs** — `read_file` extracts text from `.pdf` and `.docx` files, so you can ask Cagentic to summarize a contract, pull dates out of an invoice, or review a résumé without converting anything first.
- **MCP bridges** — point Cagentic at any MCP server (Notion, Google Drive, Slack,
  your own) and it can call their tools, read their resources and use their prompt
  templates. Two transports: `command` launches a local server over stdio, `url`
  reaches a hosted one over Streamable HTTP (JSON or SSE, session id carried for
  you). The protocol revision is negotiated, falling back for older servers.
- **Controls your browser** — a companion Chrome extension lets Cagentic read pages, open tabs, click links, and fill forms in your actual browser.
- **Web UI** — `/gateway` starts a local web app: the full assistant in a browser tab, with tool approvals shown right on the page.
- **Rich answers in the tab** — the assistant can draw bar/line/pie charts, tables, stat blocks and progress bars in a responsive output workspace instead of dumping an ASCII table into the chat.
- **Personal OS data** — goals, calendar events, deadlines, a unified inbox and scheduled AI routines are stored locally and available to the assistant as tools (the `life` group). Ask for them in chat; there is no separate dashboard to keep in sync.
- **Conversations persist** — sessions auto-save to `~/.config/cagentic/sessions/`. `/resume` to come back to one.
- **Background jobs** — slow shell commands run in the background; their output gets injected back into the conversation when they finish.
- **Git** — `git_status`, `git_diff`, `git_log` and `git_commit` for reviewing and
  recording your own work. Reading the repo never prompts; committing goes through
  the approval gate. Push, fetch, reset and rebase are deliberately left to
  `run_bash`, so reaching a remote is always an explicit, visible decision.
- **GitHub integration** (optional) — list repos, read files, browse issues/PRs with a personal access token.
- **Full coding agent** (absorbed from Collama) — atomic `multi_edit` batches, parser-only `check_syntax` for 12+ languages, Jupyter `notebook_edit`, a workspace directory stack for sub-projects, PowerShell support, sub-agents (`agent_call` / `agent_call_async`) that report what they did and can be narrowed to a toolset — several read-only ones run in parallel —, a persistent cross-session task graph, and an `/effort low|medium|high` dial for how hard the model works.
- **Agent teams** (optional, `/groups enable teams`) — long-lived teammate personas with mailboxes; a coordinator processes each teammate's mail by forking sub-agents and can auto-claim matching tasks from the task graph.
- **Lifecycle hooks** — deterministic scripts that run on agent events, declared
  under `"hooks"` in `config.json`. A `PreToolUse` handler exiting 2 blocks the
  call outright (it beats `/yolo`); exit 1 allows it with a note; exit 0 allows,
  and anything the handler prints on stdout reaches the model as context. A hook
  that crashes, hangs or is missing fails open — it can never be the reason the
  agent stops working. `/hooks` shows what's configured.
- **Project settings** — a repo can check in `.cagentic/settings.json` with its own
  `permissions`, `tool_groups` and `model`; `.cagentic/commands/*.md` become slash
  commands and `.cagentic/skills/*.md` become skills, both shadowing your personal
  copies. Two things a *committed* file may never do, because it arrives with a
  `git clone`: grant a permission (an allow rule skips the approval prompt
  entirely) or declare an MCP server (which is a command Cagentic spawns). Both are
  honoured only from the gitignored `settings.local.json`. Denies work from either.
- **Multi-provider** — use Ollama locally, or connect OpenAI and Anthropic for cloud models when you need more power.
- **LAN access** — to reach the web UI from another machine, set `"gateway": {"lan": true, "token": "<secret>"}` in `~/.config/cagentic/config.json` (LAN exposure is off by default; the token is required on every request).

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com) running locally (`ollama serve`)
- A model with native tool calling. This matters more than raw quality: Cagentic
  is a tool-calling loop, and a model that emits a malformed call is a model that
  cannot do the work. Roughly, bigger is the difference between "helps" and
  "fights you":
  - `qwen3-coder:30b` — **recommended**, ~18 GB VRAM. Reliable tool calls and
    genuinely useful on code.
  - `qwen3:14b` — ~9 GB. The best of the small options.
  - `qwen3:8b` / `llama3.1:8b` — ~5 GB. Fine for chat; expect dropped and
    malformed tool calls on longer agentic runs.
  - `llama3.2` — ~2 GB. Chat only. Cagentic will fall back to its text tool
    protocol and the experience will be poor.

```bash
ollama pull qwen3-coder:30b
```

Cagentic ships a 32k context window (`ollama.num_ctx`). It needs it: the tool
definitions and system prompt are a fixed cost on every request that no amount
of compaction can shrink. Run `cagentic --doctor` — the `context_floor` check
reports exactly what that costs against your model's window and fails if the two
are mismatched.

## Install

### One-liner (macOS & Linux)

```bash
curl -fsSL https://raw.githubusercontent.com/Darthness2/Cagentic/main/install.sh | bash
```

### From source

```bash
git clone https://github.com/Darthness2/Cagentic.git ~/cagentic
cd ~/cagentic
pip install -e .
```

### From PyPI

```bash
pip install cagentic
```

Not published yet — the release workflow is wired up and publishes on a `v*`
tag once the CI matrix is green, so the first tag is the first release.

Optional extras: `cagentic[code]` adds syntax highlighting for code blocks,
`cagentic[performance]` sharpens token counting with tiktoken. Neither
changes what Cagentic can do — the core stays at four runtime dependencies.

## Desktop app

Cagentic also runs as a desktop app: the same interface as the web UI, in its
own window, with no terminal and no browser tab.

- **Windows, no Python needed:** download `Cagentic-Setup-<version>.exe` from
  the [releases](https://github.com/Darthness2/Cagentic/releases) (or the
  `cagentic-windows` artifact of the latest *Desktop* workflow run) and run it.
  It installs for your user only, so it never asks for an administrator.
- **From source, any platform:** `python run.py --desktop`, or
  `pip install "cagentic[desktop]"` and then `cagentic-desktop`.

On first launch it finds Ollama for you: it starts Ollama if it is installed but
not running, links to the download if it isn't, and offers to fetch a starter
model if you have none, with a progress bar. After that it opens straight into
your chats. Launching it again brings the open window forward.

Closing the window doesn't quit Cagentic: it keeps running in the system tray,
so routines fire and the Chrome extension stays connected. Open it again from
the tray icon (or by launching it again), and quit it from the tray menu. The
same menu has **Start when I sign in**, which launches Cagentic hidden in the
tray at sign-in; the Windows installer offers it as a checkbox too. On macOS,
or a Linux desktop without a tray, closing the window quits. If the app won't
start, its log is `~/.config/cagentic/logs/desktop.log`.

The installed Windows app updates itself. It checks GitHub for a new release
when it opens and every six hours; when there is one, a card in the corner says
**Cagentic 0.2.0 is available** with an **Update and restart** button, which
downloads the installer, checks it, installs it with only a progress bar and
reopens Cagentic. **Later** hides the card until the next version; Settings →
Updates and the tray menu both have **Check for updates**. The installer isn't code-signed, so each release
is signed with the project's own key instead, and the app runs nothing that
doesn't carry that signature. Releasing is in
[`packaging/release/README.md`](packaging/release/README.md).

To build the Windows app yourself:

```bash
python -m pip install -e ".[desktop]" pyinstaller
python packaging/windows/build.py   # dist/Cagentic/, a portable zip, and the installer if Inno Setup is installed
```

## Quickstart

```bash
cagentic                                           # interactive REPL
cagentic -p "remind me to call mom tonight"        # one-shot
cagentic --name Sam                                # save your name
cagentic -m qwen3:14b                              # pick a model for this session
cagentic --no-yolo                                 # require tool approval
```

Running `cagentic` opens the conversational prompt. On the first run, installed
Ollama models are listed and your selection is saved to
`~/.config/cagentic/config.json`.

Type `/` in the REPL to see slash-command completions (`/notes`, `/remind`, `/mcp`, etc.).
Type `@` anywhere in a prompt to complete files from the active workspace.
Use `Esc+Enter` for a newline and Enter to send.

## iPhone and iPad app (shelved)

The native SwiftUI client has been taken off `main` while the desktop experience comes
first. It is intact in git history: `git checkout 2378967 -- iOS` brings it back.

## How it remembers you

When you tell Cagentic something it should keep, it saves a markdown note to `~/.config/cagentic/notes/<name>.md`. The notes are plain files — you can open them in any editor or sync them with iCloud / Drive / git.

A few special names get auto-loaded into the system prompt:

- `profile`, `about-me`, or `me` — gets pulled into context automatically so the assistant knows who it's talking to without you re-introducing yourself.

Example:

```
› I'm vegetarian and allergic to peanuts. Save that to my profile.
  → Saved note  profile  ✓ wrote profile (52 chars)

› /new
› what's a good lunch recipe?
  (Cagentic already knows you're vegetarian with a peanut allergy)
```

Persistent reminders work the same way but live in `~/.config/cagentic/reminders.json`:

```
› remind me to renew my passport in 2 weeks
  → Added reminder  renew my passport @ in 2 weeks
    ✓ added: [ ] r1a2b3c4d  renew my passport  (in 14d)
```

When you launch Cagentic, overdue reminders are surfaced in the greeting so they don't get lost.

## Configuring MCP servers

[Model Context Protocol](https://modelcontextprotocol.io/) servers let Cagentic talk to outside services. Add them under `mcp.servers` in `~/.config/cagentic/config.json`:

```json
{
  "mcp": {
    "servers": {
      "notion": {
        "command": ["npx", "-y", "@notionhq/notion-mcp-server"],
        "env": {"NOTION_TOKEN": "secret_xxxxxxxxxxxx"},
        "enabled": true
      },
      "gdrive": {
        "command": ["npx", "-y", "@modelcontextprotocol/server-gdrive"],
        "env": {},
        "enabled": true
      },
      "slack": {
        "command": ["npx", "-y", "@modelcontextprotocol/server-slack"],
        "env": {
          "SLACK_BOT_TOKEN": "xoxb-...",
          "SLACK_TEAM_ID": "T..."
        },
        "enabled": true
      }
    }
  }
}
```

Then in the REPL:

```
› /mcp                          # list configured servers
› /mcp notion                   # list the tools notion exposes
› summarize the last 5 docs I touched in google drive
  → Listed MCP tools  gdrive
  → Called a connected service  gdrive/search …
```

Cagentic launches each server as a subprocess on first use and keeps a long-lived JSON-RPC connection going. Tokens in `env` are redacted when `/config` prints them.

## Slash commands

### Personal
| | |
|---|---|
| `/notes` | list saved notes |
| `/note <name>` | show one note |
| `/remind` | list active reminders |
| `/remind add <text>` | add one (use `text @ in 2h` for time) |
| `/remind done <id>` | mark done |
| `/remind delete <id>` | delete |
| `/remind all` | include completed reminders |
| `/remind clear` | mark every active reminder done |
| `/name <your name>` | tell the assistant what to call you |

### MCP, browser & web
| | |
|---|---|
| `/mcp` | list configured MCP servers |
| `/mcp <server>` | list tools on that server |
| `/browser` | Chrome extension status + setup steps |
| `/gateway` | start the web UI (`/gateway off` to stop) |

### Conversation
| | |
|---|---|
| `/new [title]` | start fresh |
| `/resume [id]` | list / resume saved sessions |
| `/sessions` | list saved sessions |
| `/search <text>` | search titles and message content |
| `/context` | show context token usage |
| `/compact` | summarize older turns, keep the recent ones |
| `/save [title]` | force-save |
| `/rename <title>` | rename the current conversation |
| `/delete <id>` | delete a saved conversation |
| `/clear` | wipe history (keeps the saved session) |
| `/retry` | re-run your last message |
| `/quit` | leave |

### Files
| | |
|---|---|
| `/cd [path]` | show or change the working dir |
| `/diff [N]` | show file edits this session |
| `/undo` | revert the most recent edit |

### Tools & permissions
| | |
|---|---|
| `/tools` | list every tool the model can call |
| `/groups [enable\|disable <name>]` | manage which tool groups are sent (default: files, web, mcp, shell, tasks, interaction, planning, system, coding, workspace, git, subagent, widgets; opt-in: life, browser, notes, reminders, teams, github) |
| `/plan on\|off` | read-only mode |
| `/effort low\|medium\|high` | how hard the model works per turn |
| `/todo [add <text>\|done <n>\|clear]` | manage the per-session todo list |
| `/yolo [on\|off]` | toggle auto-approve for tool calls |

### System
| | |
|---|---|
| `/diag` | model / workspace / tools / MCP / data status |
| `/model [name]`, `/models` | switch / list models |
| `/host [url]` | switch Ollama host |
| `/config`, `/set <key> <value>` | view / edit saved config |
| `/login github` | save a GitHub PAT using a hidden prompt |
| `/login openai` | save an OpenAI API key using a hidden prompt |
| `/login anthropic` | save an Anthropic API key using a hidden prompt |
| `/logout <service>` | remove a saved key |
| `/whoami` | show authenticated GitHub user |
| `/stream on\|off` | toggle token streaming |
| `/help` | show this list in the REPL |

## `@path` mentions

Reference files directly in your prompt — Cagentic inlines them before sending so the model doesn't have to read them first:

```
help me plan a trip — see @~/trip-ideas.md
fix the typo in @~/Documents/letter.txt:42
compare @"release notes.md":10-30 with @src/changelog.md
```

Type `@` to open workspace-aware file completion; it follows `/cd` changes and
quotes paths containing spaces automatically. Supports `@path`, `@path:N`,
`@path:N-M`, and quoted paths. Works for PDFs and Word docs too —
`@~/Documents/contract.pdf` inlines the extracted text. Cagentic prints an
attachment count before the model starts so the context is never ambiguous.

## Reading PDFs & Word documents

`read_file` (and `@path` mentions) transparently extract text from:

- **`.docx`** — Word documents. Handled with the Python standard library, no extra dependency.
- **`.pdf`** — needs the `pypdf` package, which is installed automatically with Cagentic. Scanned/image-only PDFs have no text layer and would need OCR, which Cagentic doesn't do.

Just point Cagentic at the file — *"summarize ~/Downloads/lease.pdf"* or *"what's the total on @invoice.pdf"*. The old binary `.doc` format isn't supported; re-save it as `.docx`.

## Controlling your browser

Cagentic ships with a companion Chrome extension (in the `extension/` folder). Once it's loaded, the assistant can see and act in your real browser — read the page you're on, open tabs, follow links, fill in forms.

**How it works:** Cagentic runs a tiny HTTP server bound to `127.0.0.1`. The extension long-polls it for commands, runs them with Chrome's own APIs, and posts results back. Nothing is exposed beyond localhost, and every action that changes anything (open/navigate/click/fill/eval/close) asks for your approval first — only reads (`browser_read`, `browser_tabs`) go through unprompted.

**Install the extension** (one time):

1. Open `chrome://extensions`
2. Turn on **Developer mode** (top-right)
3. Click **Load unpacked** and select the `extension/` folder in this repo
4. That's it — the extension connects automatically whenever Cagentic is running

Run `/browser` in the REPL any time to check the connection or get the exact folder path. Then just ask: *"what's on this page?"*, *"open my email"*, *"click the login button"*, *"fill the search box with "weekend trips" and submit"*.

Browser tools include `browser_status`, `browser_tabs`, `browser_read`, `browser_open`, `browser_navigate`, `browser_click`, `browser_fill`, `browser_screenshot`, `browser_links`, `browser_download`, `browser_eval`, and `browser_close`. The bridge port is configurable (`browser.port` in config, default `8765`); set the matching port in the extension's popup if you change it.

## The web UI — `/gateway`

`/gateway` starts a local web app — the full Cagentic assistant in a browser tab instead of the terminal. Everything works: tools, notes, reminders, MCP, browser control. It streams responses token-by-token, and when a tool needs approval an **Approve / Always / Deny** prompt appears right in the page.

```
› /gateway
  · gateway is live — open http://localhost:8700 in your browser.
› /gateway off       # stop it
```

It runs its own conversation (separate from the terminal session) but shares your notes, reminders, and connected services. The port is `gateway.port` in config (default `8700`). Like everything else, it's bound to localhost only.

Type `/help` in the web composer for its focused command list. Chat saving is automatic, and the message **resend**, **edit**, and **delete** controls replace redundant web-only `/save` and `/undo` commands; `/retry` regenerates the latest reply.

If the configured port is already occupied, Cagentic automatically tries the next 20 ports and prints the URL it selected. Set `gateway.auto_port` to `false` if you prefer startup to fail instead.

### Automation

Every flag below works with `-p/--prompt` for one-shot use, so Cagentic can be
driven from a script or CI where there's nobody to answer an approval prompt.

```bash
cagentic -p "summarise the diff" --format stream-json
```

- `-c` / `--continue` resumes the most recent conversation; `--resume <id>`
  picks a specific one (ids come from `cagentic --sessions`).
- `--permission-mode ask|accept-edits|plan|yolo` sets approvals without a human.
- `--allowed-tools` / `--disallowed-tools` take comma-separated rules in the
  same syntax as `/rules`, e.g. `--allowed-tools 'run_bash(git status*),read_file'`.
  Deny always wins.
- `--append-system-prompt TEXT` adds instructions for this run only.
- `--format stream-json` emits one JSON object per event, newline-delimited, as
  the turn happens. **stdout carries only events** — start-up warnings and
  anything else human-facing go to stderr, so you can pipe it straight into
  `jq` without filtering.

### Working in a project

Drop a `.cagentic/` directory in a repo and check it in:

```
.cagentic/
    settings.json         permission rules the whole team shares
    settings.local.json   your own overrides (gitignore this)
    commands/*.md         custom slash commands
    skills/*.md           project skills, which beat your global ones
```

A command file becomes a slash command named after the file, with `$ARGUMENTS`
substituted (and appended if the template doesn't mention it). It shows up in
`/help` under "this project". Built-in commands always win, so a repo can't
redefine `/quit`.

`/init` writes an `AGENTS.md` describing the project — it's read back into
every future session.

### Undoing work

`/undo` reverts the last file edit. `/rewind` lists this session's turns with
their edit counts, and `/rewind <n>` undoes turn n **and everything after it** —
files *and* conversation, so the model's history matches what's on disk again.
It refuses if you've edited a file yourself since Cagentic wrote it.

### Running it as a background service

```bash
cagentic --install-service     # launchd (macOS) or a systemd user unit (Linux)
cagentic --uninstall-service
```

The service runs `cagentic --serve` at every login and restarts if it crashes.

**It also updates itself.** A daemon lives for weeks, so without this it would
keep serving whatever source it imported at boot — you'd edit a file and the
background gateway would silently stay on yesterday's code. It watches the
installed package directory (Python plus the web UI's assets) and re-executes
itself once the tree settles.

It deliberately will *not* restart:

- while a reply is in flight — your conversation isn't dropped mid-answer;
- until edits stop landing, so a `git pull` or a save-all doesn't restart into
  a half-written tree;
- into code that doesn't compile — a syntax error would otherwise become a
  crash loop, since the supervisor keeps restarting a process that dies on
  import. It logs the error and keeps serving the last good code.

Set `gateway.auto_reload` to `false` to turn it off. Restart activity is logged
to `~/.config/cagentic/logs/cagentic.log`. This applies only to the standalone
`--serve` daemon; `/gateway` from the REPL shares that process and is never
re-executed out from under your session.

### Running it in Docker

The same daemon, with the boundary drawn by a container instead of a login
session — for a home server, a machine you'd rather not put a Python toolchain
on, or anywhere you want the assistant's shell access bounded by something
stronger than a user account.

```bash
docker compose up -d          # builds the image, starts the gateway
open http://localhost:8700
```

```bash
CAGENTIC_MODEL=openai:gpt-4o docker compose up -d
```

A fresh config volume has no model saved and `--serve` won't start without one,
so the model is named in `docker-compose.yml` (`CAGENTIC_MODEL` overrides it).
Ollama is expected on the **host**, not in the container: `OLLAMA_HOST` defaults
to `http://host.docker.internal:11434`, and the compose file maps that name on
Linux too.

Two volumes matter. `cagentic-config` is `~/.config/cagentic` — config, API
keys, sessions, notes, tasks, `state.sqlite3`. Drop it and you rotate the
gateway token, which unpairs every phone. `cagentic-workspace` is what the
agent can read and edit; point it at a real project when you want one:

```yaml
volumes:
  - ./my-project:/workspace
```

The port is published to `127.0.0.1` only. Inside the container the gateway
binds `0.0.0.0` — it has to, to be reachable through a published port — via
`CAGENTIC_GATEWAY_BIND` (or `gateway.bind`) rather than `gateway.lan`, because
`lan` *also* relaxes the anti-DNS-rebinding `Host` check and a container has no
reason to give that up. Every `/api/*` request still needs the secret token. To
reach it from other machines, publish `8700:8700` **and** pin `gateway.token`
in the config volume, which is what actually gates the API.

One thing is weaker inside the container: `run_bash` sandboxing. `sandbox-exec`
is macOS-only and `bwrap` needs user namespaces most runtimes withhold, so
bubblewrap is deliberately not installed — a present-but-broken sandbox would
fail every approved command for a reason you can't see. `/doctor` reports the
backend as `none`, honestly, and the container is the boundary instead.

Auto-reload has nothing to watch here (the package is installed into the image,
not mounted), so rebuild and `docker compose up -d --build` to update.

The gateway is a chat surface, not a dashboard — there are no separate
workspace pages to keep in sync. Ask for your inbox, calendar, deadlines,
goals, or routines in the conversation and the assistant reads and writes the
same local data through the `inbox_*`, `calendar_event_*`, `goal_*`,
`routine_*`, and `personal_briefing` tools. Configured MCP servers remain the
bridge to services such as Notion, Drive, and Slack.

When an answer is easier to read as a picture, the assistant calls
`show_widget` and the result opens in a responsive workspace beside the chat —
bar, line and pie charts, tables, stat blocks, progress bars, metrics, and alerts.

Calendars can synchronize directly:

- **iCalendar feeds** (`https://…/*.ics` or `webcal://…`) import events from Google Calendar, Outlook, Apple Calendar, and other products that expose a subscription URL.
- **CalDAV** connects to standards-compatible providers for import-only, publish-only, or two-way event sync.
- **Export .ics** in Planner exports the local Cagentic calendar for transfer or subscription elsewhere.

Calendar connections can refresh automatically in the background. Connector credentials are stored only in the local SQLite database, whose files are restricted to the current OS user, and credential fields are never returned by gateway APIs.

The unified inbox combines manual capture with standards-based IMAP ingestion. Email sync imports unread message headers—sender, subject, date, message ID, and size metadata—without downloading message bodies or attachments. Read, done, archived, priority, and snooze state remain local and survive provider refreshes.

Proactive routines put useful work on a local schedule: daily planning, inbox triage, weekly review, or a custom prompt. A routine runs through the same agent loop as chat, unattended, so it can act as well as summarize — but with a fixed toolset chosen for nobody watching: it reads your local goals, calendar, inbox, reminders, notes and chats, and may only make *additive* local changes (save or append a note, add a reminder, block calendar time, capture an inbox item). No deletes or overwrites, no shell, files, browser, MCP, web, or routine edits, and your yolo and approval settings are not inherited — synced email is other people's text, and a fetch is an exfiltration channel once it is in the context. Every change a routine makes is listed in its notification. To give routines more, list extra tool names under `proactive.routine_tools` in `config.json`; those run without asking. A routine scheduled while you are mid-chat waits for the turn to finish, and if the model is unavailable it falls back to a deterministic local briefing. Results go to the notification center.

The proactive monitor also watches for overdue deadlines, events starting soon, schedule conflicts, and goals at risk. Alerts are durable and deduplicated, and can optionally be delivered as native desktop notifications (macOS, Linux via `notify-send`, and Windows toasts through the built-in Windows PowerShell, shown under its name). Both monitoring and desktop delivery can be disabled in Settings.

The frontend is shipped as package assets rather than embedded in Python. API chat requests may include a saved session `id`; those sessions run through isolated actors with separate engines, message buffers, workspace boundaries, repository defaults, and locks.

## Setup, diagnostics, and saved context

```bash
cagentic setup --interactive                       # guided setup
cagentic doctor                                    # readable health report
cagentic doctor --format json                      # machine-readable report
cagentic completion bash                           # also zsh or fish
cagentic sessions                                  # list conversations
cagentic search "auth bug"                         # search saved context
cagentic context SESSION_ID                        # inspect token usage
cagentic compact SESSION_ID --dry-run              # preview compaction
```

Use `-h`/`--help` for the complete flag reference and `--version` for the
installed version. Commands use `--format json`; top-level compatibility modes
also accept `--json`. Mutating modes offer `--dry-run`. Exit status is `0` for
success, `1` for a runtime failure, and `2` for invalid usage.

The earlier top-level forms such as `cagentic --doctor` and
`cagentic -p "prompt"` remain supported for scripts and muscle memory; the
command forms shown above are the discoverable interface for new usage.

Inside the REPL, `/search`, `/context`, and `/compact` provide the same core workflows. Unknown slash commands suggest the closest known command.

Sessions, projects, tasks, and reminders are indexed transactionally in `~/.config/cagentic/state.sqlite3` using WAL mode. Existing JSON is imported automatically and retained as a non-destructive compatibility backup.

## File locations

```
~/.config/cagentic/
├── config.json          # persistent config (chmod 600)
├── state.sqlite3        # indexed transactional state (WAL mode)
├── history              # REPL input history
├── notes/               # *.md knowledge-base notes
├── reminders.json       # persistent reminders
├── sessions/            # auto-saved conversations
├── projects/            # project folders grouping sessions
├── transcripts/         # append-only JSONL of every turn
├── tasks/               # background-job tracking
├── teams/               # teammate personas and their mailboxes
└── skills/              # *.md skills the model can attach
```

## Look & feel

Cagentic uses a restrained black-and-white terminal system shared with the
web gateway, with a compact startup summary that preserves scrollback. Help,
sessions, diagnostics, tool activity, and Markdown responses reflow for narrow
terminals; `NO_COLOR=1`
produces clean plain text rather than exposing Markdown syntax.

The startup block makes the active model, workspace, tool state, and safety
mode explicit. With `prompt_toolkit` available, the footer keeps that context
live as you use `/cd`, `/model`, `/plan`, or `/yolo`, then progressively
shortens itself in split panes. Permission requests use a dedicated approval
surface with a plain-language action, target workspace, visible deny-by-default
choice, and separately disclosed session-wide options.

| | |
|---|---|
| `›` | your prompt |
| `●` | Cagentic speaking |
| `·` | context or progress |
| `→` | a tool call |
| `✓` / `×` | success or failure |
| `!` | something needs attention |

The default working indicator is a compact braille spinner. Set
`CAGENTIC_SPINNER=ascii` for an ASCII fallback, `CAGENTIC_SPINNER=spark` for
the decorative animation, or `CAGENTIC_SPINNER=off` to disable it. Use
`CAGENTIC_STATUS_BAR=off` to hide the per-turn footer and
`CAGENTIC_CLEAR_SCREEN=1` to clear scrollback at startup. Set
`CAGENTIC_MOTION=reduce` to disable animated cursor painting everywhere; dumb
terminals, redirected output, and CI logs automatically receive stable output
without cursor-control escapes.

## Personality

Cagentic ships with its own character: warm, attentive, unflappable — the friend who keeps your calendar straight and remembers the small things, with a light dry humor and no lecturing. It takes action instead of narrating.

You can amend it for a given workspace by dropping a `CAGENTIC.md` or `AGENTS.md` in any parent directory, or attach a skill from `~/.config/cagentic/skills/`. Tell it your name with `/name` (or `cagentic --name Alex`) and it'll use it naturally.

## Cloud providers (OpenAI & Anthropic)

Cagentic works with Ollama by default, but you can also use cloud models:

```bash
# Save a key at a hidden prompt (never pass the key as an argument)
cagentic --login openai
cagentic --login anthropic

# Switch to a cloud model
cagentic -m openai:gpt-4o
cagentic -m anthropic:claude-sonnet-4-20250514

# Remove a saved key
cagentic --logout openai
```

Keys are stored in `~/.config/cagentic/config.json` (chmod 600). In an active
session, `/login openai`, `/login anthropic`, and `/logout <service>` provide
the same controls. You can also use `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`.

## Support & Licensing

Cagentic is MIT-licensed. You're free to use it, modify it, and redistribute it.

For commercial licensing, priority support, or custom integrations, contact the maintainer.

## Contributing

Contributions are welcome. Please open an issue to discuss what you'd like to change before submitting a pull request.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

MIT — see [LICENSE](LICENSE) for details.
