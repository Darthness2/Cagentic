# Cagentic

Your local personal AI assistant — a terminal companion like Claude or ChatGPT, but powered by [Ollama](https://ollama.com) running on your own machine. Everything stays local.

Cagentic **remembers things about you** across sessions, keeps a persistent reminder list, searches the web, edits files, runs shell commands, and bridges out to external services like Notion, Google Drive, and Slack through MCP (Model Context Protocol) servers. It's the friend who keeps your calendar straight and remembers the small things. Your chats, memories and files stay on your computer; what does go out, and when, is listed under [Privacy](#privacy).

## What it can do

- **Remember things** — `note_write` / `note_get`: ask it to remember your dietary preferences, partner's birthday, or weekly schedule once, and it'll surface them when relevant.
- **Reminders that survive** — `reminder_add "call mom" when="tomorrow"` — persistent, separate from per-session todos.
- **Web search & fetch** — searches with DuckDuckGo and Bing, or with a service you choose (Ollama, Tavily, Brave Search, your own SearXNG), and reads pages as plain text.
- **Deep research** — `/research <question>`, or the button in the message box: reads many pages and writes a report whose numbers lead to its sources.
- **Files & shell** — read/edit/create files, run shell commands (each one asks for approval unless you `/yolo`).
- **Reads PDFs & Office files** — `read_file` extracts the text of PDF, Word, Excel, PowerPoint and LibreOffice files, so you can ask Cagentic to summarize a contract, add up a spreadsheet, or review a résumé without converting anything first.
- **Makes Word, Excel, PowerPoint & PDF files** — ask for a letter, a budget or a slide deck and get the real file, with working formulas in Excel. Nothing to install, and it works with small local models.
- **MCP bridges** — point Cagentic at any MCP server (Notion, Google Drive, Slack,
  your own) and it can call their tools, read their resources and use their prompt
  templates. Two transports: `command` launches a local server over stdio, `url`
  reaches a hosted one over Streamable HTTP (JSON or SSE, session id carried for
  you). The protocol revision is negotiated, falling back for older servers.
- **Controls your browser** — a companion Chrome extension lets Cagentic read pages, open tabs, click links, and fill forms in your actual browser.
- **Desktop app, and the gateway** — the full assistant in its own window, with tool approvals shown right in the conversation. While it runs (window open or in the tray) it is also the gateway that the Chrome extension's side panel connects to.
- **Makes pictures** — ask for one in any chat, or attach one and say what to change. It runs on your own computer, with Z-Image Turbo or FLUX.2 Klein 4B from Models > Pictures (7 to 11 GB, once). Needs Windows, Linux or a Mac with an Apple chip, and is slow without a graphics card.
- **Charts and cards in the answer** — bar, line and pie charts, tables, key numbers, progress bars and the weather are drawn in the reply, where they belong, instead of as an ASCII table.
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
  and anything the handler prints on stdout reaches the model as context. A handler
  runs in the chat's folder; one written for Claude Code works as it is, with its
  `matcher`. A hook that crashes, hangs or is missing fails open — it can never be
  the reason the agent stops working — and the chat says so. `/hooks` shows what's
  configured, and what in it never runs.
- **Project settings** — a repo can check in `.cagentic/settings.json` with its own
  `permissions`, `tool_groups` and `model`; `.cagentic/commands/*.md` become slash
  commands and `.cagentic/skills/*.md` become skills, both shadowing your personal
  copies. Two things a *committed* file may never do, because it arrives with a
  `git clone`: grant a permission (an allow rule skips the approval prompt
  entirely) or declare an MCP server (which is a command Cagentic spawns). Both are
  honoured only from the gitignored `settings.local.json`. Denies work from either.
- **Multi-provider** — use Ollama locally, or connect OpenAI and Anthropic for cloud models when you need more power.
- **Only on this computer** — the app answers this computer alone. Pairing a phone over Wi-Fi is paused until those connections are encrypted; it comes back with the phone app.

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
  - `llama3.2` — ~2 GB. Fine for chat, shaky with tools.

  A model without native tool calling, Gemma 3 for one, is shown how to write its
  calls down and can use tools as well, less reliably.

```bash
ollama pull qwen3-coder:30b
```

Cagentic ships a 32k context window (`ollama.num_ctx`; change it and every other
model setting in the app under Settings > Tuning). It needs it: the tool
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

Cagentic runs as a desktop app as well as in the terminal. The desktop app is
also **the gateway**: while it is running, window open or in the tray, it serves
the Chrome extension's side panel, a browser tab at `http://localhost:8700`, and
(with LAN mode on) paired phones. There is no separate gateway to start.

- **Windows, no Python needed:** download `Cagentic-Setup-<version>.exe` from
  the [releases](https://github.com/Darthness2/Cagentic/releases) (or the
  `cagentic-windows` artifact of the latest *Desktop* workflow run) and run it.
  It installs for your user only, so it never asks for an administrator. The
  installer isn't signed with a certificate Windows knows yet, so Windows may
  say that it protected your PC: click **More info**, then **Run anyway**.
  In-app updates don't ask that.
- **Mac, no Python needed:** download `Cagentic-<version>-mac-apple-silicon.dmg`
  (M1 or later) or `…-mac-intel.dmg` from the releases, open it and drag
  Cagentic to Applications. The app isn't signed by Apple yet, so the first
  time you open it macOS says it can't check it for malware. Click **Done**,
  open **System Settings → Privacy & Security**, scroll down to the line about
  Cagentic and click **Open Anyway**, then confirm. That's needed once, not at
  every update. To use `cagentic` in a terminal, pick **Install terminal
  command** from the menu-bar icon.
- **From source, any platform:** `python run.py --desktop`, or
  `pip install "cagentic[desktop]"` and then `cagentic-desktop`.

On first launch it finds Ollama for you: it starts Ollama if it is installed but
not running, and links to the download if it isn't. The app also opens without
Ollama and without a model. Get your first one from the models picked for your
computer, or use your own OpenAI or Anthropic key. Launching it again brings the
open window forward.

Closing the window doesn't quit Cagentic: it keeps running in the system tray,
so routines fire and the Chrome extension stays connected. Open it again from
the tray icon (or by launching it again), and quit it from the tray menu. The
same menu has **Start when I sign in**, which launches Cagentic hidden in the
tray at sign-in; the Windows installer offers it as a checkbox too. On a Mac
the icon is in the menu bar: closing the window also takes Cagentic out of the
Dock until you open it again, **Cmd+Q** quits, and the menu item is called
**Open at Login** (it shows up in System Settings → General → Login Items). On a
Linux desktop without a tray, closing the window quits. If the app won't start,
its log is `~/.config/cagentic/logs/desktop.log`.

The installed app updates itself, on Windows and on a Mac. It checks GitHub for a new release
when it opens and every six hours; when there is one, a card in the window says
**Cagentic 0.2.0 is available** with an **Update and restart** button, which
downloads the installer (on a Mac, the new app), checks it, installs it and
reopens Cagentic. A Mac app can only replace itself from the Applications folder
of an account that can write there; otherwise the card links to the download. **Remind me later** puts it
off for three days; **Settings > About** and the tray menu both have **Check for updates**. The installer isn't
code-signed, so each release is signed with the project's own key instead, and the app runs nothing that
doesn't carry that signature. Releasing is in
[`packaging/release/README.md`](packaging/release/README.md).

To build the Windows app yourself:

```bash
python -m pip install -c packaging/windows/requirements-build.txt -e ".[desktop]" pyinstaller
python packaging/windows/build.py   # dist/Cagentic/, a portable zip, and the installer if Inno Setup is installed
```

And the Mac app, on a Mac:

```bash
python -m pip install -c packaging/windows/requirements-build.txt -e ".[desktop]" pyinstaller
python packaging/macos/build.py     # dist/Cagentic.app, the .dmg, and the zip in-app updates use
```

## Quickstart

```bash
cagentic                                           # interactive REPL
cagentic -p "remind me to call mom tonight"        # one-shot
git diff | cagentic -p "write a commit message"    # one-shot, with what another program says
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

- `profile`, `about-me`, or `me` — goes along with every message, beside what Cagentic remembers by itself, so the assistant knows who it's talking to without you re-introducing yourself. A change to the file counts from the next message on, also in a chat that is open.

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
    ✓ the reminder is set: renew my passport (on Friday 8 January at 17:27)
```

Times are read the way people say them, in English, German and Turkish: "tomorrow at 9", "every weekday at 8:30", "morgen um 9", "yarın 9'da". What isn't clear is asked back, never guessed. Reminders ring while the desktop app is running, also in the tray, and one that was missed comes when the app is back, with the time it was due.

When you launch Cagentic, overdue reminders are surfaced in the greeting so they don't get lost.

## Connecting Notion, GitHub and other services

Open **Settings > Connections** in the app (the sidebar has a button for it), pick a service and sign in on its own page in your browser. Then ask: "what's still open on my Rome page in Notion?" Notion, Linear, Todoist, Vercel, Supabase, Sentry, Canva, Airtable, Jira and Confluence, Miro, Stripe, Cloudflare, Netlify and Hugging Face are there. GitHub takes the account that Git or GitHub's `gh` is signed in with on this computer, or a token you paste.

In a terminal, or in any chat:

```
› /mcp connect notion           # opens your browser to sign in
› /mcp disconnect notion        # forgets the sign-in
› connect my linear             # asking for it works, too
```

Looking something up in such a service runs without asking. Creating, changing and deleting asks each time, with what will be sent. The sign-in is kept on this computer, and on Windows it is encrypted for your account.

### Other MCP servers

Every other [Model Context Protocol](https://modelcontextprotocol.io/) server works as well. Its own page usually shows a block that starts with `"mcpServers"`, for Claude Desktop, Cursor or VS Code. Paste it under **Settings > Connections > Another MCP server**, with your own key in it. The command that many pages show instead, such as `claude mcp add …` or `npx …`, works there too. A hosted server that wants a sign-in gets a button for it.

Or put the block into `~/.config/cagentic/config.json` as it is (on Windows: `%USERPROFILE%\.config\cagentic\config.json`). It counts at once, without a restart:

```json
{
  "mcpServers": {
    "notion": {
      "command": "npx",
      "args": ["-y", "@notionhq/notion-mcp-server"],
      "env": {"NOTION_TOKEN": "..."}
    },
    "hosted": {
      "url": "https://example.com/mcp",
      "headers": {"Authorization": "Bearer ..."}
    }
  }
}
```

Servers can also stand under `mcp.servers`, where older versions had them. `"enabled": false` or `"disabled": true` switches one off, and `${NAME}` takes a value from the environment.

Then ask for something the server can do, or look at it first:

```
› /mcp                          # the servers and how each one is doing
› /mcp notion                   # start notion and list its tools
› summarize the last 5 docs I touched in google drive
```

A server starts when it is first needed. With `npx` or `uvx` in front, the first start downloads it, which can take a few minutes. Every call to a tool of such a server asks first, with what will be sent. Only add servers you trust: each one is a program that runs on your computer, or a service that gets what is sent to it. `/config` and the model see that a server is set up, never its keys.

## Slash commands

### Personal
| | |
|---|---|
| `/memory` | what Cagentic knows about you (`/memory all`: in every folder) |
| `/memory edit <id> <text>` | correct one memory |
| `/memory forget <id>` | remove one |
| `/memory undo` | take back the last thing this chat did to a memory or skill |
| `/memory learn on\|off` | whether it learns from your chats while you are away |
| `/memory clear` | forget everything (asks first) |
| `/notes` | list saved notes |
| `/note <name>` | show one note |
| `/remind` | list active reminders |
| `/remind add <text>` | add one (`text @ in 2h` or `text @ tomorrow 9am` rings then) |
| `/remind done <id>` | mark done |
| `/remind delete <id>` | delete |
| `/remind all` | include completed reminders |
| `/remind clear` | mark every active reminder done |
| `/name <your name>` | tell the assistant what to call you |

### MCP, browser & web
| | |
|---|---|
| `/mcp` | the MCP servers and how each one is doing |
| `/mcp <server>` | start that server and list its tools |
| `/mcp connect <service>` | sign in to Notion, Linear, GitHub and others in your browser |
| `/mcp disconnect <service>` | forget that sign-in |
| `/browser` | Chrome extension status + setup steps |
| `/token` | pair a phone with the desktop app (paused for now, see [below](#the-gateway--the-desktop-app)) |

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
| `/retry` | write the last reply anew; the earlier one is kept, and the app shows both |
| `/background [stop <n>\|all]` | what is still at work in the background, and end it |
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
| `/groups [enable\|disable <name>]` | manage which tool groups are sent (default: files, web, mcp, shell, tasks, interaction, planning, system, coding, workspace, git, subagent, memory, reminders, widgets; opt-in: life, browser, notes, teams, github) |
| `/plan on\|off` | read-only mode |
| `/effort low\|medium\|high` | how hard the model works per turn |
| `/todo [add <text>\|done <n>\|clear]` | the checklist of this chat |
| `/yolo [on\|off]` | act without asking first |

### System
| | |
|---|---|
| `/diag` | model / workspace / tools / MCP / data status |
| `/model [name]`, `/models` | switch / list models |
| `/pull [name]` | download a model, or see which suit this computer |
| `/load [name]`, `/unload [name]` | put a model in memory before the first message / free the memory it takes up |
| `/host [address]` | show or change where Ollama runs |
| `/config`, `/set <key> <value>` | view / edit saved config |
| `/login github` | save a GitHub PAT using a hidden prompt |
| `/login openai` | save an OpenAI API key using a hidden prompt |
| `/login anthropic` | save an Anthropic API key using a hidden prompt |
| `/login tavily`, `/login brave` | save the key of a search service, and search with it |
| `/set search.service ollama` | search with the Ollama account this computer is signed in with |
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
`@path:N-M`, and quoted paths. Works for PDFs and Office files too —
`@~/Documents/contract.pdf` inlines the extracted text. Cagentic prints an
attachment count before the model starts so the context is never ambiguous.

## Reading PDFs & Office files

`read_file` (and `@path` mentions) transparently extract text from:

- **Word, Excel, PowerPoint** (`.docx`, `.xlsx`, `.pptx`) and **LibreOffice** (`.odt`, `.ods`, `.odp`). Handled with the Python standard library, no extra dependency. Spreadsheets keep their columns and dates, slides their order and notes.
- **`.pdf`** — needs the `pypdf` package, which is installed automatically with Cagentic. Scanned/image-only PDFs have no text layer and would need OCR, which Cagentic doesn't do.

Just point Cagentic at the file — *"summarize ~/Downloads/lease.pdf"* or *"what's the total on @invoice.pdf"*. The old binary formats (`.doc`, `.xls`, `.ppt`) aren't supported; re-save them as `.docx`, `.xlsx` or `.pptx`.

## Controlling your browser

Cagentic comes with a companion extension for Chrome (Edge and other browsers built on Chromium take it as well). Once it's added, the assistant can see and act in your real browser, signed in as you are there: read the page you're on, open tabs, follow links, fill in forms.

**Connect Chrome** (one time): switch on **Browser** under Settings > Tools in the app, or run `/browser` in the terminal. Both show these steps with the folder to use, and tell you when it worked:

1. Open `chrome://extensions`
2. Switch on **Developer mode**, and leave it on
3. Press **Load unpacked** and choose the folder that Cagentic shows

The folder is a copy of the extension in Cagentic's settings folder, with its key already in it. It connects by itself whenever Cagentic is running, and is updated along with Cagentic. In the terminal, `/groups enable browser` gives the model the browser tools, which are off at first.

Then just ask: *"what's on this page?"*, *"open my email"*, *"click the login button"*, *"fill the search box with "weekend trips" and submit"*. The extension's button in Chrome shows whether it is connected and what it did last, lets you block sites, and opens a **side panel** with your chat beside the page: **Add page** there puts the page, or what you selected on it, into your message.

**How it works:** Cagentic runs a tiny HTTP server bound to `127.0.0.1`. The extension long-polls it for commands, runs them with Chrome's own APIs, and posts results back. Nothing is exposed beyond localhost, and every action that changes anything (open/navigate/click/fill/eval/close) asks for your approval first; only reads (`browser_read`, `browser_tabs`) go through unprompted. The app and any terminals you have open share one browser: it goes to whichever you asked last.

Browser tools include `browser_status`, `browser_tabs`, `browser_read`, `browser_open`, `browser_navigate`, `browser_click`, `browser_fill`, `browser_screenshot`, `browser_links`, `browser_download`, `browser_eval`, and `browser_close`. The bridge's port is `browser.port` in the config (default `8765`). When another program has it, Cagentic takes a free one, and the extension finds it by itself.

## The gateway — the desktop app

The gateway is the desktop app. It starts with the app and keeps running while
the app sits in the tray, so the extension's side panel and paired phones stay
connected with the window closed. Turn on **Start when I sign in** in the tray
menu to have it there from login.

It runs its own conversation (separate from the terminal session) but shares
your notes, reminders, and connected services. The port is `gateway.port` in
config (default `8700`), loopback only, plus the Tailscale address if you turn that on. If that port is
busy it tries the next 20, then any free one; set `gateway.auto_port` to `false`
to fail instead.

Type `/help` in its message box for its short list of commands. Chats are saved by
themselves. **Edit and resend** under a message and **Regenerate** (or `/retry`) under a
reply keep what was there before: two arrows lead back to it.

**On your phone**: install [Tailscale](https://tailscale.com) on the computer and on the phone,
signed in to the same account, then turn on **Settings > Devices > Open Cagentic on your phone**.
Open the address it shows, such as `http://100.110.10.26:8700`, in the phone's browser and enter the
code from **Show pairing code**. That is needed once; after it the phone stays signed in until you
remove it in the same place. Tailscale encrypts the connection, and Cagentic listens on the
Tailscale address only, never on your Wi-Fi or the internet. A paired phone can do nearly all
that the app can, commands included, so pair only your own. The computer has to be awake. If
Windows asks whether Cagentic may use the network, allow it. With this on for several of your computers,
the sidebar on the phone switches between them; each is paired once.

**Pairing over Wi-Fi** is paused: those connections aren't encrypted, so anyone
on the same network could read the key.
Whoever sets `gateway.lan` to `true` in `config.json` anyway gets it as it was: `/token`
shows a six-digit code that works once, for two minutes.

### Automation

Every flag below works with `-p/--prompt` for one-shot use, so Cagentic can be
driven from a script or CI where there's nobody to answer an approval prompt.

```bash
git diff | cagentic -p "summarise the diff" --format stream-json
```

Text that is piped in goes along with the question. A pipe that stays empty is waited
for only 3 seconds in a script, and as long as it takes when you sit at the terminal.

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

A command file becomes a slash command named after the file, in the app and in the
terminal: `Release notes.md` is `/release-notes`. What you type after the name takes the
place of `$ARGUMENTS`, or goes at the end if the file doesn't mention it. `/` lists the
folder's commands with Cagentic's own, and so does `/help`. Built-in commands always win,
so a repo can't redefine `/quit`.

`/init` writes an `AGENTS.md` describing the project, and every chat in the folder
gets it. So does a `CAGENTIC.md`, and a `CLAUDE.md` where there is neither, in the
folder itself or in one above it up to your home. An edit counts from your next
message on. `/context`, `/diag` and the context ring in the app name the files that
apply, and how much of a long one the model has room for.

### Undoing work

`/undo` reverts the last file edit. `/rewind` lists this session's turns with
their edit counts, and `/rewind <n>` undoes turn n **and everything after it** —
files *and* conversation, so the model's history matches what's on disk again.
It refuses if you've edited a file yourself since Cagentic wrote it.

In the app, open the step that changed a file and click **Undo** above the change.
The newest change of a file goes first, a file you have edited since is left as it
is, and the model is told. Undo is there until you quit Cagentic.

### Personal OS in chat

The gateway is a chat surface, not a dashboard — there are no separate
workspace pages to keep in sync. Ask for your inbox, calendar, deadlines,
goals, or routines in the conversation and the assistant reads and writes the
same local data through the `inbox_*`, `calendar_event_*`, `goal_*`,
`routine_*`, and `personal_briefing` tools. Services you connect
(Settings > Connections) bring tools of their own.

When an answer is easier to read as a picture, the assistant calls
`show_widget` and the card stands in the answer, where it was asked for: bar, line
and pie charts, tables, key numbers, progress bars, the weather and more.

Your own calendars and mailboxes are connected in **Settings > Tools**, under "Calendar and goals": **Add a calendar** and **Add a mailbox** say what each provider wants, read once to see whether it works, and show afterwards when each was read last. A password or a private address typed there doesn't end up in a chat.

Calendars can synchronize directly:

- **iCalendar feeds** (`https://…/*.ics` or `webcal://…`) import events from Google Calendar, Outlook, Apple Calendar, and other products that expose a subscription URL.
- **CalDAV** connects to standards-compatible providers for import-only, publish-only, or two-way event sync.

Calendar connections can refresh automatically in the background. Connector credentials are stored only in the local SQLite database, whose files are restricted to the current OS user, and credential fields are never returned by gateway APIs.

The unified inbox combines manual capture with standards-based IMAP ingestion. Email sync imports unread message headers—sender, subject, date, message ID, and size metadata—without downloading message bodies or attachments. Read, done, archived, priority, and snooze state remain local and survive provider refreshes.

Routines do something by themselves at set times. Ask for one in a chat: "every weekday at 8, plan my day", "every Monday at 9, give me the news about space". The result comes as a notification and is kept in a chat of the routine's own, so you can answer it. Making them is part of "Calendar and goals" in **Settings > Tools**, which is off until you turn it on. **Settings > Notifications** lists them, with when each runs next, how the last run went, and buttons to run it now, stop it, switch it off or delete it.

- A routine runs unattended, so it has a fixed set of tools: it reads your goals, calendar, inbox, reminders, notes and chats, and may only *add* (save or append a note, add a reminder, block calendar time, capture an inbox item). No deletes or overwrites, no shell, files, browser, MCP or routine edits, and your yolo and approval settings are not inherited. What it changed is listed in the result. To give routines more, list extra tool names under `proactive.routine_tools` in `config.json`; those run without asking.
- One that needs the internet gets web search and web pages *instead of* all that. It is shown nothing of yours, because a page it reads could tell it to send that somewhere. Creating one always asks you first.
- On a local model it waits until nothing was said for three minutes, and a message you send while it runs goes first. If it can't run (Ollama isn't up yet), it is tried again for twenty minutes, and then you are told why. One that was missed because Cagentic was closed runs once when it is back, as long as that is nearer than its next time.

Cagentic also tells you about reminders when they are due, events 15 minutes before they start, events that overlap, and goals in the last week before their date. Each comes once: as a notification of your system (on Linux via `notify-send`; on Windows a click on it opens Cagentic), and at the bell in the window, which is there as long as something waits. In the desktop app you also hear it when a reply stands still until you allow or answer something and you are in another window. Both the watching and the system notifications can be switched off in **Settings > Notifications**.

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
├── images/              # the models that make pictures, and their program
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

You can amend it for a given workspace by dropping a `CAGENTIC.md` or `AGENTS.md` in it or in a folder above it, or attach a skill from `~/.config/cagentic/skills/`. Tell it your name with `/name` (or `cagentic --name Alex`) and it'll use it naturally.

## Cloud providers (OpenAI & Anthropic)

Cagentic works with Ollama by default, but you can also use cloud models:

```bash
# Save a key at a hidden prompt (never pass the key as an argument)
cagentic --login openai
cagentic --login anthropic

# Switch to a cloud model
cagentic -m openai:gpt-6.2-sol
cagentic -m anthropic:claude-sonnet-5-6

# Remove a saved key
cagentic --logout openai
```

Keys are stored in `~/.config/cagentic/config.json` (chmod 600). In an active
session, `/login openai`, `/login anthropic`, and `/logout <service>` provide
the same controls. You can also use `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`.

## Privacy

Cagentic has no account, no server of its own and no telemetry. Everything it
keeps — chats, memories, skills, notes, goals, calendar, inbox, tasks and
settings — is in `~/.config/cagentic/` on your computer, with a rolling copy of
the last 7 days in `backups/`. On Windows, API keys and connector passwords are
sealed to your Windows account (DPAPI); on macOS and Linux they are in files
only your user can read.

Something leaves your computer only in these cases:

| When | What is sent | To |
|---|---|---|
| You pick an OpenAI or Anthropic model (or another OpenAI-compatible address) | The conversation, including files and pages the assistant read for it | That provider |
| The assistant searches the web, or does deep research | The search words | DuckDuckGo (Bing as a fallback), or the search service you chose |
| The assistant opens a page, or you load an image in a reply | An ordinary request for that address | That site |
| You browse or download models, or download voice chat | Your search words; the download itself | Hugging Face, Ollama; PyPI for voice chat; GitHub for the program that makes pictures |
| You dictate a message without having downloaded voice chat, or pick a voice marked as online | What you say; the text it reads out | The speech service of your browser or system |
| The desktop app checks for updates (on start and every 6 hours) | A request for the release list, no identifiers | GitHub |
| You connect a calendar, email account, GitHub or an MCP server | What that connection needs | The service you connected |

With a local Ollama model and none of the above, nothing leaves the machine.

**Your data, your call.** Settings → Data → *Export everything* saves all of it
as one JSON file (passwords and keys left out). *Erase all data* removes it from
this computer and keeps only your settings. Uninstalling on Windows asks whether
to delete the data folder too.

## Support & Licensing

Cagentic is MIT-licensed. You're free to use it, modify it, and redistribute it.

For commercial licensing, priority support, or custom integrations, contact the maintainer.

## Contributing

Contributions are welcome. Please open an issue to discuss what you'd like to change before submitting a pull request. [HANDOFF.md](HANDOFF.md) says where the project stands and how to start; coding agents begin there too.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

MIT — see [LICENSE](LICENSE) for details.
