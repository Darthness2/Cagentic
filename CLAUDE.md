# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

**New here? Read [HANDOFF.md](HANDOFF.md) first**: where the project stands, what is decided, what is
open. It is updated with every release, in the same pull request as the version.

## What this is

Cagentic is a local-first personal assistant: a terminal REPL and a desktop app,
where the desktop app is also the gateway (for a Chrome extension and, over
Tailscale, paired phones; a native iOS client is shelved off `main`), all driving
one tool-calling loop against Ollama, OpenAI, or Anthropic. It has since absorbed a full coding agent
(Collama) and a "personal OS" layer — goals, calendar, deadlines, inbox,
routines.

Runtime dependencies are deliberately four (`click`, `requests`, `prompt_toolkit`,
`pypdf`) — no LLM SDKs, no web framework. The provider clients, the JSON-RPC MCP
client, the HTTP gateway, the mDNS responder and the browser bridge are all
hand-rolled on the stdlib. `tiktoken` is an optional extra (`.[performance]`)
that only sharpens token counting.

**Adding a runtime dependency is a design decision, not a convenience** — the
four-package list is the reason so much here is hand-rolled. Don't reach for one
without saying why the stdlib won't do.

## Repository layout

```
cagentic/            the Python package — everything below is under here
  services/          compact.py (context management), transcript.py
  gateway_assets/    the web UI: index.html, app.css, app.js (package-data)
extension/           unpacked Chrome extension talking to browser.py
design-system/       brand + gateway design tokens
site/                cagentic.vercel.app: static page that finds a local gateway (/api/presence)
tests/               pytest suite, ~55 files
run.py               source-tree launcher: bootstraps .venv, then the REPL (--desktop: the app)
```

## Commands

```bash
python run.py                 # run from source — bootstraps .venv, pip install -e ., starts the REPL
python run.py --install       # force reinstall deps into .venv
python run.py -p "hello"      # extra args forward to the CLI
python run.py --desktop       # the desktop app, which is also the gateway on :8700
```

`run.py` re-execs itself inside `.venv` if it isn't already there, so never
`pip install` by hand to test a change — just run it.

The installed entry point (`pip install -e .`) is `cagentic` → `cagentic.cli:main`:

```bash
cagentic -m qwen2.5:7b -C ~/work --yolo
cagentic -p "hello" --json         # noninteractive one-shot
cagentic --doctor --json           # scriptable install/connectivity diagnostics
cagentic --setup                   # explicit interactive first-run wizard
cagentic --sessions                # list sessions without starting a provider
cagentic --search TEXT             # search saved conversations
cagentic --context ID              # inspect one session's context usage
cagentic --compact ID --dry-run    # preview compacting one saved session
```

Pytest is the full-suite runner; it collects both `unittest.TestCase` tests and
plain pytest regressions:

```bash
.venv/bin/pytest -q
```

```bash
.venv/bin/pytest tests/test_bugfixes.py -q
```

```bash
.venv/bin/pytest tests/test_bugfixes.py::TestReadFileRangeCache::test_second_range_is_served -q
```

Lint and types are configured but their tools are dev extras — install them
before relying on them:

```bash
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/ruff format --check cagentic tests
.venv/bin/ruff check cagentic tests
.venv/bin/mypy cagentic
```

Ruff is line-length 100 with `E,F,W,I` and a deliberate ignore baseline
(`E402,E501,E701,E702,E741`) for the older large modules. Mypy checks
the full `cagentic` package. **Run `ruff check` before pushing** — `F821`
(undefined name) is *not* ignored, and a merge that drops a definition while
keeping its call sites is exactly the failure this repo has hit before.

## Architecture

### One loop, four front ends

`engine.py` → `QueryEngine.submit_message()` is *the* agent loop and it is
UI-free: it yields `Message(kind, data, task_id)` events (`delta`, `thinking`,
`plan`, `tool_call`, `tool_result`, `tool_denied`, `compact`, `done`, …). Every
front end is a renderer of that stream:

- `agent.py` — `Agent` wraps `QueryEngine` and renders events to the terminal
  (`render_event`); the REPL in `cli.py` calls `Agent.turn()`.
- `gateway.py` — the gateway, which runs **only inside the desktop app** (window
  or tray); there is no standalone mode (`--serve`, the login service,
  `daemon.py` and the container were removed in Dec 2026), and the terminal
  never hosts one: its `/token` asks the running app over
  `open_pairing_on_running_gateway`. It owns a **second** `QueryEngine` over the
  *same* `AppState`, and
  maps the same events to SSE. Its UI is no longer embedded strings: it lives in
  `cagentic/gateway_assets/` (`index.html`, `app.css`, `app.js`, shipped via
  `[tool.setuptools.package-data]`) and is read through `_asset_text()`.
- `desktop.py` — the desktop app: the gateway's UI in a native pywebview window
  (the optional `desktop` extra). It runs `_run_runtime` in `desktop` mode on a
  worker thread and is handed the gateway through `RuntimeOptions.on_gateway` /
  `stop_event`; `desktop` mode is refused without that host. Its start screen is
  `desktop_assets/splash.html` (starting, no Ollama, error, and nothing else): the app always
  opens, also without a model, an Ollama, a key or a readable `config.json`, and a first model is
  found on the page like any other. The Windows build is `packaging/windows/`, the
  Mac build `packaging/macos/` (an ad-hoc-signed `Cagentic.app` with
  `cagentic-cli` beside it in `Contents/MacOS`, in a `.dmg`; same `entry.py`).
  `desktop_background.py` keeps it resident: closing hides to a pystray tray
  icon, and start-at-sign-in (Run key / LaunchAgent / XDG autostart) launches
  `--background`. On macOS the icon is in the menu bar and must share pywebview's
  Cocoa loop (pystray `run_detached`; never `icon.stop()` there, it stops that
  loop). Everything else Mac-only — Cmd+Q vs the close button, Dock reopen, the
  Dock icon while hidden, the `/usr/local/bin/cagentic` link, the window without a bar of its own (its
  three buttons sit in the page's top row: `install_title_bar`, `mac_bar.js`, `.mac-bar` in `app.css`,
  and `tests/test_mac_real_window.py` tries it on a real Mac in the Desktop workflow) — is in
  `desktop_macos.py`, the only module allowed to import PyObjC. Its Windows counterpart is
  `desktop_windows.py` (where the window opens, the page's right click and zoom, the tray icon after
  sign-in, no sleep in the middle of work).
  `updater.py` is the auto-update (signed `latest.json` on each release, verified
  with the pure-Python `ed25519.py` against `update_key.pub`); its card is
  `desktop_assets/update.js`, injected by the shell so it doesn't touch the
  gateway UI. `signed_message()` is a contract with every installed copy: never
  change it, and never commit the private key. Mac entries (`macos-apple-silicon`,
  `macos-intel`) each carry their own signature beside the untouched Windows block;
  a Mac update is a zip of the new `Cagentic.app`, swapped in by a shell helper
  after the app quits. The Windows build also ships the
  terminal CLI as `cagentic.com` beside `Cagentic.exe` (same script, same
  `_internal`, `{app}` on the user's PATH), so one update moves both; an open CLI
  session holds the `CagenticCliRunning` mutex and the updater waits for it.
- `extension/` talks to `browser.py`, and its side panel shows the gateway's page. It is covered by
  `tests/e2e/test_extension.py`, which loads it into a real Chromium. (The iOS app is shelved off
  `main` at the commit after 2378967; restore it with `git checkout 2378967 -- iOS`.)

Adding an event kind means touching `EventKind`, `agent.render_event`, and the
gateway's SSE mapping together.

A reply belongs to the gateway, not to the page that asked for it. The turn runs on a thread of its
own and writes to a `replies.Reply`; pages read that from any event on (`/api/chat/events`), so a
reload, a second window or another chat never ends it. Every chat in memory is a `gateway._Chat`
(session, engine, model, lock, reply), and `Gateway.session` and `Gateway.engine` are only the shown
one: code that is about one chat takes its entry. A page can come in late and then reads everything
from the start, so an event has to be right when it is read twice, and what a page draws at the end
of a turn must be in an event or in the saved chat (`versions` for the arrows, for example).

Thinking and answer are two channels from the client to the screen (`thinking` and `delta`, saved
as `thinking` beside `content`). `reasoning.py` is the only place that reads `<think>` tags, for
models that write them into their answer and for old chats; nothing else may cut them out again.
A chat's name is asked for before its first reply, for at most `TITLE_PATIENCE`; a model that needs longer
names it after the reply (`Gateway._name_later`), and the page hears of it from `/api/background`.
Thoughts that go round (`reasoning.in_circles`: one passage, letter by letter, again and again) end
the request, and the rest of that turn goes without. An answer is never judged that way.
A tool call on its way is a third channel: clients hand on its pieces (`("call", (number, name,
text))`) and the engine says `writing` (which tool, what about, how many lines). Ollama hands on
nothing before a call is complete (`OllamaClient.silent_calls`), for a whole file that is a minute,
so with its models the page goes by the silence (`quietSoon` in `app.js`).
A reply that was stopped, failed or cut off keeps what was written and says so in `ending`
(`{how, text, code?}`, the codes are `ollama_client.ERROR_CODES`) on its last message, so it looks
the same live and when the chat is opened again (`QueryEngine.settle`). A stored chat holds which
program is writing in it (`answering`, `sessions.py`); one whose writer is gone was cut off by a crash
and gets its ending when it is opened (`settle_cut_off`). Every user message has an `_id`: edits,
regenerations and a queue name the message by it, never by a position. What an edit or a regenerate
takes out of the chat stays with the message that took its place (`versions.py`, the "2/3" with two
arrows), so nothing that rewrites a chat may drop `_versions`.

A card (chart, table, list) is a fenced `hud` block in the answer and is drawn where it stands: there
is one way from a reply's text to the page, `replyBlocks` and `fillCards` in `app.js`, live and saved.
The terminal draws the same block with `cards.py`.
What the sidebar says about a chat is `storage.summaries`, kept up by triggers, so no list reads whole
chats. A file change can be undone in the app and in the terminal through `tools.revert_edits`, and a
step names its change by `_edit`.

### State and permissions

`state.py` `AppState` is the single mutable record (workspace, yolo, plan_mode,
permission cache, edit history, live MCP/browser handles, active model spec).
Mutate via `state.update(**changes)`, never by assigning fields — subscribers
(autosave, tool-support detection) fire on update only. The REPL agent and the
gateway share one `AppState`.

Every tool call passes `permissions.can_use_tool()`: deny rules and "never" → plan
mode → what was allowed at a prompt → `READ_ONLY` → configured allow rules → yolo →
a `Resolver` callback. A command rule covers that command only: anything chained,
piped, substituted or redirected onto it asks again, and `asks_every_time()` names
what no "always" may cover (permission files, `.git`, the config folder, a plan).
Resolvers are the UI seam —
`terminal_resolver` prompts on stdin, `Gateway._resolve` blocks on a condition
variable until the browser answers, `auto_deny_resolver` is the headless default
(and what sub-agents get). `READ_ONLY` doubles as `CONCURRENT_SAFE`: the executor
parallelizes only *adjacent* runs of concurrent-safe calls so the model's
intended ordering survives. One exception to "read-only never asks":
`web_fetch` to an address that no user or tool message showed, once anything
has been read, asks (`permissions.fetch_is_novel`), because a composed URL can
carry what the model read out of the machine. Such a call also runs serially.

In the app `yolo` is "Act without asking": `Gateway._act_without_asking` never saves it as on, so it
ends with the process, and the page shows it in the header for as long as it lasts.

Because the terminal resolver identifies "the engine that owns the tty", a tool
that needs stdin (`ask_user_question`) must check for it — the gateway's engine
runs on an HTTP worker thread and would steal or block the REPL's input.

`sandbox.py` is the second line: an approved `run_bash` is confined by the
platform's own sandbox (macOS `sandbox-exec`, Linux `bwrap`) to writes inside
the workspace and no network unless asked. On Windows it is opt-in
(`shell.windows_sandbox=appcontainer`, Settings > Tools): `appcontainer.py`
launches the command in an AppContainer through ctypes, so callers go through
`sandbox.run()` rather than wrapping argv themselves; it is opt-in because tools
installed per-user can't run inside it. Where no backend exists it degrades
to unconfined — and that degradation must stay **visible to the user**, because
a sandbox that silently isn't there is worse than none.

`processes.py` is the one place that starts a command and ends it: empty input,
output kept up to 1 MB, and the whole process tree gone on a time-out, on Stop and
when the app closes. Don't call `subprocess.run(..., timeout=)` on a command the
model wrote; it leaves the children running and loses what was printed.

`hooks.py` adds config-declared command handlers per lifecycle event
(`config.json` → `"hooks"`). Exit code 2 on a gating event (`PreToolUse`,
`UserPromptSubmit`) denies; everything else — including timeouts and crashes —
allows. Hooks must never be able to break the agent loop.

### Tools

`tools.py` plus `coding_tools.py` hold the tool bodies as
`t_<name>(args, ctx) -> str`, with `TOOL_GROUPS` deciding which schemas reach the
model (`teams` and `github` are off by default). Contracts the rest of the
system depends on:

- A tool returns a **string**. Failure is a leading `ERROR:` — the engine keys
  `ok` off that prefix, and `dispatch()` converts exceptions into it.
- `ToolContext` carries `state`, `engine`, `background`, `tasks`, the widget
  callback, and the per-turn `read_cache`. `ctx.confirm()` is a no-op `True`: approval already
  happened in `can_use_tool`, and re-prompting would deadlock the gateway.
- Path arguments go through `_resolve_contained()`; ids that become filenames
  go through a validator (see `tasks._safe_id`).
- Images (`browser_screenshot`) travel via `ctx.pending_images`.
- Which groups are on is `tools.active_groups()`, never `state.tool_groups` read directly (None
  there means the defaults). Their names on the page and in what the model is told are
  `tool_labels.GROUP_LABELS`. `engine.idle_tools()` names the ones with nothing to work on here (Git
  outside a repository, MCP without a server), which the model isn't told of until there is.

The tools stand on leaves that hold what went wrong before: `text_files.py` (a file keeps its
encoding, byte order mark and line ends), `documents.py` (Office and PDF, with `aes.py` for a PDF
that anybody may open and nobody may change), `search.py` (glob and
grep, the same with and without ripgrep), `made_files.py` (Word, Excel, PowerPoint and PDF files out of the Markdown that `write_file` gets
for such a name: `make_docx.py`, `make_xlsx.py` with `formulas.py`, `make_pptx.py`, `make_pdf.py`
with `fonts.py`; it keeps what each was made from, by the file's checksum, so `read_file` and
`edit_file` work on that text, and never writes over a file another program has saved),
`known_folders.py` (where Desktop and Documents really are
when OneDrive has them), `processes.py`, `web.py` and `web_text.py` (a page as the
article a person reads; every hop checked, every wait with an end).

**Every tool call the model emits must get exactly one result.** The assistant
message records all of them, and OpenAI and Anthropic both reject an unanswered
one with a 400 on the *next* request — which poisons the conversation rather
than skipping a call. If the engine declines to run a call (loop guard, early
abort), it still records a synthetic result (`_record_unrun_call`). Compaction
has the same duty: a view must never hold a call without its result.

**A model on this computer isn't given every tool.** It reads all definitions before its first word, so
`held_back.py` gives it what ordinary chats take (in a repository also what code takes) and one line for each
other group that is on. Such a group comes in for the rest of the chat when a message has one of its words
(`_ASKS_FOR`) or `tool_search` found it, which costs a second reading. That follows from the messages alone
(`asked_for`), so nothing is stored. A new group needs its words there, and a tool that a given one could be
mistaken for (the calendar for a reminder) belongs in `_IN_FULL`, with all that goes with it: a small model takes
what it has and doesn't look for more. Cloud models, helpers and routines get what they always got.

### Providers

`providers.py` is the only place mapping `"provider:model"` → client. Only
`ollama`, `magnitude`, `openai`, `anthropic` are treated as prefixes; anything else
(`llama3:8b`) is an Ollama tag. Clients expose the same surface: `chat`,
`chat_stream`, `chat_stream_assembled`, `list_models`. Switching provider means
rebuilding the client, in *both* directions — cloud→local included.

`providers.takes_tools` says whether a model takes tools: Ollama lists what a model can do,
and drops them without a word where its chat template doesn't hand them on
(`ollama_client._shows_tools`). One that nobody can tell about raises `ToolsUnsupportedError`,
and the engine notes that per model in the config. Without them it is a **text tool protocol**.
`calls_in_words.py` tells such a model every tool with an example, as the last thing in its
instructions, and reads what it makes of that: `<tool>{…}</tool>`, code blocks, Python calls, JSON
that is nearly right. A call ends the reply, because what a model writes behind one is made up. It
also finds the calls that a model with native ones writes as text now and then. How each family of
models was trained to write one (`<function=…>`, `[TOOL_CALLS]`, …), which Ollama often passes on
as text for a file from Hugging Face, is `written_calls.py`: a new way goes there, into `CALL_RX`
and `BLOCKS` (what stays off the screen) together.

### Context, tokens, effort

`services/compact.py` — `manage_context()` runs before **every request**, not once per turn, and
never changes the chat: `engine.messages` is what was said and what is saved, `view()` is what the
model is sent (a `<<COMPACT_SUMMARY>>` message in place of the older ones). Nothing that changes from
turn to turn goes into the system prompt, or a local model reads the whole chat again.
Files from Hugging Face come with a list of marks to stop at, which can hold those a model begins with: `_mended_stops`.
A reply gets no longer than the context (`OllamaClient._apply_keep_alive`), because Ollama doesn't end
one that fills it: it lets the model forget the question and write on.
`token_count.py` counts provider-aware with a deterministic fallback. The **effort dial**
(`/effort`, `/api/effort`) is two things: a section at the end of the system prompt, and how long the
model may think, which each client sets in the way the model takes (`_as_asked`, `_reply_options`):
its own levels (cloud, gpt-oss, Muse Glimmer in Magnitude), "Reasoning strength" (Muse in Ollama) or
`reasoning.BUDGETS`. Ollama has no such limit, so `chat_stream_assembled` ends the thoughts itself and
has the model go on from them, closed (`_can_be_cut` says which templates allow that). Thresholds (`COMPACT_TOKENS`, `LOOP_THRESHOLD`) are
constants at the top of `engine.py`, commented with why they were retuned; read those before
changing them.

### Voice chat

`voice_files.py` downloads what it needs after a click (the sherpa-onnx library from its PyPI wheel,
unpacked and never installed; speech recognition, voice and speech detection from Hugging Face; all
pinned by size and SHA-256). `voice_worker.py` calls the library through ctypes, in two processes
("ears" and "mouth") that live only as long as the conversation: a crash in there must not take the app
along, and the memory comes back. Raising the library's version means comparing its structures with
the C header again. All of it stays on the processor, because the model fills the graphics card.
`voice.py` decides when somebody has finished (`Listener`). The page (`voice.js`, loaded before `app.js`)
has the microphone and plays the voice, since only the browser can take its own sound out of what it hears.
What was said goes out as an ordinary message with `spoken`: a note behind the words (`voice.SPOKEN`),
no thinking, and the chat's name only afterwards. Nothing else about the request changes, or a local
model reads the chat again. A yes to a permission is never taken from a voice. `tests/real/voice.py` tries
the real files on Windows and a Mac (workflow "Real engines").

### Web search and deep research

`search_services.py` is the table of services that can be chosen (`config["search"]`); `web.find()` asks
the chosen one, then DuckDuckGo and Bing, and says so when it had to. None is ever taken unasked, since
what is searched for goes there. `research.py` is deep research: the order of the work is code, and the
model only plans searches, says what is missing and writes the report. A message that begins with
`/research` starts it (`QueryEngine._to_research`); the button on the page only writes that prefix, so
drafts, queues and edits need nothing of their own. What the model gets are passages in the pages' own
words, never longer than `QueryEngine.room_for_result()`, or the middle is cut out before it is sent. The
list under a report comes from the tool's result (`with_sources`), never from the model, and numbers go on
counting through one chat.

### Staying resident

There is no headless daemon, login service or container. The always-on gateway
is the desktop app in the tray (`desktop_background.py`): closing the window
hides it, and start-at-sign-in launches it with `--background`. Don't add a
second way to run the gateway; the terminal pairs through the running app.

### Persistence, and the import graph

Everything lives under `~/.config/cagentic/`: `config.json`, `notes/`,
`sessions/`, `projects/`, `tasks/`, `teams/`, `skills/`, `reminders.json`,
`history`, and **`state.sqlite3`**.

`storage.py` is a small transactional SQLite JSON store (`put/get/delete/
list_values/search_values/migrate_json_files`) with non-destructive migration —
sessions, projects, reminders and tasks still write their JSON files *and* mirror
into SQLite, so a downgrade doesn't lose data. The newer subsystems
(`personal_os`, `inbox`, `routines`, `proactive`) are SQLite-only, each owning a
namespace (`os_goals`, `os_events`, …).

A damaged or emptied database is put aside and built again from the newest good daily backup, what
can still be read of it and the chat files; `storage.problem()` tells the person. On a full or
read-only disk everything still opens. Change a stored record with `storage.edit` (one
transaction): the app and a terminal write at the same time. For chats, `sessions.save()` compares
with what its copy was read from and joins the two.

Mind the import graph, which has bitten this repo:

```
secret_store.py      (leaf — DPAPI sealing; imports nothing from the package)
config.py            (bottom — imports only secret_store)
  └── storage.py     (imports config_dir)
        └── everything else
fmt.py               (leaf — imports nothing; safe from any layer)
```

`config.py` must never import `storage`, or `import cagentic` dies with a
circular import. Its one package import is `secret_store`, which seals
secret-named config values with DPAPI on Windows at save and opens them at
load, so the rest of the program only ever sees plain values. Shared display helpers (`fmt_duration`, `fmt_ago`,
`status_mark`) live in `fmt.py` for exactly that reason.

### Per-project config

`project_scope.py` reads `.cagentic/` from the *workspace*, so agent
configuration can be committed and shared:

```
.cagentic/
    settings.json         shared, committed — permission rules
    settings.local.json   personal, gitignored — overrides the above
    commands/*.md         custom slash commands
    skills/*.md           project skills, shadowing the user's own
```

Project files take precedence over the user's global ones: a repo saying "use
tabs here" outranks a personal default, and a fresh clone should behave right
with no setup.

### Memory and self-written skills

`memory.py` is Cagentic's own long-term memory of the user: one fact per
record in SQLite (namespace `memories`), deduplicated on write (a refinement or
near-identical rewording updates the old record), secrets refused, injected by
`fetch_system_prompt_parts` as "notes, not instructions" when the `memory`
group is on. `skills.py` writes skills as `skills/<name>/SKILL.md` with
`author: cagentic` front matter and archives every overwrite to
`skills/.history/`. `permissions.SELF_MANAGED` lets `memory` and `skill_save`
(own skills in the user folder only) run without a prompt, but never in dry
run, under ask-all, or for a headless resolver. A skill's steps come as the tool's result, so using
one doesn't change the system prompt.

`learn.py` reads a chat once nobody needs the model: a finished turn is noted
(`Learner.note_turn`), and `learn.passes` reads what is on the list after `QUIET_SECONDS` without a
message, only with the model that is in memory, without reasoning, and ends the moment somebody
writes. It keeps only what the person typed, never tool output, so content the agent *read* can't
become a memory. Sub-agents and routines set `engine.learning = False`.

### The personal-OS layer

Every time a person or a model says goes through `when.parse()` (one moment) or `when.parse_repeat()`
(days of the week), which answer None unless they understood all of it. A tool refuses such a time:
saved without one, a reminder never rings. `when.say()` is how a time is told, everywhere.

`personal_os.py` (goals, calendar events, deadlines) backs the agent's `life`
tool group. It used to also back a gateway dashboard; that dashboard and its
~25 `/api/os/*` routes were removed, so the *only* way in is now the tools —
which means a change here shows up in chat, with nothing to keep in sync.
`capabilities.py` went with it (it existed to build the architecture map for
the dashboard's Skills page). Around it: `proactive.py` (what Cagentic says by itself: one notice per
thing, once and on time; the bell in the header shows them through `/api/notices`, and Settings >
Notifications lists reminders and routines through `/api/planned`), `routines.py` (user-defined
scheduled routines evaluated locally — `Gateway._run_proactive_routine` runs them through
`routine_agent.py`, an unattended engine turn (`state.unattended`) with a fixed allow-list of local
reads and additive writes enforced by `AppState.tool_allowlist`; a routine with `web=true` gets the
web tools instead and nothing personal), `integrations.py`
(read-only iCalendar / CalDAV — open standards, no vendor SDKs), and
`inbox.py` (local capture + standards-based email ingestion).

### The model browser

`model_hub.py` backs the gateway's Models dialog (LM Studio-style): live
Hugging Face search filtered to GGUF, a curated Ollama library list (ollama.com
has no search API, so it is data in that file), and downloads that are plain
`ollama pull` calls — `hf.co/<user>/<repo>:<quant>` for Hub files. No new
dependency and no second runtime: a downloaded model is an ordinary Ollama tag.
Its first tab, "For this PC", is `hardware.py` (memory and graphics card read with the stdlib;
unknown stays unknown, never guessed) feeding `model_hub.recommend()`. `hardware.verdict()` is the
only rule for what fits, everywhere and for both engines: "Runs well" is a model that fits the
graphics card, or a mixture of experts that fits card and memory together. What Magnitude would run says so
(`fitName` on the page, `local_models.fit_words` in the terminal), and what has no room in memory is slow
with it, not too big (`with_magnitude`, an estimate). Its own answer, once it has given one, stands before ours
(`magnitude_verdicts`, `local_models.as_told`). `model_hub.identity()`
compares models across names and engines. Hugging Face results pass through `group_repos()`, which folds re-uploads of one model (same
`base_model:quantized:` tag, or names that differ only by packaging) into one row with the rest
under `variants`.
`PullManager` runs pulls on daemon threads and the page polls
`/api/models/pulls`, so a download outlives the dialog; `Gateway.is_busy` reports
a running pull so nothing restarts the app mid-download. There is one downloader for the app, the
terminal and both engines: get it from `model_hub.ollama_downloads()`. What passes by waiting (no
internet, a busy server, Ollama restarting) is waited out however long it takes, keeping what has
arrived; a download that is *stopped* (cancelled, failed, or the app closed) leaves nothing on the
disk, so quitting asks first (`Gateway.quit_warning`). `pull_progress.py` works out speed and time
left, `pull_records.py` lets the next start say that a download was cut off.
A model stored in several files (`…-00001-of-00003.gguf`) is the one download Cagentic does
itself, in `split_models.py`: Hugging Face's Ollama endpoint refuses those, but Ollama's
create call (0.35+) takes the parts. They wait in `cagentic-downloads` beside Ollama's
`blobs`, because Ollama deletes files no model uses when it starts.
`pull_cleanup.py` deletes what a cancelled, failed or interrupted download left: only files it saw
that download fetch, never one an installed model lists or something is still writing. Whatever
downloads a model must note its files there.
`ollama_support.py` answers "can this Ollama run that architecture?" before a download by
loading a header-only GGUF of a few dozen bytes (kept off the graphics card, hidden from model lists, deleted
after) and caches the answer per Ollama version. Anything but a clear no must let the download go.
`installed_problem()` there also remembers what loading a downloaded file came to.
`model_memory.py` is the other half: loading a model into memory and freeing it
(`/api/models/load`, `/unload`, `/loaded`). What is loaded is always Ollama's `/api/ps`
answer; only the in-between states are kept there. A load must send the same `load`
dials as a chat, or the next message reloads the model, so one that is changed during a reply waits
for its end (`Gateway._late_dials`). Two loads that somebody waits for go in the
order of `model_memory.turns`, never by the clock, and a chat whose model has no room beside the one
that is answering waits for that reply (`Gateway._ahead_of`). Every row and event says what it waits
for in `waits_for`, and the page has one sentence for each (`waitHint`). `ollama_client._Use` tells from the time Ollama
will free a model whether another program has used it since; quitting leaves such a model alone.

Which model answers has one rule per question. `Gateway._why_not(spec)`: can this one be chosen, and
if not, why, as a sentence. `Gateway.default_model`: what new chats begin with, the person's own last
pick in the app, a terminal or Settings, and all that `config["model"]` ever holds; the open chat's
model is another thing. `Gateway._model_after`: who comes next when that one is deleted, never a cloud
model. On the page `modelNamed()` is what the header names and `choiceTaken()` what a message waits for.
A choice belongs to a chat: routes take its id as `chat`, `chat.spec` is what was chosen and
`chat.engine` keeps the old model until its reply has ended (`_use_chosen_model`). What a person reads
is `model_names.title()`, of which the page's `modelTitle` is a copy, rule for rule (a test compares
them). Ollama can have one file under several names and has it in memory once: compare with
`Gateway._ids(spec)`, and `_model_id` is only for the name itself.
What is known about a cloud key is `providers.check_cloud`'s to say; what Cagentic asks a cloud model
by itself goes through `providers.ask_briefly`, and `QueryEngine.count_cost` puts it on the bill. The terminal has the same list and
names through `model_choice.py`, and downloads and loads through `terminal_models.Engines`.

A message brings its model into memory as a step of its own, before the first request of the turn
(`Gateway._bring_in_model`, called by the engine through `get_ready`), so the page can say so and
Stop can end it. `hang_up.py` is how another thread ends a request: `requests` can't be
interrupted, and Ollama drops a load only when the connection goes. A turn runs under one
`hang_up.Call`, so Stop reaches whatever it is doing: a request, a load, a command, a page. What
nobody is waiting for never pushes a model out and gives way to a message (`Gateway._go_first`):
routines and helpers are `hang_up.Errand`s (`Gateway._errand`), and a learning pass just ends. So does
`read_ahead.py`: while somebody types, a model in memory reads what their message will come with, so
`QueryEngine.next_request()` has to stay the same as what a turn sends. Every
request to this computer goes through `loopback.py`: no proxy, and no two seconds per request on
Windows for `localhost`.

`ollama_log.py` reads what only Ollama's log tells, on macOS and Windows: how far a model has read its request
(`reading` in `/api/models/loaded`), and after a load whether a part of it missed the graphics card for want of
room (`spilled` on its row, the only sign of that on a Mac). If a smaller batch makes it fit, `OllamaClient.load`
loads it again with that and keeps the number for this model and context (`_batch_that_fits`), which goes out with
every request like a `load` dial. Where no batch is small enough the context gets shorter (`_SHORTENED`, until Cagentic
is closed, never below 32K when it was chosen, and then said in the chat): `context_of(model)` is what a model gets, not
`num_ctx`. Nobody should have to change settings for a usable speed. A batch or number of layers set by hand stands. Without the log nothing changes.

`picture_part.py` leaves the part of an Ollama model that sees pictures out of memory until a chat has
one (`ollama.pictures_on_demand`, off by default). Ollama has no switch for it, so there is a second entry
of the same file, `cagentic-without-pictures:<digest>`. Only `OllamaClient` knows of it: `_as_loaded` puts it
into a request, `list_models_detailed` and `loaded_models` take it out again. Say how big a model is in
memory with `loads_size(row)`, not `size`, and tell the client with `expect_pictures` before a reply loads.

How much memory Ollama keeps the context in (Settings > Tuning, `ollama_env.py`) is no dial: Ollama reads
it from its environment when it starts. The system's own record (the registry, launchd) is the only one,
our config has none, and a change restarts Ollama. An Ollama we start gets it through `hand_on`.

### Two local engines, one list

`local_models.py` makes Ollama and Magnitude one thing to the person: one list, one set of routes
(`/api/models/pull`, `/pulls`, `/load`, `/unload`, `/delete`), one download bar, one menu group.
A name starting with `magnitude:` is what tells them apart; there are no `/api/magnitude` routes and
no tab of its own, and none should come back. `engine_for()` picks the engine when a download is
offered: Magnitude only for mixture-of-experts models Ollama would run badly, and for everything its
makers put out themselves (`magnitudedev` on Hugging Face, and any file in their EQ1 to EQ8 formats,
which nothing else opens). `magnitude_builds.py` knows those versions and why one would take them
(`reasons`); it may only say what is true on this computer or was measured, with the source. `Downloads` and
`Memory` give Magnitude the same surface as `PullManager` and `ModelMemory`. Magnitude is installed
as the first step of the first download that needs it, after a yes (`needs_setup`). A model it
refuses goes to Ollama if that can run it. It also lists the files in Ollama's folder; those copies
are hidden while Ollama lists them (`installed()`), so read models from `Gateway.installed_models`.

One file, either engine: `local_models.take_over` has Magnitude run a model of Ollama's from the file
where it is, and `give_back` undoes that (`POST /api/models/engine`, offered by `can_take`). Its row is
Magnitude's then, with Ollama's names for it under `shared`, and every list leaves Ollama's row out. A name
that comes out of a chat or a setting goes through `as_run()` first, since it can be the other engine's.
The file stays Ollama's: deleting it happens there, under all its names, because `magnitude models rm`
only hides it.

### Magnitude, the second local engine

`magnitude.py` installs, starts and manages Magnitude (Apache 2.0), which runs mixture-of-experts
models larger than the graphics card; `magnitude_client.py` chats with it (`magnitude:<id>` specs).
Ollama stays the default for everything else. Chat uses its OpenAI-style HTTP API on
`127.0.0.1:10100`; downloads, loads and the model list go through `magnitude models … --json`,
because the HTTP API has no public route for them. Rules that matter:

- Only a file in its own format asks for an update of an older Magnitude (`needs`, after a yes);
  `Engine._update` waits until ours is idle and never ends somebody else's.
- `magnitude_verdicts.py` asks `magnitude models show` what fits before a download, only for the one
  repository whose page is open (Hugging Face answers 429 after a few dozen, and then refuses downloads
  too), and keeps the answer for a week and this computer. Nobody waits for it.
- Nothing is installed without a click, and the version is pinned (`TESTED_VERSION`): it is 0.3.x
  with near-daily releases. Retest chat, a tool call and `simplify()` before raising it.
- We stop only the `magnitude serve` this process started. Listing models never starts it; an opened model
  page does while nothing is in memory, and picking, moving, loading, messaging or deleting one of its models does, and so does a download.
- With nothing loaded, the one we started ends after some minutes (`Engine._rest`): it kept 900 MB.
  Its list shows a load only once it has taken the order, so ours are counted (`Engine.at_work`).
- A load frees the other engine first and waits until it has left the memory
  (`Gateway._make_room`), since each sizes itself against free memory. Choosing alone frees nothing.
- A stopped download is deleted, where Magnitude would keep it and resume. Ours are noted in
  SQLite until they finish. `models rm`/`cancel` leave most of a stopped or failed download behind
  (0.3.51), so `magnitude_files.py` deletes it from Magnitude's folder, never when in doubt.
- Its context window is what it reports per model, never `ollama.num_ctx`. A model left on its
  automatic size (the largest that fits anywhere, very slow) is limited to `MAX_CONTEXT` before its
  first use, in `Engine.limit_context`; a size chosen in Magnitude stays.
  Settings > Tuning sets it per model (`/api/models/context`), only to the sizes Magnitude offers
  (`context_sizes`) and never during a reply, since the model is loaded again for it.
- Its speed estimates run high (161 tokens/s promised, 58 measured), so nothing we show uses them.

### Pictures, a third engine

`create_image` makes and changes pictures with stable-diffusion.cpp, which neither Ollama (no pictures
on Windows) nor Magnitude can. It is no chat engine: nothing of it is in `local_models` or `providers`.

- `image_files.py` has the models and the program, every file pinned by size and checksum, in
  `images/` in the config folder. Which build is fetched goes by the graphics card; the one for NVIDIA
  falls back to Vulkan when it finds no card (an old driver). A model is offered only if its licence
  allows any use. Raising `_TAG` means new checksums and a run of `tests/real/images.py`.
- `fetch.py` is the download: it waits out what passes, and its waiting room is deleted however it ends.
- `image_engine.draw` starts the program once for each picture, so Stop is the end of a process and the
  memory is free again when it ends. Its progress is read from the bars it prints (`_told`).
- `Gateway._picture_room` empties the graphics card first. While `chat.drawing`, other chats with a model
  on this computer wait (`_ahead_of`), and `chat.drew` has the chat's own model brought back before its
  next request. The terminal's is `terminal_models.Engines.picture_room`.
- The model never sees the picture, and is told so. The page draws it from `body.picture`
  (`steps.told`), in `gateway_assets/pictures.js`, which also has the Pictures tab.

### Sub-agents and teams

`subagent.py` forks a child `QueryEngine` with fresh `messages[]`, inherited
state, a **fresh permission cache**, and `auto_deny_resolver` — it must never
block on a terminal prompt. `teams.py` holds long-lived teammate personas with
mailboxes; `coordinator.py` ticks them, forking a sub-agent per teammate with
non-empty mail. Exposed as `agent_call` / `agent_call_async` and the `teams`
group.

What ends in the background (`background.py`: a helper, a command, a team) goes to its chat through
`background.tell`, into the version of the reply that sent it; `Gateway._hear` and
`terminal_background.Beside` say so. A job is written down while it runs, with its process, so the next
start (`background.catch_up`) can say that it was cut off and end a server that was left behind.

There are three lists, and each tool points to the others (`tools._elsewhere`): the person's own to-dos
are reminders without a time, `checklist` is the model's for one chat (`session["todos"]`), `tasks` are
for longer projects.

### Connected services (MCP)

`connections.py` is the one way to connect and disconnect a service, for the page (Settings >
Connections), the terminal (`/mcp connect`) and the model (`mcp_connect`). `mcp_catalog.py` lists the
services with one click: only ones that let a program nobody registered sign in (not Google, Slack or
Figma). GitHub is in the list but is no MCP server here: it has its own tool group, and
`github.account_here` finds the account Git is signed in with.

- `mcp_auth.py` is the sign-in (OAuth 2.1 with PKCE, the spec's discovery, registration). Renewal
  tokens count once with Notion and a second use ends the sign-in, so a renewal is one transaction
  over all processes. `site/oauth/client.json` is who we are for services that read it from there; a
  test compares it with the app. Secrets and tokens are sealed by `secret_store` and never shown.
- `connected_tools.py` puts a service's own tools beside ours (`offer`), as many as `room` allows. What
  it offers depends on the tools and the room alone, never on the message, since a changed list makes a
  local model read everything again. The rest stays reachable through `mcp_list_tools` and `mcp_call`.
- What a server offers is remembered (`storage`, `mcp_tools`), so a chat begins without starting one.
- A tool a catalog service marks as read-only runs unasked, only at that service's own address, and
  asks when its arguments hold an address nobody showed. A server somebody added by hand always asks:
  its marks are its own word.

### Workspaces, the browser bridge, and discovery

`workspaces.py` enforces canonical, allow-listed workspace roots (the gateway can
switch directories, so this is a real boundary). The one way past the list is Settings > General >
Folder: the desktop shell opens the system's own folder window and hands the pick to
`Gateway.choose_workspace`, which no HTTP route reaches. `browser.py` runs an HTTP server
bound to `127.0.0.1` that the unpacked `extension/` long-polls; reads are
unprompted, anything that acts goes through the permission gate. Get the bridge from
`browser.bridge_of()`. Chrome loads the extension from a copy in the config folder
(`place_extension`), where `connection.json` tells it the port and the key, so nobody pastes either;
its id is fixed by the key in the manifest, and only that id may show the app's page in a frame.
With several Cagentic running, Chrome goes to the one that was asked last. The gateway
additionally requires a per-process token plus Host/Origin checks on `/api/*`.
`/api/files/show` opens a file on this computer's own screen, so it answers only the app's window,
never a paired phone, and opens only what can't run (`open_file.OPENS`).
Paired devices each hold their own token (`paired_devices.py`, stored as a
SHA-256 only) so one can be removed alone. LAN exposure is plain HTTP, so the
app no longer offers to turn it on (`gateway.LAN_PAUSED`); a hand-set
`gateway.lan` still works until TLS arrives with the phone app.
The way in for a phone is Tailscale (`tailnet.py`, Settings > Devices, `gateway.tailscale`): a second
listener on the Tailscale address only, which the Tailscale program names, never guessed from the range.
A request there has to call us by that address or name: one that says "localhost" is refused, since
the page for this computer holds the gateway's own key. On a phone the page is laid out by the block "A phone" in `app.css` and `PHONE_MEDIA`/`TOUCHED` in
`app.js`: small and touched, never just narrow.
`/` gives a phone `pair.html` until it has a
cookie from `/api/pair`, then the page with the phone's own key in it; the cookie never opens `/api/`.
A phone that lost the cookie gets in without a code (`/api/pair/again`): by the key in its `localStorage`, or by who
Tailscale says it is (`paired_devices.known_again`; the person's own phones only, `tailnet.read_phone`).
Where `tailscale serve --tcp` holds the port already, calls come in on 127.0.0.1 with that address as Host: that counts too.
Which phone is calling can't be seen then, so `_TicketHandler` on a port beside it tells the page.
Another computer is another address (`/api/computers`, the sidebar's `#computerBtn`, on a phone only): it asks the
person's own Tailscale devices for `/api/presence`, which tells the network a name and nothing more.
What the page says about the computer comes from it (`computer` in the bootstrap, `theComputer` in `app.js`),
never from `navigator`: that is the phone.
`discovery.py` is a hand-rolled mDNS *responder* only (IPv4, `_cagentic._tcp.local.`)
so a LAN client can find the gateway (it was built for the shelved iOS app, and runs only
in LAN mode); it never browses.

## Change recipes

Each of these is a set of places that must move together — the repo has broken
before when only one of them did.

- **New tool** — body `t_<name>(args, ctx) -> str` in `tools.py` or
  `coding_tools.py`; schema registration; membership in a `TOOL_GROUPS` entry;
  a `READ_ONLY` listing if it is safe to run concurrently and without approval;
  a label in `tool_labels.py`. A new group also gets its name and one line in
  `tool_labels.GROUP_LABELS` (and `FOLDED_GROUPS`), and if it needs more than its switch
  (a token, an extension), `Gateway.connections()` and `ST_NEEDS` in `app.js` say
  what. Paths through `_resolve_contained()`, errors as
  `ERROR: …`. A person never sees that answer as it is: `steps.told()` turns it into the
  line of the step and what opens under it, live and in a reopened chat alike, so look at
  what it makes of the new tool's answers (`tests/test_steps_you_can_open.py`).
- **New event kind** — `EventKind`, `agent.render_event`, the gateway's SSE
  mapping. All three, same commit.
- **New terminal slash command** — an entry in `prompt.COMMAND_GROUPS` (the
  single catalog feeding both `/help` and the completion popup) *and* a branch in
  `cli.repl()`. `tests/test_polish.py` asserts the two match.
- **New web slash command** — `gateway.GATEWAY_COMMANDS`, `Gateway._handle_cmd()`,
  and the command-matrix tests. Don't add a web command when an existing chat
  control is the clearer interaction.
- **New setting** — a field in `Gateway.get_settings()`, a branch in
  `update_settings()` that accepts it *alone* (each control posts only its own
  field; there is no Save button), a row in the right `st-pane` of `index.html`
  with `data-setting="<field>"`, and a case in `tests/test_settings_system.py`.
  Looks-only choices (text size, width, send key) are per-device instead:
  `PREF_DEFAULTS` in `app.js`, a `data-*` attribute set by `applyPrefs()`, and a
  `:root[data-…]` rule in `app.css`. A secret is stored and never sent back.
- **New tuning dial** — a `Dial` row in `tuning.py` (the one table `/set`, the
  Ollama client, the engine and the gateway read) and a control with
  `data-tune="<name>"` in the Tuning pane; `tests/test_tuning.py` asserts the two
  match. `load` dials must go out with every request, titles included, or Ollama
  reloads the model between them.
- **New provider capability** — every client in `providers.py` exposes the same
  four methods; adding a fifth means adding it to all three.
- **New persisted subsystem** — SQLite-only via `storage.py` with its own
  namespace. Don't add new JSON-file storage; the file mirroring that exists is
  a migration compatibility shim, not the pattern.

## Repo conventions

- Windows is a first-class target: guard with `sys.platform`/`os.name`, use
  `Path`, don't assume `chmod`/`fchmod` works, and remember SQLite holds file
  handles that Windows won't let you unlink (test teardown must tolerate it).
- File edits read and write **verbatim** (`newline=""` on both sides) so a
  CRLF file survives an edit. Use `_read_text_robust` / `_write_text_raw` /
  `_restore_eol` rather than `Path.read_text` / `write_text`.
- Comments explain *why*, usually citing the bug that motivated the code. Match
  that; don't strip them. The module docstrings in `sandbox.py`, `discovery.py`
  and `desktop_background.py` are the house style: what it does, and what trade it made.
- Terminal output goes through `ui.py` — its palette, markers (`✦ ◦ · ↳ ✓ ✗ ❀`),
  `ui.sync_write` (shared paint lock with the status bar and spinners), and the
  UTF-8/ANSI setup at import. Never `print()` escape codes directly.

## Testing conventions

- Tests are named for the *change* they defend, not the module they cover —
  `test_safety_regressions.py`, `test_stale_edits.py`, `test_context_overflow.py`.
  When you fix a bug, add the case to the file that names that class of bug
  rather than creating a new one per fix.
- Tests must not touch the real `~/.config/cagentic/`. `tests/conftest.py` gives the whole run one
  temporary folder and refuses connections to a real Ollama or Magnitude; a test that persists
  anything still sets `XDG_CONFIG_HOME` to a tmp dir of its own (`monkeypatch.setenv`, or
  save/restore in `setUp`/`tearDown`), which is the one knob `config.config_dir()` reads. Teardown
  also has to tolerate an un-unlinkable SQLite file on Windows. A test whose model is a stand-in
  uses the fixture `model_is_there`.
- No network in tests: providers, the gateway and MCP are exercised against
  fakes. A test that needs Ollama running is a broken test. `tests/conftest.py` answers a request to
  any other computer with "no connection" and fails the test that made it.
- `tests/e2e/` drives the web UI in a real browser (Playwright) against a
  scripted fake model. It skips when Playwright isn't installed; CI's `e2e` job
  installs it. Set `CAGENTIC_E2E_CHROMIUM` to reuse a local Chromium binary.
- `tests/real/drive.py` uses the app with a real Ollama and a real Magnitude: installs, downloads,
  cancels, loads, chats, deletes, quits. The workflow "Real engines" runs it on GitHub's Windows and
  Mac machines, when a pull request gets the comment `/real-engines` or the drive itself was changed. It
  downloads a few GB. Run it after a change to how an engine is found, started or cleaned up after;
  the stand-ins can't show that.
- `tests/real/images.py` does the same for pictures, in the same workflow.
- `tests/test_polish.py` and the gateway command-matrix tests exist to catch
  half-finished features (a command in one catalog but not the other). If one of
  them fails, the fix is almost never to edit the test.
