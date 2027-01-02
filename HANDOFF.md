# Handoff

For an agent (or a person) who has never seen this project and should start working now.

**Current as of 0.8.5.2** (2027-01-02). Everything under [Where it stands](#where-it-stands) is
rewritten with every release; a test fails when the version here isn't the one being released.
What changed after that is in `git log v0.8.5.2..origin/main` and the open pull requests.

## Start here

1. Read this page. It is the only one that says where the project *is*.
2. Read [CLAUDE.md](CLAUDE.md): how the code works, and the "change recipes", the places that
   have to move together. It is long; the layout, the architecture section you touch and the
   recipes are enough to begin.
3. Read [AGENTS.md](AGENTS.md) before you open a pull request.
4. Look at what is under way, so you don't do it twice: open pull requests, and the
   `## Unreleased` section at the top of [CHANGELOG.md](CHANGELOG.md), if there is one.

Set up and check that it works (Python 3.10 or newer; on Windows it is `.venv\Scripts\`):

```bash
python run.py --install --version             # makes .venv, prints the version
.venv/bin/python -m pip install -e ".[dev]"   # pytest, ruff, mypy
.venv/bin/pytest tests/test_packaging.py -q   # a few seconds
```

No model, key or network is needed for that, nor for any test.

| You want to | Do this |
|---|---|
| Use it in the terminal | `python run.py` (needs Ollama or a cloud key to answer) |
| Use the desktop app | `python run.py --desktop` |
| See the page in a browser without a model | the tests in `tests/e2e/`: they start the real page with a pretend model. Needs `pip install playwright`; `CAGENTIC_E2E_CHROMIUM` names a Chromium you already have |
| Try real Ollama and Magnitude | the comment `/real-engines` on your pull request: it runs `tests/real/drive.py` on GitHub's Windows and Mac machines and downloads a few GB |
| Run failed or cancelled checks again | the comment `/rerun` on the pull request |
| Publish a release, after Mete said yes | the comment `/publish` on its merged pull request; the steps are in [packaging/release/README.md](packaging/release/README.md) |

**None of this needs a computer of Mete's. Don't ask for one.** The comments are read by
[from-anywhere.yml](.github/workflows/from-anywhere.yml), because GitHub refuses an agent in the cloud
a workflow start and a re-run. The signing key is a secret of the repository, and only the publishing run
uses it. What no cloud machine can show is under [Never tried for real](#never-tried-for-real):
ask Mete to try that in the installed app, in words, and go on without it.

## What it is

Cagentic is a personal AI assistant that runs on your own computer: a desktop app and a terminal
program over one agent loop, with models from Ollama, Magnitude, OpenAI or Anthropic. It chats,
works on files and code, runs commands with approval, and keeps reminders, notes and goals.

Where to look first:

| Part | File |
|---|---|
| The agent loop | `cagentic/engine.py` |
| Terminal | `cagentic/cli.py`, `cagentic/agent.py` |
| Desktop app and the server behind its page | `cagentic/desktop.py`, `cagentic/gateway.py` |
| The page itself | `cagentic/gateway_assets/app.js`, `app.css`, `index.html` |
| Tools, and who may run them | `cagentic/tools.py`, `cagentic/permissions.py` |
| Finding, downloading and loading models | `cagentic/model_hub.py`, `cagentic/local_models.py`, `cagentic/model_memory.py` |
| Updates of the installed app | `cagentic/updater.py`, `packaging/` |

## What Mete has decided

Mete owns the project. These are settled; don't reopen or work around them without asking.

- **A release goes out only when Mete says so.** Merged isn't released.
- **No agent needs Mete's computers.** "You shouldn't ever need my PC again" (1 January 2027).
- **Annoyances count as bugs.** "Just make things MAKE SENSE": fix what is clumsy or confusing,
  not only what is broken.
- **Nobody has to change settings to get a usable speed** (2 January 2027).
- **A download that is stopped leaves nothing on the disk.**
- **The app is the product.** The gateway runs only inside it; there is no hosted version and no
  server mode. The old iOS app is shelved; its rebuild is pull request 84.
- **The look is black and white with the ring logo** ([design-system/](design-system/)).
- **The Mac app is not signed with an Apple Developer certificate** for now.
- **Say whose idea something was.** A choice an agent made is written down as the agent's, never
  as Mete's.

## Where it stands

### What 0.8.5.2 changed

Mete asked for a faster first reply, after "Hey" took a model 19 minutes, and said that nobody should have to
"fidget with stuff like batch size" for a usable speed. How it is solved is the agent's choice. What changes
how you should work here; the rest is in [CLAUDE.md](CLAUDE.md):

- A local model starts with few tools (`held_back.py`). A new group of tools needs its words in `_ASKS_FOR`.
  Look at what a small real model does with a change there: two designs that looked right failed with one.
- What a model is loaded with is `OllamaClient.context_of(model)` and `memory_options(model)`, never the
  setting: both get smaller by themselves when a model missed the graphics card.
- `ollama_log.py` reads Ollama's log, whose lines can change with any version. Everything works without it.

From 0.8.5.1:

Mete asked for all three: effort that really changes an answer, a phone whose keyboard stays closed when a
page about models opens, and the exact quant "and everything" of an installed model. How each works is the
agents' choice. What changes how you should work here:

- Effort limits how long a model thinks (`reasoning.py`, `ollama_client.py`, `magnitude_client.py`), and its
  section is the last part of the prompt. Don't put anything behind it.
- The quant of a model of Ollama's comes from `model_hub.exact_quant`, never from `quantization_level`
  alone: Ollama says "unknown" or the nearest one it knows for many files from Hugging Face.
- A fact about an installed model goes into `mbAbout` in `app.js`. What the engine doesn't say stays out.
- On a phone nothing takes the focus into a text field by itself, or the keyboard opens.

From 0.8.5:

Mete asked whether Cagentic should make pictures, and said yes to building it. The program, the two models
and how it looks are the agent's choice. What changes how you should work here; the rest is in
[CLAUDE.md](CLAUDE.md), under "Pictures, a third engine":

- The model that makes pictures is no chat model: nothing of it is in `providers` or `local_models`.
- It and the chat model take turns on the graphics card (`Gateway._picture_room`). Whatever brings a model
  into memory has to respect `chat.drawing`.
- `fetch.py` is the downloader for files that no engine downloads for us. Voice chat uses it too.
- `tests/real/images.py` prints its pictures into the log as base64, so an agent in the cloud can look at them.

Mete's phone was asked for the pairing code again and again. How that is solved is the agent's choice:

- A phone that lost its cookie gets in by the key in its `localStorage` or by who Tailscale says it is
  (`paired_devices.known_again`). One device can hold several keys now, all in one record, so removing it
  ends them all. Only the person's own phones and tablets are known that way, never a computer.

From 0.8.2:

Mete picked deep research, real files, voice chat and the work on Magnitude from a list the agent had made,
and asked for the smaller context memory. How each works is the agents' choice. What changes how you
should work here; the rest is in [CLAUDE.md](CLAUDE.md), under each name:

- `write_file` makes Word, Excel, PowerPoint and PDF files out of Markdown (`made_files.py`). There is no
  tool of its own for it, and the file's text is what was written, so read and edit it through the tools.
- One file can be run by either engine: `local_models.as_run(spec)` says by which one now. A chat or a
  setting may name the other, so ask it before you use a saved model name.
- Deep research is an ordinary message that begins with `/research`. Its list of sources comes from the
  tool and never from the model.
- Voice chat's library is called through ctypes in processes of its own. Before raising its version,
  compare the structures with its header.
- How Ollama keeps the context in memory is set in its environment (`ollama_env.py`), not in our config.

From 0.8.1.2:

Mete asked that the app shows when Magnitude will run a model, with words like "runs well with Magnitude"
in place of "Too big". Where "Too big" stays is the agent's choice. What changes how you should work here:

- A label about how a model runs has to know the engine: `fitName` and `fitWords` in `app.js` take it, and
  `local_models.fit_words` has the same words for the terminal. Change them together.
- `local_models.with_magnitude` is the only place that says what Magnitude runs from the disk. It is an
  estimate, and what it lets through is never recommended.
- Mete wants the context percentage in sight all the time, not under the pointer: don't hide it again on a
  computer. That a phone has it in the chat's menu until half full is the agent's choice.
- "Load the picture part only when needed" (`ollama.pictures_on_demand`, `picture_part.py`) was the agent's
  idea, and Mete said yes to it for this release. That it is a switch, and off at first, is the agent's choice.
  It makes a second entry in Ollama, `cagentic-without-pictures:…`, that names the same file. `OllamaClient`
  hides it everywhere, so ask it for lists and never Ollama directly. Tried with the real Muse Glimmer file
  on a processor; what it gains on a graphics card hasn't been seen yet.
- The note `profile.md` is memory too, which Mete asked for. `notes.profile()` is the only place that finds
  it, `engine._profile_section` says what it is, and `QueryEngine._prompt_facts` sees when it changed.

From 0.8.1.1:

Mete opened 0.8.1 on an iPhone and asked for the page to be made for a phone, as a web app. How it looks
and behaves there is the agent's choice; Mete asked for the goal. What changes how you should work here:

- "A phone" is one question, asked in two places that have to stay the same: `PHONE_MEDIA` in `app.js`
  and the block "A phone" near the end of `app.css` (small *and* touched). A narrow window on a computer
  and Chrome's side panel have a mouse and are not one. `TOUCHED` is any touch screen.
- On a touch screen `input.focus()` does nothing unless it gets `{keyboard:true}`, because it would
  raise the keyboard, and every `:hover` rule is taken out when the page starts.
- Look at a change to the page at the size of a phone as well, with the keyboard open.

From 0.8.1:

- The page also runs on a phone (`IS_REMOTE` in `app.js`), signed in with a key of its own. Anything that
  opens a window or a file, starts a program or takes a password works on the computer only
  (`_from_this_screen`), so the page has to say that on a phone and not offer a button that is refused.
- There is a second listener, on the Tailscale address (`tailnet.py`). Who may come in there is
  decided by the address that was called, never by the caller's word: read the paragraph on it in
  [CLAUDE.md](CLAUDE.md) before you touch a check on Host or Origin.
- `tests/e2e/test_phone.py` goes the whole way at the size of a phone. 127.0.0.2 stands in for the
  Tailscale address; a Mac has it only after `sudo ifconfig lo0 alias 127.0.0.2`.

From 0.8.0, and still good to know:

- Services are connected on Settings > Connections. Read "Connected services (MCP)" in CLAUDE.md
  first. One goes into `mcp_catalog.py` only when a program nobody registered can sign in there.
  Lookups run without asking and changes ask every time; the agent chose that, not Mete.
- With an 8K context, instructions and tools together have to stay under 4,096 tokens, and two tests are
  close to that. GitHub's Linux machines count about 110 more than others do.
- A small model follows a hint at the end of a tool's answer, not the same words in the
  instructions (`mcp_text.next_step`).

The whole list is in [CHANGELOG.md](CHANGELOG.md).

### Under way

The new iPhone app, in pull request 84. Mete said to wait with it, so it isn't part of this release.
The bug hunts of December are over, and Mete asked to stop there: don't start another round unasked.

### Next

- The iPhone app (see above). The old one is in the history (`git checkout 2378967 -- iOS`).
- With it comes TLS for phones on the same network; until then the app doesn't offer LAN access
  (`gateway.LAN_PAUSED`). A phone's browser gets in over Tailscale (`tailnet.py`).
- Google Drive, Gmail, Slack and Figma can't be connected with one click, and GitHub not through its
  own sign-in page: each wants Cagentic registered with them, which only Mete can do.

### Never tried for real

The tests can't show these, so don't call them working, and say so if you get to try one:

- What 0.8.1.1 made of the phone page, on a real phone: the swipe and the room for the keyboard were
  tried in Chromium with a stand-in for the keyboard. (Pairing and chatting over a real Tailscale
  work on Mete's iPhone.) A second computer in the switcher, and Windows' question about the firewall.
  How Mete's phone lost its pairing wasn't found out, and the new ways back in were tried with stand-ins
  only: no real iPhone, no real `tailscale status` with a phone in it, and not whether Windows' firewall
  lets the small listener for `tailscale serve` through (if not, it asks for a code as before).
  Since 0.8.2 the phone names the computer it is on; a real Mac telling its own name hasn't been seen.
- Signing in at a real service (Notion and the others). What each says about its sign-in was read,
  except for Jira's, and a stand-in does the rest. Taking GitHub's account from Git on Windows.
- The four search services: their answers are made up after their documentation, as the
  cloud has no account with any. Deep research with a real Qwen3 4B on real pages works; the report has
  that model's mistakes.
- Speeds and "Runs well" on a real graphics card: checked against made-up hardware. Mete uses the
  app on one, and what is known from there is what Mete reported.
- A model that Magnitude reads partly from the disk, and how slow that is. Where "Runs slowly with
  Magnitude" ends and "Too big" begins is reckoned from what its makers published.
- What a smaller context memory (Settings > Tuning) does for speed on a graphics card. What it frees
  was measured on a processor.
- Magnitude's own versions on a graphics card, and whether they are faster. An EQ2 file has
  answered on a processor only.
- Making pictures on a real graphics card: how fast it is, and whether the chat model and the one for
  pictures take turns there without a hitch. GitHub's machines have none, and both models made their
  pictures there on the processor. Apple's graphics chips haven't been tried either.
- Voice chat with a real microphone and loudspeaker, above all whether it hears itself through the
  speakers of a computer and interrupts itself. Dictation in the app's own window on Windows, which
  uses the same. And most of the app on a real Mac.
- The Word, Excel, PowerPoint and PDF files in Microsoft Office. LibreOffice opens them, and they follow
  Office's own schemas.
- Real OpenAI and Anthropic keys, mailboxes and calendars; a real OneDrive.
- Effort with a finished Muse Glimmer reply through Magnitude, on a graphics card, and with Gemma 4. Qwen 3.5
  on High was never run to its end.
- A model that is loaded again with a smaller batch or a shorter context, on a real graphics chip. It was
  tried with the log lines of a Mac on which one didn't fit.
- Changing the context length of a large Magnitude model: tried with a 350M model on a processor.
- The in-app update from and to a four-part version (0.8.1.2, 0.8.5.1, 0.8.5.2). The comparison of versions is
  tested; pressing the button isn't.

### Known and not fixed

- Tasks are listed nowhere on the page.
- On Linux, Ollama's log is out of reach, so there is no reading progress, and a model that missed the
  graphics card isn't loaded again. The words that bring tools in are English; `tool_search` is for the rest.
- Small models of the two engines are never in memory together.
- The making of room for a model exists twice, in the gateway and in the terminal.
- On Windows with ripgrep, file search gave full paths and three tests failed (24 December).
  `search.py` reads as if that is fixed, but nobody has run them there since.
- When Ollama's address changes between two tries of a download, the half file stays at the first.
- Quitting can free a model that another program is getting an answer from at that moment.
- "Thought for 8 h" after the computer slept during a thought.
- On a Mac, a browser command given in the same few milliseconds in which Chrome ends the extension's
  worker is lost, and fails after 30 seconds: the connection doesn't look closed yet.
- The audit in `ci.yml` skips one Pillow advisory, CVE-2026-137940. Remove the flag, and the
  excludes in the two `.spec` files, once a fixed Pillow is pinned.

## What has cost people time

- `main` is protected: pull requests only, and lint plus every system has to be green. GitHub is
  short of Macs, so a Mac job that was *cancelled* after 15 minutes without a machine isn't a
  failure of yours. It is run again by itself, up to seven times; after that, the comment `/rerun`.
- A new push to a pull request ends the checks of the push before it.
- Windows' clock moves in steps of about 16 ms. Order things by a counter, never by time.
- Ollama doesn't end a reply that fills the context; it drops the start of the chat and goes on.
  Every request to a local model needs a limit on the reply's length.
- No lookbehind in the page's regular expressions: it stops the whole script on older Macs.
- GitHub refuses a push with anything that looks like a key, so tests write those in pieces.

## Private notes

This repository is public. Anything about Mete's computers, accounts or keys, open questions to
Mete, and security matters that aren't settled belong in the memory of the Claude project
"Cagentic", not here. An agent in that project starts with its `MEMORY.md`; any other agent asks
Mete.

## Keeping this page true

With **every release**, in the same pull request as the version:

1. Set the version and date at the top, and in `git log v…`.
2. Rename "What … changed" to the new version and rewrite it: only what changes how somebody
   should work here, not the changelog again.
3. Go through *Under way*, *Next*, *Never tried for real* and *Known and not fixed*. Delete what
   is done, add what is new. Check each line, don't carry it over.
4. Add to *What Mete has decided* only what Mete said.

Keep it to what fits in a few minutes of reading. How the code works goes into CLAUDE.md, how to
contribute into AGENTS.md. `tests/test_packaging.py` checks the version, the headings and the links;
whether the words are true is up to you.
