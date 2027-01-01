"""Cagentic with the real engines on a real computer: what the test suite can't show.

The suite has stand-ins for Ollama and Magnitude. They can't tell what Windows does with a file
that is still open, how long a refused port takes there, or whether an installer installs. This
drives the app's own backend through the routes the page uses, against engines that it installs
first. Every step says what it saw and how long it took; none stops at a surprise.

It installs programs, ends every Ollama it finds and deletes models, so run it only on a computer
that is thrown away afterwards (.github/workflows/real-engines.yml does):

    python tests/real/drive.py          all of it
    python tests/real/drive.py start    only how an Ollama comes up that was just installed
    python tests/real/drive.py rest     all but that
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

PORT = 18700
WINDOWS, MAC = sys.platform == "win32", sys.platform == "darwin"
SMALL = "smollm2:135m"  # 271 MB, answers within seconds on a processor
MEDIUM = "qwen3:0.6b"  # 523 MB, long enough to be cancelled half way
HUB = "hf.co/bartowski/SmolLM2-135M-Instruct-GGUF:Q4_K_M"  # 105 MB
BIG = "magnitude:hf:LiquidAI/LFM2.5-350M-GGUF/LFM2.5-350M-Q4_K_M.gguf"  # 229 MB
BIG_TOO = "magnitude:hf:LiquidAI/LFM2.5-350M-GGUF/LFM2.5-350M-F16.gguf"  # 711 MB
ITS_OWN = (
    "magnitude:hf:magnitudedev/Muse-Glimmer-1.5-30B-Magnitude/EQ2/Muse-Glimmer-1.5-30B-EQ2.gguf"
)
WORK = Path(os.environ.get("DRIVE_WORK") or tempfile.mkdtemp(prefix="cagentic-real-"))
SURPRISES: list[str] = []
BEGAN = time.monotonic()
# Nothing here may outlast the machine: a job that is cut off leaves no list of what was wrong.
LONGEST = float(os.environ.get("DRIVE_MINUTES") or 40) * 60


def serve(port: int) -> None:
    """The app without its window, as `desktop.py` runs it. "quit" on stdin is the tray's Quit."""
    import logging

    from cagentic import cli, config, magnitude

    magnitude.Engine.REST = 10.0  # it ends after some minutes without anything to do: sooner here
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    cfg = config.load()
    config.set_value(cfg, "gateway.port", port)
    config.set_value(cfg, "browser.port", port + 1)
    config.save(cfg)
    stop = threading.Event()

    def told() -> None:
        sys.stdin.readline()
        stop.set()

    def up(gateway) -> None:
        print("READY", gateway.port, gateway.token, flush=True)

    threading.Thread(target=told, daemon=True).start()
    options = cli.RuntimeOptions(
        mode="desktop", model=cfg.get("model"), cwd=Path.home(), on_gateway=up, stop_event=stop
    )
    sys.exit(cli._run_runtime(options))


def say(text: str) -> None:
    print(f"{time.monotonic() - BEGAN:7.1f}  {text}", flush=True)


def look(good: bool, text: str) -> bool:
    say(("ok    " if good else "LOOK  ") + text)
    if not good:
        SURPRISES.append(text)
    return good


class App:
    def __init__(self) -> None:
        self.token = ""
        self.process: subprocess.Popen | None = None
        self.log = WORK / "app.log"

    def start(self) -> None:
        began = time.monotonic()
        with self.log.open("ab") as log:
            self.process = subprocess.Popen(
                [sys.executable, "-u", str(Path(__file__).resolve()), "serve", str(PORT)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        assert self.process.stdout
        for line in self.process.stdout:
            if line.startswith("READY"):
                self.token = line.split()[2]
                break
        took = time.monotonic() - began
        # What it prints from here on isn't read, and a full pipe would hold it up.
        threading.Thread(target=self.process.stdout.read, daemon=True).start()
        look(bool(self.token) and took < 15, f"the app is there after {took:.1f} s")

    def quit(self) -> None:
        assert self.process and self.process.stdin
        began = time.monotonic()
        try:
            self.process.stdin.write("quit\n")
            self.process.stdin.flush()
            self.process.wait(60)
            took = time.monotonic() - began
            look(took < 12, f"the app quits in {took:.1f} s, exit code {self.process.returncode}")
        except (OSError, subprocess.TimeoutExpired) as exc:
            look(False, f"the app doesn't quit: {exc}")
            self.process.kill()

    def crash(self) -> None:
        assert self.process
        self.process.kill()
        self.process.wait(30)
        say("      the app was killed")

    def ask(self, path: str, body: dict | None = None, timeout: float = 120):
        """(status, answer, seconds) of a route, as the page asks it."""
        import requests

        began = time.monotonic()
        headers = {"X-Cagentic-Token": self.token}
        url = f"http://127.0.0.1:{PORT}{path}"
        try:
            if body is None:
                r = requests.get(url, headers=headers, timeout=timeout)
            else:
                r = requests.post(url, json=body, headers=headers, timeout=timeout)
            answer = r.json()
            status = r.status_code
        except (requests.RequestException, ValueError) as exc:
            status, answer = 0, {"error": f"{type(exc).__name__}: {exc}"}
        return status, answer, time.monotonic() - began

    def get(self, path: str, body: dict | None = None, within: float = 5.0) -> dict:
        """The answer of a route that should come *within* so many seconds."""
        status, answer, took = self.ask(path, body)
        said = "" if status == 200 else f" {json.dumps(answer)[:300]}"
        look(
            status == 200 and took < within, f"{path.split('?')[0]}: {status} in {took:.2f} s{said}"
        )
        return answer

    def chat(self, message: str, during=lambda kind, data: None, longest: float = 180) -> list:
        """Send a message; *during* hears of each event. Answers [(seconds, kind, data), …].

        Nobody sits here: a tool that asks is refused, and a reply that takes *longest* is stopped.
        """
        import requests

        began, seen = time.monotonic(), []
        stop = threading.Timer(longest, self.ask, ("/api/abort", {}))
        stop.daemon = True
        stop.start()
        try:
            r = requests.post(
                f"http://127.0.0.1:{PORT}/api/chat",
                json={"message": message},
                headers={"X-Cagentic-Token": self.token},
                stream=True,
                timeout=longest + 60,
            )
            if r.status_code != 200:
                return [(time.monotonic() - began, "refused", {"text": r.text[:300]})]
            for raw in r.iter_lines():
                line = raw.decode("utf-8", "replace")
                if not line.startswith("data:"):
                    continue
                event = json.loads(line[5:])
                kind, data = event["kind"], event.get("data") or {}
                seen.append((time.monotonic() - began, kind, data))
                during(kind, data)
                if kind in ("permission", "question"):
                    route = "/api/permission" if kind == "permission" else "/api/answer"
                    self.ask(route, {"id": data.get("id"), "answer": "no"})
        except (requests.RequestException, ValueError) as exc:
            seen.append(
                (time.monotonic() - began, "broke", {"text": f"{type(exc).__name__}: {exc}"})
            )
        stop.cancel()
        return seen

    def loaded(self) -> dict[str, dict]:
        return {row["name"]: row for row in self.ask("/api/models/loaded")[1].get("models", [])}

    def pull(self, model: str) -> dict:
        rows = self.ask("/api/models/pulls")[1].get("pulls", [])
        return next((row for row in rows if row["model"] == model), {})

    def follow(self, model: str, until=lambda row: False, timeout: float = 300) -> dict:
        """Watch a download until it is over, or *until* says that this is far enough."""
        end, last, rates = time.monotonic() + timeout, "", []
        while time.monotonic() < end:
            row = self.pull(model)
            if row.get("rate"):
                rates.append(row["rate"])
            state = f"{row.get('state')}: {row.get('status')}"
            if state != last:
                say(f"      {model.rpartition('/')[2]} is {state}")
                last = state
            if row.get("state") not in ("running", "queued") or until(row):
                row["fastest"] = max(rates, default=0)
                return row
            time.sleep(0.4)
        look(False, f"{model} is still not over after {timeout:.0f} s: {last}")
        return self.pull(model)


def wait(until, seconds: float) -> float | None:
    """How long it took until *until* held, or None."""
    began = time.monotonic()
    while time.monotonic() - began < seconds:
        if until():
            return time.monotonic() - began
        time.sleep(0.25)
    return None


# ------------------------------------------------------------------ the computer ----


def run(*command: str, timeout: float = 600, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(
        command, capture_output=True, text=True, errors="replace", timeout=timeout, **kw
    )


def processes(*names: str) -> list[str]:
    """The running programs with one of *names* in theirs."""
    if WINDOWS:
        listed = run(
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_Process | ForEach-Object"
            ' { "$($_.Name) $($_.ProcessId) < $($_.ParentProcessId): $($_.CommandLine)" }',
        ).stdout.splitlines()
        rows = [line for line in listed if line and "drive.py" not in line]
    else:
        listed = run("ps", "-axo", "comm=,args=").stdout.splitlines()
        rows = [line for line in listed if "drive.py" not in line]
    return [row[:160] for row in rows if any(name.lower() in row.lower() for name in names)]


def end_ollama() -> None:
    """As a crash would, the program in the tray and its helpers too."""
    if WINDOWS:
        for name in ("ollama app.exe", "ollama.exe"):
            run("taskkill", "/F", "/T", "/IM", name)
    elif MAC:
        run("pkill", "-9", "-x", "Ollama")
        run("pkill", "-9", "-x", "ollama")
    else:  # the lab, where other people's run beside it
        for told in Path("/proc").glob("[0-9]*/environ"):
            try:
                ours = f"DRIVE_WORK={WORK}".encode() in told.read_bytes().split(b"\0")
                if ours and "ollama" in os.readlink(told.with_name("exe")):
                    os.kill(int(told.parent.name), 9)
            except OSError:
                continue


def install_ollama() -> None:
    import requests

    base = "https://github.com/ollama/ollama/releases/latest/download/"
    if WINDOWS:
        target = WORK / "OllamaSetup.exe"
    elif MAC:
        target = WORK / "Ollama-darwin.zip"
    else:  # the lab: a program that lies there already
        (WORK / "bin").mkdir(exist_ok=True)
        (WORK / "bin" / "ollama").symlink_to(os.environ["DRIVE_OLLAMA"])
        return
    began = time.monotonic()
    with requests.get(base + target.name, stream=True, timeout=60) as r, target.open("wb") as out:
        r.raise_for_status()
        for piece in r.iter_content(1 << 20):
            out.write(piece)
    say(
        f"      {target.name}: {target.stat().st_size / 1e6:.0f} MB in {time.monotonic() - began:.0f} s"
    )
    if WINDOWS:
        done = run(str(target), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", timeout=900)
    else:
        done = run("ditto", "-x", "-k", str(target), "/Applications")
    say(f"      installed: exit code {done.returncode} {done.stderr[-200:]}")
    target.unlink()


def the_password_is_entered() -> None:
    """What Ollama's first start on a Mac wants it for: the command that others find it by."""
    if MAC:
        done = run("sudo", "-n", "ln", "-sf", server_program(), "/usr/local/bin/ollama")
        look(done.returncode == 0, f"Ollama has its command: {done.returncode} {done.stderr}")


def server_program() -> str:
    """Ollama's server without its app."""
    if WINDOWS:
        return str(Path(os.environ["LOCALAPPDATA"]) / "Programs" / "Ollama" / "ollama.exe")
    if MAC:
        return "/Applications/Ollama.app/Contents/Resources/ollama"
    return str(WORK / "bin" / "ollama")


def ollama_answers() -> bool:
    import requests

    try:
        return requests.get("http://127.0.0.1:11434/api/version", timeout=2).ok
    except requests.RequestException:
        return False


def have_ollama() -> None:
    """Make sure of a server for the steps that aren't about how it starts."""
    if ollama_answers():
        return
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with (WORK / "ollama.log").open("ab") as log:
        subprocess.Popen(
            [server_program(), "serve"],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            creationflags=flags,
        )
    look(wait(ollama_answers, 60) is not None, "the drive's own `ollama serve` answers")


def what_ollama_says() -> None:
    """What it has written down, and which of its programs run."""
    for program in processes("ollama"):
        say(f"      runs: {program}")
    folder = (
        Path(os.environ["LOCALAPPDATA"]) / "Ollama" if WINDOWS else Path.home() / ".ollama" / "logs"
    )
    try:
        told = sorted(folder.iterdir())
    except OSError as exc:
        say(f"      {folder}: {exc}")
        return
    say(f"      in {folder}: {[(p.name, p.stat().st_size) for p in told]}")
    for path in told:
        if path.suffix in (".log", ".pid"):
            text = path.read_text("utf-8", "replace")[-6000:]
            print(f"--- {path.name} ---\n{text}\n---", flush=True)


def models_folder() -> Path:
    return Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models")


def files(folder: Path) -> dict[str, int]:
    found = {}
    for path in folder.rglob("*"):
        try:
            if path.is_file() and not path.is_symlink():
                found[path.relative_to(folder).as_posix()] = path.stat().st_size
        except OSError:
            continue
    return found


def left_behind(folder: Path, before: dict[str, int], seconds: float, what: str) -> None:
    """*what* must leave no file that wasn't there *before*."""

    def more() -> dict[str, int]:
        return {k: v for k, v in files(folder).items() if k not in before and v > 1024}

    took = wait(lambda: not more(), seconds)
    rest = more()
    look(
        took is not None,
        f"{what} leaves nothing behind"
        + (f", {took:.1f} s later" if took is not None else f": {json.dumps(rest)[:700]}"),
    )


def ending(seen: list) -> str:
    """How a reply went, in a line."""
    first = next((f"{t:.1f} s" for t, kind, _ in seen if kind in ("delta", "thinking")), "never")
    kinds: list[str] = []
    for _, kind, data in seen:
        name = kind + (f":{data.get('state')}" if kind == "model" else "")
        if not kinds or kinds[-1] != name:
            kinds.append(name)
    bad = next((d.get("text") for _, kind, d in seen if kind in ("error", "refused", "broke")), "")
    over = f"{seen[-1][0]:.1f} s" if seen else "nothing"
    last = "".join(d.get("text") or "" for _, kind, d in seen if kind == "delta")[-60:]
    return f"first word after {first}, over after {over}, {' '.join(kinds)[:300]}, …{last!r}" + (
        f' · "{bad}"' if bad else ""
    )


# --------------------------------------------------------------------- the steps ----


def without_ollama(app: App) -> None:
    """A new computer: every page opens at once, and says what is missing."""
    loaded = app.get("/api/models/loaded", within=3)
    look(
        loaded.get("ollama") == "stopped",
        f"Ollama is {loaded.get('ollama')}: {loaded.get('problem')}",
    )
    for path in (
        "bootstrap",
        "settings",
        "tuning",
        "context",
        "models/installed",
        "models/catalog",
    ):
        app.get(f"/api/{path}", within=4)
    picks = app.get("/api/models/recommended", within=15)
    say(f"      computer: {json.dumps(picks.get('hardware'))[:500]}")
    say(f"      picks: {[p.get('id') for p in picks.get('picks', [])]}")
    found = app.get("/api/models/hf/search?q=smollm2", within=10)
    say(f"      search: {[r.get('id') for r in found.get('results', found.get('models', []))][:4]}")
    status, answer, took = app.ask("/api/ollama/start", {})
    look(
        "installed" in str(answer.get("error")) and took < 6,
        f"start: {status} {answer} in {took:.1f} s",
    )
    app.ask("/api/models/pull", {"model": SMALL})
    # It waits, says for what, and goes on by itself once Ollama is there.
    row = app.follow(SMALL, lambda row: bool(row.get("problem")), timeout=30)
    look(
        row.get("state") == "running" and "installed" in str(row.get("problem")),
        f"a download without Ollama: {json.dumps(row)[:600]}",
    )


def a_fresh_ollama(app: App) -> None:
    """Straight after its installer, which starts it too. Nobody has ever opened it."""
    if MAC:  # it is only copied there, and waits for a password at its first start
        status, answer, took = app.ask("/api/ollama/start", {}, timeout=150)
        look("password" in str(answer.get("error")), f"the first start: {status} {answer}")
        the_password_is_entered()
    else:
        came = wait(ollama_answers, 45)
        look(came is not None, f"the installer brings a server by itself, after {came} s")
    what_ollama_says()
    end_ollama()
    look(wait(lambda: not ollama_answers(), 15) is not None, "it can be ended")
    status, answer, took = app.ask("/api/ollama/start", {}, timeout=150)
    good = look(status == 200 and took < 40, f"Ollama starts: {status} {answer} in {took:.1f} s")
    what_ollama_says()
    if good:
        end_ollama()
        time.sleep(2)
        status, answer, took = app.ask("/api/ollama/start", {}, timeout=150)
        look(status == 200 and took < 40, f"and again: {status} {answer} in {took:.1f} s")
        smaller_context_memory(app)
        return
    end_ollama()
    have_ollama()


def smaller_context_memory(app: App) -> None:
    """Settings > Tuning restarts Ollama with it, and it is there without us the next time, too."""
    for kind in ("q8_0", ""):
        status, answer, took = app.ask("/api/ollama/context-memory", {"kind": kind}, timeout=150)
        told = (answer.get("context_memory") or {}).get("kind")
        look(
            status == 200 and told == kind and not answer.get("problem"),
            f"context memory {kind or 'full'}: {status} {told!r} {answer.get('error')} "
            f"{answer.get('problem')} in {took:.1f} s",
        )
        look(ollama_answers(), "and Ollama answers")
        log = (
            Path(os.environ["LOCALAPPDATA"]) / "Ollama" / "server.log"
            if WINDOWS
            else Path.home() / ".ollama" / "logs" / "server.log"
        )
        starts = [x for x in log.read_text("utf-8", "replace").splitlines() if "server config" in x]
        got = re.findall(r"OLLAMA_(?:KV_CACHE_TYPE|FLASH_ATTENTION):[^ ]*", "".join(starts[-1:]))
        look(f"OLLAMA_KV_CACHE_TYPE:{kind}" in got, f"Ollama says it started with {got}")
        if MAC:
            agents = (Path.home() / "Library" / "LaunchAgents").glob("com.cagentic.ollama-*")
            look(bool(list(agents)) == bool(kind), "a Mac is told again at each sign-in, or not")


def first_model(app: App) -> None:
    app.get("/api/models/loaded", within=3)
    app.ask("/api/models/pull", {"model": SMALL})
    row = app.follow(SMALL)
    look(row.get("state") == "done", f"{SMALL}: {row.get('state')} {row.get('error')}")
    say(f"      at up to {row.get('fastest', 0) / 1e6:.0f} MB/s")
    chosen = wait(lambda: SMALL in str(app.ask("/api/settings")[1].get("model")), 10)
    look(
        chosen is not None,
        f"the first model is chosen by itself: {app.ask('/api/settings')[1].get('model')}",
    )
    rows = app.get("/api/models/installed").get("models", [])
    say(f"      installed: {[(m.get('name'), m.get('size')) for m in rows]}")


def in_and_out(app: App) -> None:
    app.ask("/api/models/unload", {"all": True})
    wait(lambda: not app.loaded(), 30)
    app.get("/api/models/load", {"model": SMALL}, within=1)
    took = wait(lambda: app.loaded().get(SMALL, {}).get("state") == "loaded", 120)
    look(took is not None, f"loaded after {took} s: {json.dumps(app.loaded())[:400]}")
    app.get("/api/models/unload", {"model": SMALL}, within=1)
    took = wait(lambda: SMALL not in app.loaded(), 30)
    look(took is not None and took < 10, f"unloaded after {took} s")
    seen = app.chat("Say hello in one word.")
    look(any(k == "delta" for _, k, _ in seen), f"a message loads it: {ending(seen)}")
    seen = app.chat("And goodbye.")
    look(any(k == "delta" for _, k, _ in seen), f"the next message: {ending(seen)}")


def stopping(app: App) -> None:
    app.ask("/api/models/unload", {"all": True})
    wait(lambda: not app.loaded(), 30)
    pressed: list[float] = []

    def on(when: str):
        def during(kind: str, data: dict) -> None:
            now = (
                kind == "model" and data.get("state") == "loading"
                if when == "load"
                else kind == "delta"
            )
            if now and not pressed:
                pressed.append(time.monotonic())
                threading.Thread(target=app.ask, args=("/api/abort", {})).start()

        return during

    for when in ("load", "words"):
        pressed.clear()
        seen = app.chat(
            "Write a long story about a lighthouse, at least five hundred words.", on(when)
        )
        after = time.monotonic() - pressed[0] if pressed else None
        look(
            after is not None and after < 3,
            f"Stop during the {when}: over after {after} s, {ending(seen)}",
        )
    app.ask("/api/chats/new", {})


def ollama_dies(app: App) -> None:
    killed: list[float] = []

    def during(kind: str, _data: dict) -> None:
        if kind == "delta" and not killed:
            killed.append(time.monotonic())
            threading.Thread(target=end_ollama).start()

    seen = app.chat("Write a long story about a lighthouse, at least five hundred words.", during)
    after = time.monotonic() - killed[0] if killed else None
    look(
        after is not None and after < 15,
        f"Ollama killed in a reply: over after {after} s, {ending(seen)}",
    )
    loaded = app.get("/api/models/loaded", within=4)
    say(
        f"      the page is told: {loaded.get('ollama')}, {loaded.get('problem')}, {loaded.get('models')}"
    )
    status, answer, took = app.ask("/api/ollama/start", {}, timeout=150)
    if not look(status == 200, f"started again: {status} {answer} in {took:.1f} s"):
        what_ollama_says()
        have_ollama()
    seen = app.chat("Say hello in one word.")
    look(any(k == "delta" for _, k, _ in seen), f"and it answers: {ending(seen)}")
    end_ollama()
    app.get("/api/models/load", {"model": SMALL}, within=1)
    took = wait(lambda: app.loaded().get(SMALL, {}).get("state") in ("loaded", "error"), 120)
    look(
        app.loaded().get(SMALL, {}).get("state") == "loaded",
        f"Load starts Ollama by itself, {took} s: {json.dumps(app.loaded())[:300]}",
    )
    have_ollama()


def half_a_model(app: App) -> None:
    """Mete's rule: a stopped download must not leave the half model on the computer."""
    folder = models_folder()
    before = files(folder)

    def third(row: dict) -> bool:
        return row.get("total", 0) > 0 and row["completed"] > row["total"] * 0.3

    app.ask("/api/models/pull", {"model": MEDIUM})
    row = app.follow(MEDIUM, third)
    say(f"      {row.get('completed')} of {row.get('total')}, {row.get('rate')}, {row.get('eta')}")
    app.get("/api/models/pull/cancel", {"model": MEDIUM}, within=1)
    left_behind(folder, before, 60, "a cancelled download")
    say(f"      its row: {app.pull(MEDIUM)}")

    app.ask("/api/models/pull", {"model": MEDIUM})
    app.follow(MEDIUM, third)
    app.quit()
    left_behind(folder, before, 60, "quitting in a download")
    app.start()
    rows = app.ask("/api/models/pulls")[1].get("pulls")
    look(
        bool(rows) and rows[0].get("interrupted"), f"the next start tells: {json.dumps(rows)[:500]}"
    )

    app.ask("/api/models/pull", {"model": MEDIUM})
    app.follow(MEDIUM, third)
    app.crash()
    time.sleep(3)
    say(f"      after a crash: {len(files(folder)) - len(before)} more files")
    app.start()
    left_behind(folder, before, 90, "the start after a crash in a download")

    app.ask("/api/models/pull", {"model": MEDIUM})
    app.follow(MEDIUM, third)
    end_ollama()
    row = app.follow(MEDIUM)
    look(
        row.get("state") == "done",
        f"Ollama killed in a download: {row.get('state')} {row.get('error')}",
    )


def deleting(app: App) -> None:
    folder = models_folder()
    app.ask("/api/models/pull", {"model": HUB})
    row = app.follow(HUB)
    look(
        row.get("state") == "done",
        f"a file from Hugging Face: {row.get('state')} {row.get('error')}",
    )
    with_it = files(folder)
    app.ask("/api/model", {"model": HUB})
    app.ask("/api/models/load", {"model": HUB})
    wait(lambda: app.loaded().get(HUB, {}).get("state") == "loaded", 60)
    status, answer, took = app.ask("/api/models/delete", {"model": HUB})
    look(
        status == 200 and took < 10,
        f"deleted while loaded: {status} in {took:.1f} s {answer.get('error')}",
    )
    gone = sum(with_it.values()) - sum(files(folder).values())
    look(gone > 90e6, f"which frees {gone / 1e6:.0f} MB")
    say(f"      chosen now: {answer.get('settings', {}).get('model')}")
    app.ask("/api/model", {"model": SMALL})

    refused: list = []

    def during(kind: str, _data: dict) -> None:
        if kind == "delta" and not refused:
            refused.append(app.ask("/api/models/delete", {"model": SMALL}))
            app.ask("/api/abort", {})

    app.chat("Write a long story about a lighthouse, at least five hundred words.", during)
    look(bool(refused) and refused[0][0] == 409, f"deleting the model that writes: {refused[:1]}")


def two_names(app: App) -> None:
    """What `ollama cp` made is the same file, which Ollama has in memory once."""
    import requests

    folder, copy = models_folder(), "my-copy:latest"
    ollama = "http://127.0.0.1:11434/api/copy"
    made = requests.post(ollama, json={"source": SMALL, "destination": copy}, timeout=30)
    app.ask("/api/models/load", {"model": SMALL})
    wait(lambda: app.loaded().get(SMALL, {}).get("state") == "loaded", 60)
    app.ask("/api/model", {"model": copy})
    seen = app.chat("Say hello in one word.")
    held = app.loaded()
    look(any(k == "delta" for _, k, _ in seen), f"{made.status_code}, it answers: {ending(seen)}")
    look(len(held) == 1 and copy in json.dumps(held), f"and is in memory once: {held}")
    before = files(folder)
    status, answer, took = app.ask("/api/models/delete", {"model": copy})
    look(
        status == 200 and SMALL in str(answer.get("settings", {}).get("model")),
        f"one name deleted: {status} in {took:.1f} s, {answer.get('error')}, goes on with"
        f" {answer.get('settings', {}).get('model')}",
    )
    freed = sum(before.values()) - sum(files(folder).values())
    look(freed < 1e6, f"which frees {freed / 1e6:.1f} MB")
    seen = app.chat("And goodbye.")
    look(any(k == "delta" for _, k, _ in seen), f"the other name still answers: {ending(seen)}")


def ollama_says(lines: int = 40) -> str:
    """The end of Ollama's own log."""
    log = WORK / "ollama.log"
    if WINDOWS:
        log = Path(os.environ.get("LOCALAPPDATA", "")) / "Ollama" / "server.log"
    elif MAC:
        log = Path.home() / ".ollama" / "logs" / "server.log"
    try:
        return "\n".join(log.read_text("utf-8", "replace").splitlines()[-lines:])
    except OSError as exc:
        return f"no log: {exc}"


def the_terminal(app: App) -> None:
    for args in (["--doctor", "--json"], ["-p", "Say hello in one word.", "--json"]):
        began = time.monotonic()
        try:
            done = run(sys.executable, "-m", "cagentic", *args, timeout=150)
        except subprocess.TimeoutExpired as exc:
            # The tiny model writes "Hello, Hello, …" without end about once in 500 answers.
            look(False, f"cagentic {' '.join(args)} goes on: {exc.stdout!r} {exc.stderr!r}")
            say(ollama_says())
            continue
        try:
            json.loads(done.stdout)
            fine = True
        except ValueError:
            fine = False
        look(
            fine,
            f"cagentic {' '.join(args)}: exit code {done.returncode} in {time.monotonic() - began:.1f} s"
            f" {done.stdout[-300:]!r} {done.stderr[-300:]!r}",
        )


def the_second_engine(app: App) -> None:
    from cagentic import magnitude

    home = Path.home() / ".magnitude"
    status, answer, _ = app.ask("/api/models/pull", {"model": BIG})
    look(
        answer.get("needs_setup") is True, f"Magnitude is asked for first: {status} {list(answer)}"
    )
    app.ask("/api/models/pull", {"model": BIG, "setup": True})
    began = time.monotonic()
    row = app.follow(BIG, timeout=900)  # it measures a new computer first
    look(
        row.get("state") == "done",
        f"installed and downloaded in {time.monotonic() - began:.0f} s: {row}",
    )
    say(f"      program: {magnitude.executable()}, {processes('magnitude')}")
    if row.get("state") != "done":
        return
    began = time.monotonic()
    app.get("/api/models/load", {"model": BIG}, within=1)
    app.ask("/api/model", {"model": BIG})
    wait(lambda: app.loaded().get(BIG, {}).get("state") in ("loaded", "error"), 300)
    held = app.loaded()
    look(
        held.get(BIG, {}).get("state") == "loaded",
        f"in memory after {time.monotonic() - began:.0f} s: {held}",
    )
    look(held.get(SMALL, {}).get("state") != "loaded", "and Ollama's model made room")
    seen = app.chat("Say hello in one word.")
    look(any(k == "delta" for _, k, _ in seen), f"it answers: {ending(seen)}")
    app.ask("/api/model", {"model": SMALL})
    seen = app.chat("Say hello in one word.")
    look(any(k == "delta" for _, k, _ in seen), f"back to Ollama: {ending(seen)}")
    look(BIG not in app.loaded(), f"and Magnitude's model made room: {list(app.loaded())}")
    ended = wait(lambda: not processes("magnitude"), 60)
    look(ended is not None, f"with nothing to do it ends: {ended} s, {processes('magnitude')}")

    before = files(home / "models")
    app.ask("/api/models/pull", {"model": BIG_TOO})
    app.follow(
        BIG_TOO, lambda row: row.get("total", 0) > 0 and row["completed"] > row["total"] * 0.3
    )
    app.get("/api/models/pull/cancel", {"model": BIG_TOO}, within=1)
    left_behind(home / "models", before, 60, "a cancelled download of Magnitude's")
    app.ask("/api/models/load", {"model": BIG})
    wait(lambda: app.loaded().get(BIG, {}).get("state") in ("loaded", "error"), 120)
    status, answer, took = app.ask("/api/models/delete", {"model": BIG})
    freed = sum(before.values()) - sum(files(home / "models").values())
    look(
        status == 200 and freed > 200e6,
        f"deleted: {status} in {took:.1f} s, {freed / 1e6:.0f} MB, {answer.get('error')}",
    )


def an_older_second_engine(app: App) -> None:
    """Somebody has the Magnitude that Cagentic 0.7.1 installed. A file in its own format needs the
    newer one, and Windows can't replace a program that is running."""
    from cagentic import magnitude

    wait(lambda: not processes("magnitude"), 60)
    newest, magnitude.TESTED_VERSION = magnitude.TESTED_VERSION, "0.3.51"
    try:
        magnitude.engine._awaited.append(lambda: True)
        magnitude.engine._install()
    finally:
        magnitude.TESTED_VERSION = newest
        magnitude.engine._awaited.clear()
    look(magnitude.outdated(), "an older Magnitude is installed")
    app.ask("/api/models/load", {"model": BIG})  # with a model in memory, so its files are in use
    wait(lambda: app.loaded().get(BIG, {}).get("state") in ("loaded", "error"), 300)
    look(bool(processes("magnitude")), f"and runs: {processes('magnitude')}")
    _, answer, _ = app.ask("/api/models/pull", {"model": ITS_OWN})
    look(answer.get("update") is True, f"its own format asks for an update: {list(answer)}")
    began = time.monotonic()
    app.ask("/api/models/pull", {"model": ITS_OWN, "setup": True})
    # 9 GB, so only until it comes. A computer that is too small for it is told so instead.
    row = app.follow(ITS_OWN, lambda row: row.get("completed", 0) > 0, timeout=900)
    look(not magnitude.outdated(), f"updated in {time.monotonic() - began:.0f} s: {row}")
    app.ask("/api/models/pull/cancel", {"model": ITS_OWN})
    refused = "doesn't support" in str(row) or "updating it" in str(row)
    look(not refused, f"and the newer one takes the format: {row.get('state')} {row.get('error')}")


def the_end(app: App) -> None:
    app.ask("/api/model", {"model": SMALL})
    app.chat("Say hello in one word.")
    app.quit()
    look(not processes("magnitude"), f"no Magnitude is left: {processes('magnitude')}")
    try:
        import requests

        inside = requests.get("http://127.0.0.1:11434/api/ps", timeout=5).json().get("models")
    except (OSError, ValueError):
        inside = []
    look(not inside, f"nothing of ours stays in memory: {inside}")


def main(part: str = "") -> None:
    os.environ["DRIVE_WORK"] = str(WORK)
    os.environ["XDG_CONFIG_HOME"] = str(WORK / "config")
    os.environ["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    if not (WINDOWS or MAC):
        os.environ["PATH"] = f"{WORK / 'bin'}{os.pathsep}{os.environ['PATH']}"
    say(f"{sys.platform}, Python {sys.version.split()[0]}, working in {WORK}")
    app = App()
    app.start()

    def step(what) -> None:
        print(f"\n== {what.__name__.replace('_', ' ')} ==", flush=True)
        if time.monotonic() - BEGAN > LONGEST:
            look(False, f"no time left for {what.__name__}")
            return
        try:
            what(app)
        except Exception:
            look(False, f"{what.__name__} broke off:\n{traceback.format_exc()}")

    def the_rest() -> None:
        time.sleep(5)
        end_ollama()  # the installer's
        the_password_is_entered()
        have_ollama()
        steps = (first_model, in_and_out, stopping, ollama_dies, half_a_model, deleting, two_names)
        for what in (*steps, the_terminal, the_second_engine, an_older_second_engine, the_end):
            step(what)

    def results() -> None:
        print(f"\n{len(SURPRISES)} to look at:", *(f"- {s}" for s in SURPRISES), sep="\n")
        print("\n--- app.log ---")
        print(app.log.read_text("utf-8", "replace")[-30000:], flush=True)

    def too_long() -> None:
        look(False, f"not over after {LONGEST / 60 + 5:.0f} minutes, so it ends here")
        results()
        os._exit(1)

    last_call = threading.Timer(LONGEST + 300, too_long)
    last_call.daemon = True
    last_call.start()
    if part != "start":
        step(without_ollama)
    install_ollama()
    if part != "rest":
        step(a_fresh_ollama)
    if part != "start":
        the_rest()
    results()


if __name__ == "__main__":
    if sys.argv[1:2] == ["serve"]:
        serve(int(sys.argv[2]))
    else:
        for stream in (sys.stdout, sys.stderr):
            stream.reconfigure(encoding="utf-8", errors="replace")
        main(*sys.argv[1:2])
