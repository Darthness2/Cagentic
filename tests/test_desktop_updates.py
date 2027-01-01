"""The desktop app's auto-updates: what it will and won't install.

The trust rules are the point — an unsigned installer is only safe to run because the app
refuses anything the release key didn't sign — so most of these defend a refusal.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from cagentic import __version__, desktop, desktop_background, ed25519, hang_up, updater

ROOT = Path(__file__).resolve().parents[1]
SECRET = bytes(range(32))
KEY = ed25519.public_key(SECRET)
REAL_PLATFORM_KEY = updater.platform_key


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv(updater.FAKE_ENV, raising=False)
    monkeypatch.setattr(updater, "can_install", lambda: True)
    # Every test reads the Windows entry unless it says otherwise, whichever OS runs the suite
    # (CI runs it on macOS too, where the real platform_key() would pick a Mac entry).
    monkeypatch.setattr(updater, "platform_key", lambda *a, **k: "windows")
    return tmp_path


def signed(version="9.0.0", payload=b"installer bytes", url=None, secret=SECRET) -> dict:
    url = url or f"{updater.RELEASE_DOWNLOAD_PREFIX}v{version}/Cagentic-Setup-{version}.exe"
    sha = hashlib.sha256(payload).hexdigest()
    sig = ed25519.sign(secret, updater.signed_message(version, url, sha, len(payload)))
    return {
        "version": version,
        "notes": "Faster.",
        "windows": {"url": url, "sha256": sha, "size": len(payload)},
        "signature": base64.b64encode(sig).decode(),
    }


# ---------------------------------------------------------------- signatures ---------------


def test_ed25519_matches_rfc_8032_test_vector_1():
    secret = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    public = bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
    signature = bytes.fromhex(
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e3970"
        "1cf9b46bd25bf5f0595bbe24655141438e7a100b"
    )
    assert ed25519.public_key(secret) == public
    assert ed25519.sign(secret, b"") == signature
    assert ed25519.verify(public, b"", signature)
    assert not ed25519.verify(public, b"x", signature)
    assert not ed25519.verify(public, b"", b"\0" * 64)


def test_a_signed_manifest_is_accepted():
    update = updater.parse_manifest(signed(), KEY)
    assert update.version == "9.0.0" and update.notes == "Faster."
    assert update.release_page.endswith("/releases/tag/v9.0.0")


@pytest.mark.parametrize(
    "tamper",
    [
        lambda m: m.update(version="9.0.1"),
        lambda m: m["windows"].update(size=m["windows"]["size"] + 1),
        lambda m: m["windows"].update(sha256="0" * 64),
        lambda m: m["windows"].update(url=m["windows"]["url"].replace("Setup", "Evil")),
    ],
)
def test_any_change_to_a_signed_field_is_rejected(tamper):
    manifest = signed()
    tamper(manifest)
    with pytest.raises(updater.UpdateError, match="isn't signed by Cagentic"):
        updater.parse_manifest(manifest, KEY)


def test_a_manifest_signed_with_another_key_is_rejected():
    with pytest.raises(updater.UpdateError, match="isn't signed by Cagentic"):
        updater.parse_manifest(signed(secret=b"\x01" * 32), KEY)


def test_even_a_signed_manifest_cannot_point_outside_the_projects_releases():
    manifest = signed(url="https://example.com/Cagentic-Setup.exe")
    with pytest.raises(updater.UpdateError, match="somewhere other"):
        updater.parse_manifest(manifest, KEY)


def test_a_build_without_a_key_verifies_nothing():
    with pytest.raises(updater.UpdateError, match="can't tell a real update"):
        updater.parse_manifest(signed(), None)


def test_malformed_manifests_are_errors_not_crashes():
    for bad in ({}, {"version": "1", "windows": "x", "signature": "!"}, {"windows": {}}):
        with pytest.raises(updater.UpdateError):
            updater.parse_manifest(bad, KEY)


def test_versions_compare_numerically():
    assert updater.is_newer("0.10.0", "0.9.9")
    assert updater.is_newer("v1.0", "0.9")
    assert not updater.is_newer("0.1.0", "0.1.0")
    assert not updater.is_newer("garbage", "0.1.0")


# ---------------------------------------------------------------- checking -----------------


class FakeResponse:
    def __init__(self, status=200, data=None, body=b""):
        self.status_code = status
        self._data = data
        self._body = body

    def json(self):
        if self._data is None:
            raise ValueError("no json")
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests

            raise requests.HTTPError(str(self.status_code))

    def iter_content(self, chunk_size):
        for i in range(0, len(self._body), 4):
            yield self._body[i : i + 4]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_check_offers_only_a_newer_verified_release(monkeypatch):
    monkeypatch.setattr(hang_up, "get", lambda *a, **k: FakeResponse(data=signed("9.0.0")))
    assert updater.check(key=KEY).version == "9.0.0"
    monkeypatch.setattr(hang_up, "get", lambda *a, **k: FakeResponse(data=signed(__version__)))
    assert updater.check(key=KEY) is None


def test_no_release_yet_is_not_an_error(monkeypatch):
    monkeypatch.setattr(hang_up, "get", lambda *a, **k: FakeResponse(status=404))
    assert updater.check(key=KEY) is None


def test_offline_is_an_update_error(monkeypatch):
    import requests

    def offline(*a, **k):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(hang_up, "get", offline)
    with pytest.raises(updater.UpdateError, match="GitHub can't be reached"):
        updater.check(key=KEY)


# ---------------------------------------------------------------- downloading --------------


def test_a_download_that_matches_the_signature_is_kept(monkeypatch, tmp_path):
    payload = b"the real installer"
    monkeypatch.setattr(updater.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(hang_up, "get", lambda *a, **k: FakeResponse(body=payload))
    seen: list[tuple[int, int]] = []
    path = updater.download(
        updater.parse_manifest(signed(payload=payload), KEY), lambda d, t: seen.append((d, t))
    )
    assert path.read_bytes() == payload
    assert seen[-1] == (len(payload), len(payload))


def test_a_swapped_installer_is_deleted_never_run(monkeypatch, tmp_path):
    monkeypatch.setattr(updater.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(hang_up, "get", lambda *a, **k: FakeResponse(body=b"evil installer!"))
    update = updater.parse_manifest(signed(payload=b"real installer!"), KEY)
    with pytest.raises(updater.UpdateError, match="deleted"):
        updater.download(update, lambda d, t: None)
    assert list((tmp_path / "cagentic-update").iterdir()) == []


def test_an_update_that_was_put_off_is_not_downloaded_again(monkeypatch, tmp_path):
    payload = b"the real installer"
    update = updater.parse_manifest(signed(payload=payload), KEY)
    monkeypatch.setattr(updater.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(hang_up, "get", lambda *a, **k: FakeResponse(body=payload))
    folder = tmp_path / "cagentic-update"
    folder.mkdir()
    (folder / "Cagentic-0.1.0-Setup.exe").write_bytes(b"what an earlier update left")
    path = updater.download(update, lambda d, t: None)
    assert list(folder.iterdir()) == [path]
    monkeypatch.setattr(hang_up, "get", lambda *a, **k: pytest.fail("downloaded again"))
    assert updater.download(update, lambda d, t: None) == path
    # Only what is still exactly the signed file is taken as it is.
    path.write_bytes(b"the evil installer")
    monkeypatch.setattr(hang_up, "get", lambda *a, **k: FakeResponse(body=payload))
    assert updater.download(update, lambda d, t: None).read_bytes() == payload


def test_what_goes_wrong_with_a_download_is_said_and_leaves_nothing(monkeypatch, tmp_path):
    import errno

    import requests

    update = updater.parse_manifest(signed(payload=b"the real installer"), KEY)
    monkeypatch.setattr(updater.tempfile, "gettempdir", lambda: str(tmp_path))

    class Breaks(FakeResponse):
        def __init__(self, error):
            super().__init__(body=b"the real installer")
            self.error = error

        def iter_content(self, chunk_size):
            yield b"the real"
            raise self.error

    full = OSError(errno.ENOSPC, "No space left on device")
    for error, said in ((requests.ConnectionError("reset"), "broke off"), (full, "enough room")):
        monkeypatch.setattr(hang_up, "get", lambda *a, error=error, **k: Breaks(error))
        with pytest.raises(updater.UpdateError, match=said):
            updater.download(update, lambda d, t: None)
        assert list((tmp_path / "cagentic-update").iterdir()) == []
    cancelled = threading.Event()
    cancelled.set()
    monkeypatch.setattr(hang_up, "get", lambda *a, **k: FakeResponse(body=b"the real installer"))
    with pytest.raises(updater.Cancelled):
        updater.download(update, lambda d, t: None, cancelled)
    assert list((tmp_path / "cagentic-update").iterdir()) == []


def test_a_download_larger_than_signed_stops_early(monkeypatch, tmp_path):
    monkeypatch.setattr(updater.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(hang_up, "get", lambda *a, **k: FakeResponse(body=b"x" * 64))
    update = updater.parse_manifest(signed(payload=b"x" * 8), KEY)
    with pytest.raises(updater.UpdateError, match="deleted"):
        updater.download(update, lambda d, t: None)
    assert list((tmp_path / "cagentic-update").iterdir()) == []


# ---------------------------------------------------------------- the update card ----------


def manager(checker):
    states: list[dict] = []
    restarted = threading.Event()
    mgr = updater.UpdateManager(states.append, restarted.set, checker=checker)
    return mgr, states, restarted


def failing():
    raise updater.UpdateError("GitHub can't be reached.")


def test_a_background_check_that_fails_stays_silent():
    mgr, states, _ = manager(failing)
    assert mgr.check_now(quiet=True) is False
    assert not states
    # And it doesn't take back what an earlier one found.
    mgr._checker = lambda: updater.parse_manifest(signed("9.0.0"), KEY)
    mgr.check_now(quiet=True)
    mgr._checker = failing
    mgr.check_now(quiet=True)
    assert mgr.state["step"] == "available"


def test_a_manual_check_shows_why_it_failed():
    mgr, states, _ = manager(failing)
    mgr.check_now()
    assert [s["step"] for s in states] == ["checking", "error"]
    assert "GitHub" in states[-1]["message"]


def test_a_manual_check_says_up_to_date():
    mgr, states, _ = manager(lambda: None)
    mgr.check_now()
    assert states[-1]["step"] == "current"


def test_later_holds_until_the_next_version_or_a_manual_check():
    offered = [updater.parse_manifest(signed("9.0.0"), KEY)]
    mgr, states, _ = manager(lambda: offered[0])

    def card() -> bool:
        return states[-1]["step"] == "available" and not states[-1]["later"]

    mgr.check_now(quiet=True)
    assert card() and states[-1]["version"] == "9.0.0"
    mgr.dismiss()
    mgr.check_now(quiet=True)
    assert not card()
    assert states[-1]["version"] == "9.0.0", "Settings go on offering it"
    mgr.check_now()
    assert card()
    mgr.dismiss()
    offered[0] = updater.parse_manifest(signed("9.1.0"), KEY)
    mgr.check_now(quiet=True)
    assert card() and states[-1]["version"] == "9.1.0"


def test_later_holds_for_some_days_and_through_a_restart(monkeypatch):
    """It was forgotten with every start of the app, and never ran out while it was open."""
    update = updater.parse_manifest(signed("9.0.0"), KEY)
    now = [1_000_000.0]
    monkeypatch.setattr(updater.time, "time", lambda: now[0])
    kept: list[dict] = []
    first = updater.UpdateManager(
        lambda s: None, lambda: None, checker=lambda: update, on_later=kept.append
    )
    first.check_now(quiet=True)
    first.dismiss()

    def shown(later: object) -> bool:
        states: list[dict] = []
        mgr = updater.UpdateManager(
            states.append, lambda: None, checker=lambda: update, later=later
        )
        mgr.check_now(quiet=True)
        return not states[-1]["later"]

    assert not shown(kept[0])
    now[0] += updater.LATER_SECONDS + 1
    assert shown(kept[0])
    now[0] = 0.0  # a clock set back must not make it "never"
    assert shown(kept[0])
    for damaged in ("soon", {}, {"version": "9.0.0"}, {"version": "9.0.0", "until": "x"}):
        assert shown(damaged)


def test_a_click_during_the_background_check_gets_an_answer():
    """20 seconds after the start: "Check for updates" was looked over, and nothing happened."""
    entered, answer = threading.Event(), threading.Event()

    def slow():
        entered.set()
        assert answer.wait(5)
        return None

    mgr, states, _ = manager(slow)
    threading.Thread(target=mgr.check_now, kwargs={"quiet": True}, daemon=True).start()
    assert entered.wait(5)
    mgr.check_now()
    assert states[-1]["step"] == "checking"
    answer.set()
    until(lambda: states[-1]["step"] == "current")


def test_checks_go_by_the_clock_and_come_again_soon_after_a_failed_one(monkeypatch):
    """At sign-in there is no internet yet, and the next check was six hours away; and Windows
    doesn't count the time it sleeps, so on a laptop six hours were days."""
    now = [1_000_000.0]
    monkeypatch.setattr(updater.time, "time", lambda: now[0])
    monkeypatch.setattr(updater, "tidy_downloads", lambda: None)
    works = [False]
    checks: list[float] = []

    def checker():
        checks.append(now[0])
        if not works[0]:
            failing()

    mgr, _, _ = manager(checker)
    looks: list[float] = []
    monkeypatch.setattr(mgr._stop, "wait", lambda seconds: looked(seconds))

    def looked(seconds: float) -> bool:
        looks.append(now[0])
        now[0] += 3600 if works[0] else 60  # the computer sleeps for most of an hour
        works[0] = works[0] or len(checks) == 2
        return len(checks) == 4

    mgr.start()
    until(lambda: len(checks) == 4)
    waits = [round((b - a) / 60) for a, b in zip(checks, checks[1:])]
    assert 10 <= waits[0] <= 11
    assert 60 <= waits[1] <= 120
    assert 6 * 60 <= waits[2] <= 7 * 60


def waiting_manager(monkeypatch, tmp_path, **options):
    monkeypatch.setattr(updater, "download", lambda u, progress, cancelled=None: tmp_path / "s.exe")
    monkeypatch.setattr(updater, "WAIT_FOR_CLI_SECONDS", 60)  # so only a click can end the wait
    states: list[dict] = []
    restarted = threading.Event()
    mgr = updater.UpdateManager(
        states.append,
        restarted.set,
        checker=lambda: updater.parse_manifest(signed(), KEY),
        cli_running=lambda: False,
        **options,
    )
    mgr.check_now()
    mgr.install()
    return mgr, states, restarted


def test_an_update_that_waits_can_be_put_off_and_taken_up_again(monkeypatch, tmp_path):
    launched: list[Path] = []
    monkeypatch.setattr(updater, "launch_installer", launched.append)
    reason = ["reply"]
    mgr, states, restarted = waiting_manager(monkeypatch, tmp_path, at_work=lambda: reason[0])
    until(lambda: states[-1]["step"] == "waiting")
    mgr.cancel()
    assert states[-1]["step"] == "available" and not states[-1]["later"]
    reason[0] = ""
    threading.Event().wait(0.1)
    assert not launched and not restarted.is_set()
    mgr.install()
    assert restarted.wait(5) and len(launched) == 1
    mgr.cancel()
    assert states[-1]["step"] == "restarting", "too late for that"


def test_cancelling_a_download_that_hangs_works_at_once(monkeypatch, tmp_path):
    entered, go_on = threading.Event(), threading.Event()
    downloads: list[object] = []

    def download(update, progress, cancelled=None):
        downloads.append(cancelled)
        if len(downloads) == 1:
            entered.set()
            assert go_on.wait(5)  # a server that says nothing
            progress(1, 2)
            raise updater.Cancelled("The update was cancelled.")
        return tmp_path / "s.exe"

    monkeypatch.setattr(updater, "download", download)
    monkeypatch.setattr(updater, "launch_installer", lambda path: None)
    mgr, states, restarted = manager(lambda: updater.parse_manifest(signed(), KEY))
    mgr.check_now()
    mgr.install()
    assert entered.wait(5)
    mgr.cancel()
    assert downloads[0].is_set() and states[-1]["step"] == "available"
    mgr.install()
    assert restarted.wait(5)
    said = len(states)
    go_on.set()
    threading.Event().wait(0.1)
    assert len(states) == said, "the first one has nothing to say any more"


def test_a_check_that_ends_during_an_update_leaves_its_card_alone(monkeypatch, tmp_path):
    reason = ["reply"]
    mgr, states, _ = waiting_manager(monkeypatch, tmp_path, at_work=lambda: reason[0])
    until(lambda: states[-1]["step"] == "waiting")
    before = len(states)
    mgr.check_now(quiet=True)
    mgr.check_now()
    mgr.dismiss()
    assert len(states) == before
    mgr.stop()


def test_update_and_restart_downloads_runs_the_installer_then_quits(monkeypatch, tmp_path):
    update = updater.parse_manifest(signed(), KEY)
    installer = tmp_path / "setup.exe"
    launched: list[Path] = []

    def fake_download(u, progress, cancelled=None):
        progress(u.size // 2, u.size)
        progress(u.size, u.size)
        return installer

    monkeypatch.setattr(updater, "download", fake_download)
    monkeypatch.setattr(updater, "launch_installer", launched.append)
    mgr, states, restarted = manager(lambda: update)
    mgr.check_now()
    mgr.install()
    assert restarted.wait(5)
    assert launched == [installer]
    steps = [s["step"] for s in states]
    assert steps[-1] == "restarting" and "downloading" in steps


def test_an_installer_that_windows_does_not_start_is_said(monkeypatch, tmp_path):
    """The card said only that something went wrong, and to look into the log."""

    def refused(*_args, **_kwargs):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(updater.subprocess, "Popen", refused)
    with pytest.raises(updater.UpdateError, match="virus scanner"):
        updater.launch_installer(tmp_path / "Cagentic-Setup.exe")


def test_a_failed_install_shows_try_again_and_does_not_quit(monkeypatch):
    update = updater.parse_manifest(signed(), KEY)

    def bad_download(u, progress, cancelled=None):
        raise updater.UpdateError("The download broke off.")

    monkeypatch.setattr(updater, "download", bad_download)
    mgr, states, restarted = manager(lambda: update)
    mgr.check_now()
    mgr.install()
    until(lambda: states[-1]["step"] == "error")
    # The page's "Try again" goes by `doing`: it used to look for a new version instead.
    assert states[-1]["message"] == "The download broke off." and states[-1]["doing"] == "install"
    assert not restarted.is_set()
    monkeypatch.setattr(updater, "download", lambda *a, **k: Path("setup.exe"))
    monkeypatch.setattr(updater, "launch_installer", lambda path: None)
    mgr.install()
    assert restarted.wait(5)


def test_a_source_checkout_never_installs(monkeypatch):
    monkeypatch.setattr(updater, "can_install", lambda: False)
    monkeypatch.setattr(updater, "download", lambda *a, **k: pytest.fail("downloaded"))
    mgr, states, _ = manager(lambda: updater.parse_manifest(signed(), KEY))
    mgr.check_now()
    assert states[-1]["can_install"] is False
    mgr.install()
    assert states[-1]["step"] == "available"


def test_the_pretend_update_shows_the_card_but_never_installs(monkeypatch):
    monkeypatch.setenv(updater.FAKE_ENV, "1")
    monkeypatch.setattr(updater, "download", lambda *a, **k: pytest.fail("downloaded"))
    mgr, states, _ = manager(updater.default_check)
    mgr.check_now()
    assert states[-1]["step"] == "available"
    assert updater.is_newer(states[-1]["version"])
    mgr.install()
    assert states[-1]["step"] == "error"


# ---------------------------------------------------------------- the desktop shell --------


def test_release_notes_open_only_the_offered_projects_page(tmp_path, monkeypatch):
    """The page can't pass a URL: it asks for the notes of the update the app itself verified."""
    opened: list[str] = []
    monkeypatch.setattr(desktop.webbrowser, "open", lambda url: opened.append(url))
    app = desktop.DesktopApp(tmp_path / "log")
    app.updates.stop()
    api = desktop.DesktopApi(app)
    api.open_release_notes()
    app.updates._checker = lambda: updater.parse_manifest(signed(), KEY)
    app.updates.check_now()
    api.open_release_notes()
    assert opened == ["https://github.com/Darthness2/Cagentic/releases/tag/v9.0.0"]


def test_a_hidden_app_says_once_that_there_is_an_update(tmp_path, monkeypatch):
    """At the tray icon it was said with every check, so four times a day."""
    from test_desktop_app import HideableWindow, TrayStub

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    def hidden_app(version: str) -> desktop.DesktopApp:
        app = desktop.DesktopApp(tmp_path / "log")
        app.window, app.gateway, app.tray = HideableWindow(), object(), TrayStub()
        app._window_hidden = True
        app.updates._checker = lambda: updater.parse_manifest(signed(version), KEY)
        app.updates.check_now(quiet=True)
        return app

    first = hidden_app("9.0.0")
    assert first.tray.notes == ["Cagentic 9.0.0 is available. Open it to update."]
    assert hidden_app("9.0.0").tray.notes == []
    assert len(hidden_app("9.1.0").tray.notes) == 1
    # And "Remind me later" is for that, too.
    desktop.DesktopApi(first).dismiss_update()
    assert desktop.load_prefs()["update_later"]["version"] == "9.0.0"
    assert hidden_app("9.0.0").updates.state["later"] is True


def test_the_update_card_ships():
    assert desktop._asset_path("update.js").is_file()
    text = desktop._asset_path("update.js").read_text(encoding="utf-8")
    assert "Update and restart" in text and "Restarting to finish" in text
    assert "#settingsModal .modal-body" in text  # the Settings "Updates" row
    page = (ROOT / "cagentic" / "gateway_assets" / "index.html").read_text(encoding="utf-8")
    assert 'id="settingsModal"' in page and 'class="modal-body"' in page


def installer_script() -> str:
    return (ROOT / "packaging" / "windows" / "installer.iss").read_text(encoding="utf-8")


def test_the_installer_waits_for_the_app_and_reopens_it():
    iss = installer_script()
    assert "{param:RELAUNCH|0}" in iss and "Check: ShouldRelaunch" in iss
    assert f"CheckForMutexes('{desktop.RUNNING_MUTEX}')" in iss


def test_an_update_leaves_what_was_changed_since_the_first_installation():
    """Inno Setup goes by what was ticked then: "Start when I sign in" came back on with every
    update, and so did a desktop icon that had been deleted."""
    lines = installer_script().splitlines()
    (entry,) = [line for line in lines if line.startswith("Root: HKCU") and "Run" in line]
    (icon,) = [line for line in lines if line.startswith('Name: "{autodesktop}')]
    assert entry.endswith("Tasks: autostart; Check: WantsAutostart")
    assert icon.endswith("Tasks: desktopicon; Check: WantsDesktopIcon")


def test_the_installers_ticks_say_and_do_what_the_apps_switch_does():
    """A tick taken out changed nothing, and "Start in the background when I sign in" was ticked
    while Task Manager had it off, and stayed off."""
    iss = installer_script()
    for name, key in (
        ("RunKey", desktop_background._RUN_KEY),
        ("ApprovedKey", desktop_background._APPROVED_KEY),
    ):
        assert f"  {name} = '{key}';" in iss
    reads = iss.split("function StartsAtSignIn")[1].split("\nend;")[0]
    assert "RunKey" in reads and "ApprovedKey" in reads
    after = iss.split("procedure CurStepChanged")[1].split("\nend;")[0]
    after = after[after.index("if TicksAreCurrent then") :]  # never for one that nobody saw
    gone = f"RegDeleteValue(HKEY_CURRENT_USER, {{}}, '{desktop_background.AUTOSTART_NAME}');"
    assert gone.format("ApprovedKey") in after
    assert f"not WizardIsTaskSelected('autostart') then\n        {gone.format('RunKey')}" in after
    assert "not WizardIsTaskSelected('desktopicon') then\n        DeleteFile(" in after


def test_uninstalling_has_the_running_app_quit():
    # Closing the window leaves it in the tray, so it nearly always runs then.
    before = installer_script().split("function InitializeUninstall")[1].split("\nend;")[0]
    assert f"'{desktop.QUIT_FLAG}'" in before and desktop.RUNNING_MUTEX in before


def test_an_installer_that_is_stopped_at_once_does_not_close_the_app(monkeypatch, tmp_path):
    """A virus scanner that takes it away: Cagentic quit for it, and nothing opened again."""
    monkeypatch.setattr(updater, "INSTALLER_LOOK", 20.0)
    monkeypatch.setattr(
        updater, "installer_command", lambda path: [sys.executable, "-c", "raise SystemExit(1)"]
    )
    monkeypatch.setattr(updater, "download", lambda *a, **k: tmp_path / "setup.exe")
    monkeypatch.setattr(updater, "platform_key", lambda: "windows")
    update = updater.parse_manifest(signed(), KEY)
    mgr, states, restarted = manager(lambda: update)
    mgr.check_now()
    mgr.install()
    for _ in range(500):
        if states[-1]["step"] == "error":
            break
        threading.Event().wait(0.02)
    assert states[-1]["step"] == "error" and not restarted.is_set()
    # One that goes on is left to itself.
    monkeypatch.setattr(updater, "INSTALLER_LOOK", 0.1)
    monkeypatch.setattr(
        updater,
        "installer_command",
        lambda path: [sys.executable, "-c", "import time; time.sleep(3)"],
    )
    updater.launch_installer(tmp_path / "setup.exe")


def test_the_portable_folder_is_not_updated_by_the_installer(monkeypatch, tmp_path):
    monkeypatch.undo()  # the real can_install
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "Cagentic.exe"))
    assert not updater.can_install()
    (tmp_path / "unins000.exe").write_bytes(b"")
    assert updater.can_install()


# ---------------------------------------------------------- the bundled terminal CLI -------
# The installer replaces cagentic.com along with the app, so an update must never start while a
# terminal session is running from those files: that would end someone's conversation.


def test_the_update_waits_for_open_terminal_sessions(monkeypatch, tmp_path):
    update = updater.parse_manifest(signed(), KEY)
    installer = tmp_path / "setup.exe"
    open_sessions = [3]
    launched: list[tuple[Path, int]] = []

    def cli_running():
        open_sessions[0] = max(0, open_sessions[0] - 1)
        return open_sessions[0] > 0

    monkeypatch.setattr(updater, "WAIT_FOR_CLI_SECONDS", 0.01)
    monkeypatch.setattr(updater, "download", lambda u, progress, cancelled=None: installer)
    monkeypatch.setattr(
        updater, "launch_installer", lambda p: launched.append((p, open_sessions[0]))
    )
    states: list[dict] = []
    restarted = threading.Event()
    mgr = updater.UpdateManager(
        states.append, restarted.set, checker=lambda: update, cli_running=cli_running
    )
    mgr.check_now()
    mgr.install()
    assert restarted.wait(5)
    assert launched == [(installer, 0)]
    steps = [s["step"] for s in states]
    assert steps.index("waiting") < steps.index("restarting")


def test_quitting_while_waiting_for_a_terminal_never_installs(monkeypatch, tmp_path):
    update = updater.parse_manifest(signed(), KEY)
    monkeypatch.setattr(updater, "WAIT_FOR_CLI_SECONDS", 0.01)
    monkeypatch.setattr(updater, "download", lambda u, progress, cancelled=None: tmp_path / "s.exe")
    monkeypatch.setattr(updater, "launch_installer", lambda p: pytest.fail("installed"))
    states: list[dict] = []
    restarted = threading.Event()
    mgr = updater.UpdateManager(
        states.append, restarted.set, checker=lambda: update, cli_running=lambda: True
    )
    mgr.check_now()
    mgr.install()
    for _ in range(100):
        if states[-1]["step"] == "waiting":
            break
        threading.Event().wait(0.02)
    assert states[-1]["step"] == "waiting"
    mgr.stop()
    threading.Event().wait(0.1)
    assert not restarted.is_set()


def until(condition) -> None:
    for _ in range(500):
        if condition():
            return
        threading.Event().wait(0.01)
    raise AssertionError("it never happened")


def test_the_update_waits_for_a_download_and_a_reply(monkeypatch, tmp_path):
    """The restart threw away the half of a 36 GB model minutes after the click on "Update"."""
    update = updater.parse_manifest(signed(), KEY)
    monkeypatch.setattr(updater, "WAIT_FOR_CLI_SECONDS", 0.01)
    monkeypatch.setattr(updater, "download", lambda u, progress, cancelled=None: tmp_path / "s.exe")
    launched: list[Path] = []
    monkeypatch.setattr(updater, "launch_installer", launched.append)
    states: list[dict] = []
    restarted = threading.Event()
    busy_with = ["download"]
    mgr = updater.UpdateManager(
        states.append,
        restarted.set,
        checker=lambda: update,
        cli_running=lambda: False,
        at_work=lambda: busy_with[0],
    )
    mgr.check_now()
    mgr.install()
    until(lambda: states[-1].get("reason") == "download")
    busy_with[0] = "reply"
    until(lambda: states[-1].get("reason") == "reply")
    assert not launched and not restarted.is_set()
    busy_with[0] = ""
    assert restarted.wait(5) and launched


def test_restart_now_asks_and_then_does_not_wait_for_the_download(monkeypatch, tmp_path):
    from test_desktop_app import LOST, downloading_app

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    app = downloading_app(tmp_path, monkeypatch, answers=[False, True])
    app.gateway.is_busy = lambda: True
    update = updater.parse_manifest(signed(), KEY)
    monkeypatch.setattr(updater, "WAIT_FOR_CLI_SECONDS", 60)  # so only the click can end the wait
    monkeypatch.setattr(updater, "download", lambda u, progress, cancelled=None: tmp_path / "s.exe")
    launched: list[Path] = []
    monkeypatch.setattr(updater, "launch_installer", launched.append)
    app.updates._checker = lambda: update
    app.updates._cli_running = lambda: False
    app.updates.check_now()
    app.updates.install()
    until(lambda: app.updates.state.get("reason") == "download")
    app.restart_now()
    assert app.window.questions[0]["message"] == LOST
    assert app.window.questions[0]["yes"] == "Restart anyway"
    assert not launched, "they would rather keep it"
    app.restart_now()
    until(lambda: app.window.destroyed)
    assert launched and len(app.window.questions) == 2, "the restart itself doesn't ask again"


def test_an_update_behind_a_dev_server_says_so_and_can_go_ahead(monkeypatch, tmp_path):
    """It waited "as soon as Cagentic has finished its reply" for a server, which has no end."""
    from test_desktop_app import downloading_app

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    app = downloading_app(tmp_path, monkeypatch, answers=[True])
    server = "A command is still running: npm run dev. If you quit now, it stops."
    app.gateway.quit_warning = lambda: ""
    app.gateway.background_warning = lambda: server
    app.gateway.is_busy = lambda: True
    app.gateway.replies_warning = lambda: "The reply isn't finished."
    assert app._restart_cuts_off() == "reply", "that ends by itself"
    app.gateway.replies_warning = lambda: ""
    monkeypatch.setattr(updater, "WAIT_FOR_CLI_SECONDS", 60)  # so only the click can end the wait
    monkeypatch.setattr(updater, "download", lambda u, progress, cancelled=None: tmp_path / "s.exe")
    launched: list[Path] = []
    monkeypatch.setattr(updater, "launch_installer", launched.append)
    app.updates._checker = lambda: updater.parse_manifest(signed(), KEY)
    app.updates._cli_running = lambda: False
    app.updates.check_now()
    app.updates.install()
    until(lambda: app.updates.state.get("reason") == "background")
    app.restart_now()
    assert app.window.questions[0]["message"] == server
    until(lambda: app.window.destroyed)
    assert launched


def test_a_terminal_started_mid_install_waits_for_it(monkeypatch, capsys):
    held = iter([True, True, False])
    created: list[str] = []
    monkeypatch.setattr(updater.sys, "platform", "win32")
    monkeypatch.setattr(
        updater, "_mutex_exists", lambda name: name == updater.SETUP_MUTEX and next(held)
    )

    class Kernel32:
        def CreateMutexW(self, attrs, owned, name):
            created.append(name)
            return 1

    import ctypes

    monkeypatch.setattr(ctypes, "windll", type("W", (), {"kernel32": Kernel32()})(), raising=False)
    updater.enter_cli_session(sleep=lambda s: None)
    assert "installing an update" in capsys.readouterr().err
    assert created == [updater.CLI_MUTEX]


def test_the_cli_ships_in_the_app_folder_on_path():
    spec = (ROOT / "packaging" / "windows" / "cagentic.spec").read_text(encoding="utf-8")
    assert 'name="cagentic-cli"' in spec and "console=True" in spec
    assert "COLLECT(exe, cli_exe," in spec
    build = (ROOT / "packaging" / "windows" / "build.py").read_text(encoding="utf-8")
    assert '"cagentic.com"' in build
    iss = installer_script()
    assert f"CheckForMutexes('{updater.CLI_MUTEX}')" in iss
    assert f"SetupMutex={updater.SETUP_MUTEX}" in iss
    assert 'Name: "addtopath"' in iss and "ChangesEnvironment=yes" in iss
    assert "RemoveAppFromPath;" in iss.split("procedure CurUninstallStepChanged")[1]


def load_entry():
    path = ROOT / "packaging" / "windows" / "entry.py"
    module_spec = importlib.util.spec_from_file_location("cagentic_entry", path)
    entry = importlib.util.module_from_spec(module_spec)
    assert module_spec.loader is not None
    module_spec.loader.exec_module(entry)
    return entry


@pytest.mark.skipif(sys.platform != "win32", reason="Windows' own search for libraries")
def test_programs_started_from_the_app_dont_look_for_libraries_in_it(tmp_path, monkeypatch):
    """PyInstaller's launcher sets the folder, and what it starts inherits it: a program that goes
    on when Cagentic closes could keep a file in use that an update has to replace."""
    import ctypes

    from cagentic import desktop_windows

    set_folder = ctypes.WinDLL("kernel32").SetDllDirectoryW
    assert set_folder(ctypes.c_wchar_p(str(tmp_path)))
    try:
        assert desktop_windows.library_folder() == str(tmp_path)
        monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
        load_entry().keep_our_libraries()
        assert desktop_windows.library_folder() == ""
    finally:
        set_folder(None)


def test_the_app_still_finds_its_own_libraries(monkeypatch):
    calls: list = []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "_MEIPASS", "C:/app/_internal", raising=False)
    monkeypatch.setattr(os, "add_dll_directory", lambda d: calls.append(d), raising=False)
    kernel32 = SimpleNamespace(SetDllDirectoryW=lambda d: calls.append(d))
    monkeypatch.setattr("ctypes.windll", SimpleNamespace(kernel32=kernel32), raising=False)
    entry = load_entry()
    entry.keep_our_libraries()
    assert calls == ["C:/app/_internal", None], "named for this process before it is taken back"
    monkeypatch.delattr(sys, "_MEIPASS")
    entry.keep_our_libraries()
    assert len(calls) == 2, "a run from source has nothing to take back"


def test_the_entry_script_picks_cli_or_window_by_its_own_name():
    entry = load_entry()
    assert entry.is_cli(r"C:\Users\m\AppData\Local\Programs\Cagentic\cagentic.com")
    assert entry.is_cli("/tmp/dist/Cagentic/cagentic-cli")
    assert not entry.is_cli(r"C:\Users\m\AppData\Local\Programs\Cagentic\Cagentic.exe")


def load_sign_update():
    path = ROOT / "packaging" / "release" / "sign_update.py"
    spec = importlib.util.spec_from_file_location("sign_update", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_the_release_script_signs_what_the_app_accepts(monkeypatch, tmp_path):
    sign_update = load_sign_update()
    installer = tmp_path / f"Cagentic-Setup-{__version__}.exe"
    installer.write_bytes(b"an installer")
    monkeypatch.setattr(updater, "public_key", lambda: KEY)
    monkeypatch.setenv("CAGENTIC_UPDATE_KEY", base64.b64encode(SECRET).decode())
    monkeypatch.setenv("GITHUB_REF_NAME", f"v{__version__}")
    assert sign_update.main([str(installer)]) == 0
    import json

    manifest = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    update = updater.parse_manifest(manifest, KEY)
    assert update.version == __version__ and update.notes


def test_the_release_script_refuses_a_key_the_app_cannot_verify(monkeypatch, tmp_path):
    sign_update = load_sign_update()
    installer = tmp_path / "Cagentic-Setup.exe"
    installer.write_bytes(b"an installer")
    monkeypatch.setattr(updater, "public_key", lambda: KEY)
    monkeypatch.setenv("CAGENTIC_UPDATE_KEY", base64.b64encode(b"\x07" * 32).decode())
    assert sign_update.main([str(installer)]) == 1
    assert not (tmp_path / "latest.json").exists()


def test_the_release_script_refuses_a_tag_that_is_not_the_version(monkeypatch, tmp_path):
    sign_update = load_sign_update()
    installer = tmp_path / "Cagentic-Setup.exe"
    installer.write_bytes(b"an installer")
    monkeypatch.setattr(updater, "public_key", lambda: KEY)
    monkeypatch.setenv("CAGENTIC_UPDATE_KEY", base64.b64encode(SECRET).decode())
    monkeypatch.setenv("GITHUB_REF_NAME", "v99.0.0")
    assert sign_update.main([str(installer)]) == 1


def test_every_release_has_notes():
    notes = ROOT / "packaging" / "release" / "notes" / f"{__version__}.md"
    assert notes.is_file() and notes.read_text(encoding="utf-8").strip()


def test_the_publish_run_can_read_the_version():
    """The Desktop workflow's prepare job reads the version with sed, not Python; a reformatted
    line (single quotes, a type annotation) would leave it empty and fail every Publish run."""
    init = (ROOT / "cagentic" / "__init__.py").read_text(encoding="utf-8")
    assert f'__version__ = "{__version__}"' in init.splitlines()


def test_a_release_is_published_only_once_whole():
    """Draft first, latest.json last, then public: releases/latest must never point at a release
    whose manifest is missing or names an installer not yet uploaded."""
    workflow = (ROOT / ".github" / "workflows" / "desktop.yml").read_text(encoding="utf-8")
    create = workflow.index("gh release create")
    manifest = workflow.index("dist/latest.json --clobber")
    public = workflow.index("--draft=false")
    assert "--draft" in workflow[create : workflow.index("\n", create)]
    assert create < manifest < public
    assert "publish:" in workflow and "type: boolean" in workflow


def test_a_repeated_run_never_brings_back_an_old_release():
    """A publishing run is repeated hours later when GitHub had no Mac for it, by itself. By then a
    newer version can be out, or this one pulled back (marked as a pre-release)."""
    workflow = (ROOT / ".github" / "workflows" / "desktop.yml").read_text(encoding="utf-8")
    attach = workflow[workflow.index("- name: Attach to the release") :]
    upload = attach.index("gh release upload")
    assert -1 < attach.find("isPrerelease") < upload
    assert -1 < attach.find("releases/latest") < upload


def test_the_comments_start_workflows_without_running_a_pull_requests_code():
    """from-anywhere.yml holds a token that may start workflows, also when the pull request comes
    from a stranger's fork: only the owner's comments count, and nothing of it is checked out or
    pasted into a script."""
    folder = ROOT / ".github" / "workflows"
    workflow = (folder / "from-anywhere.yml").read_text(encoding="utf-8")
    steps = [line for line in workflow.splitlines() if not line.lstrip().startswith("#")]
    assert not [line for line in steps if "uses:" in line]
    assert "github.event.comment.user.login == github.repository_owner" in workflow
    assert "pull_request_target:" not in workflow, "GitHub stops it in public repositories"
    scripts = workflow.split("run: |")[1:]
    assert len(scripts) == 2
    for script in scripts:
        body = script.split("\n      - name:")[0].split("\n  no-machine:")[0]
        assert "${{" not in body
    for name in ("CI", "Desktop", "Real engines"):
        files = [path.read_text(encoding="utf-8") for path in folder.glob("*.yml")]
        assert any(text.startswith(f"name: {name}\n") for text in files), name


def test_no_private_key_is_committed():
    for path in ROOT.rglob("*.key"):
        assert ".venv" in path.parts, f"a key file is in the repository: {path}"


# ---------------------------------------------------------------- the Mac app (0.6) ---------


def mac_entry(arch="apple-silicon", version="9.0.0", payload=b"mac zip bytes", secret=SECRET):
    url = f"{updater.RELEASE_DOWNLOAD_PREFIX}v{version}/Cagentic-{version}-mac-{arch}.zip"
    sha = hashlib.sha256(payload).hexdigest()
    sig = ed25519.sign(secret, updater.signed_message(version, url, sha, len(payload)))
    return {
        "url": url,
        "sha256": sha,
        "size": len(payload),
        "signature": base64.b64encode(sig).decode(),
    }


def test_each_kind_of_mac_reads_its_own_entry():
    assert REAL_PLATFORM_KEY("darwin", "arm64") == "macos-apple-silicon"
    assert REAL_PLATFORM_KEY("darwin", "x86_64") == "macos-intel"
    assert REAL_PLATFORM_KEY("win32", "AMD64") == "windows"
    assert REAL_PLATFORM_KEY("linux", "x86_64") == "windows"


def test_mac_entries_leave_the_windows_manifest_as_installed_apps_read_it():
    manifest = signed()
    manifest["macos-apple-silicon"] = mac_entry()
    # What every Windows app already installed does: the default, top-level signature.
    assert updater.parse_manifest(manifest, KEY).url.endswith(".exe")
    mac = updater.parse_manifest(manifest, KEY, "macos-apple-silicon")
    assert mac.url.endswith("-mac-apple-silicon.zip") and mac.version == "9.0.0"


def test_a_mac_entry_cannot_borrow_the_windows_signature():
    manifest = signed()
    entry = mac_entry()
    entry["signature"] = manifest["signature"]
    manifest["macos-apple-silicon"] = entry
    with pytest.raises(updater.UpdateError, match="isn't signed by Cagentic"):
        updater.parse_manifest(manifest, KEY, "macos-apple-silicon")


def test_a_tampered_mac_entry_is_rejected():
    manifest = signed()
    manifest["macos-intel"] = mac_entry("intel")
    manifest["macos-intel"]["size"] += 1
    with pytest.raises(updater.UpdateError, match="isn't signed by Cagentic"):
        updater.parse_manifest(manifest, KEY, "macos-intel")


def test_a_release_without_a_mac_build_is_no_update_on_a_mac(monkeypatch):
    monkeypatch.setattr(updater, "platform_key", lambda *a, **k: "macos-intel")
    monkeypatch.setattr(hang_up, "get", lambda *a, **k: FakeResponse(data=signed("9.0.0")))
    assert updater.check(key=KEY) is None


def test_the_download_keeps_the_releases_file_name(monkeypatch, tmp_path):
    payload = b"mac zip bytes"
    manifest = signed()
    manifest["macos-apple-silicon"] = mac_entry(payload=payload)
    monkeypatch.setattr(updater.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(hang_up, "get", lambda *a, **k: FakeResponse(body=payload))
    update = updater.parse_manifest(manifest, KEY, "macos-apple-silicon")
    assert (
        updater.download(update, lambda d, t: None).name == "Cagentic-9.0.0-mac-apple-silicon.zip"
    )


def test_the_release_script_adds_a_signed_entry_per_mac(monkeypatch, tmp_path):
    sign_update = load_sign_update()
    installer = tmp_path / f"Cagentic-Setup-{__version__}.exe"
    installer.write_bytes(b"an installer")
    arm = tmp_path / f"Cagentic-{__version__}-mac-apple-silicon.zip"
    arm.write_bytes(b"arm zip")
    intel = tmp_path / f"Cagentic-{__version__}-mac-intel.zip"
    intel.write_bytes(b"intel zip")
    monkeypatch.setattr(updater, "public_key", lambda: KEY)
    monkeypatch.setenv("CAGENTIC_UPDATE_KEY", base64.b64encode(SECRET).decode())
    monkeypatch.setenv("GITHUB_REF_NAME", f"v{__version__}")
    assert sign_update.main([str(installer), str(arm), str(intel)]) == 0
    manifest = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert updater.parse_manifest(manifest, KEY).url.endswith(installer.name)
    for key, archive in (("macos-apple-silicon", arm), ("macos-intel", intel)):
        update = updater.parse_manifest(manifest, KEY, key)
        assert update.url.endswith(archive.name)
        assert update.size == archive.stat().st_size


def test_the_release_script_wants_the_windows_installer_first(monkeypatch, tmp_path):
    sign_update = load_sign_update()
    arm = tmp_path / f"Cagentic-{__version__}-mac-apple-silicon.zip"
    arm.write_bytes(b"arm zip")
    assert sign_update.main([str(arm)]) == 2
    installer = tmp_path / "Cagentic-Setup.exe"
    installer.write_bytes(b"x")
    assert sign_update.main([str(installer), str(tmp_path / "something.zip")]) == 2


def test_a_mac_app_run_from_the_disk_image_or_downloads_never_swaps_itself(tmp_path):
    app = tmp_path / "Applications" / "Cagentic.app" / "Contents" / "MacOS"
    app.mkdir(parents=True)
    exe = str(app / "Cagentic")
    assert updater.mac_bundle_replaceable(exe)
    assert not updater.mac_bundle_replaceable(
        "/Volumes/Cagentic/Cagentic.app/Contents/MacOS/Cagentic"
    )
    assert not updater.mac_bundle_replaceable(
        "/private/var/folders/x/AppTranslocation/1/d/Cagentic.app/Contents/MacOS/Cagentic"
    )
    assert not updater.mac_bundle_replaceable(str(tmp_path / "python3"))


def _fake_ditto(version: str):
    def run(cmd, **kw):
        if cmd[0] == "ditto":
            app = Path(cmd[-1]) / "Cagentic.app" / "Contents"
            (app / "MacOS").mkdir(parents=True)
            (app / "MacOS" / "Cagentic").write_text("")
            import plistlib

            (app / "Info.plist").write_bytes(
                plistlib.dumps({"CFBundleShortVersionString": version})
            )
        elif cmd[:2] == ["rm", "-rf"]:
            import shutil

            shutil.rmtree(cmd[2], ignore_errors=True)
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    return run


def test_the_unpacked_mac_app_must_be_the_signed_version(monkeypatch, tmp_path):
    macos = tmp_path / "Applications" / "Cagentic.app" / "Contents" / "MacOS"
    macos.mkdir(parents=True)
    exe = str(macos / "Cagentic")
    archive = tmp_path / "update.zip"
    archive.write_bytes(b"zip")
    manifest = signed()
    manifest["macos-apple-silicon"] = mac_entry()
    update = updater.parse_manifest(manifest, KEY, "macos-apple-silicon")

    monkeypatch.setattr(updater.subprocess, "run", _fake_ditto("8.0.0"))
    with pytest.raises(updater.UpdateError, match="deleted"):
        updater.prepare_mac_bundle(archive, update, exe)
    assert not (tmp_path / "Applications" / ".Cagentic-update-9.0.0").exists()

    monkeypatch.setattr(updater.subprocess, "run", _fake_ditto("9.0.0"))
    new_app = updater.prepare_mac_bundle(archive, update, exe)
    assert new_app == tmp_path / "Applications" / ".Cagentic-update-9.0.0" / "Cagentic.app"


@pytest.mark.skipif(os.name == "nt", reason="the swap helper is a POSIX shell script")
def test_the_swap_helper_replaces_the_bundle_and_reopens_it(tmp_path):
    apps = tmp_path / "Applications"
    old = apps / "Cagentic.app"
    (old / "Contents").mkdir(parents=True)
    (old / "Contents" / "version").write_text("old")
    new = apps / ".Cagentic-update-9.0.0" / "Cagentic.app"
    (new / "Contents").mkdir(parents=True)
    (new / "Contents" / "version").write_text("new")
    # `open` stands in for macOS's: record what would be reopened.
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "open").write_text(f'#!/bin/sh\necho "$1" > "{tmp_path}/opened"\n')
    (stub / "open").chmod(0o755)
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()  # a pid that has already exited: the app has quit
    env = {**os.environ, "PATH": f"{stub}:{os.environ['PATH']}"}
    subprocess.run(updater.mac_swap_command(new, pid=gone.pid), env=env, check=True, timeout=30)
    assert (old / "Contents" / "version").read_text() == "new"
    assert not (apps / ".Cagentic-update-9.0.0").exists()
    assert not (apps / "Cagentic.app.previous").exists()
    assert (tmp_path / "opened").read_text().strip() == str(old)


@pytest.mark.skipif(os.name == "nt", reason="flock is POSIX")
def test_an_open_terminal_holds_back_a_mac_update(monkeypatch):
    monkeypatch.setattr(updater.sys, "platform", "darwin")
    monkeypatch.setattr(updater, "_cli_mutex", None)
    assert not updater.cli_sessions_running()
    updater.enter_cli_session()
    try:
        assert updater.cli_sessions_running()
    finally:
        updater._cli_mutex.close()
        monkeypatch.setattr(updater, "_cli_mutex", None)
    assert not updater.cli_sessions_running()
