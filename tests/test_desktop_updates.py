"""The desktop app's auto-updates: what it will and won't install.

The trust rules are the point — an unsigned installer is only safe to run because the app
refuses anything the release key didn't sign — so most of these defend a refusal.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import threading
from pathlib import Path

import pytest

from cagentic import __version__, desktop, ed25519, updater

ROOT = Path(__file__).resolve().parents[1]
SECRET = bytes(range(32))
KEY = ed25519.public_key(SECRET)


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv(updater.FAKE_ENV, raising=False)
    monkeypatch.setattr(updater, "can_install", lambda: True)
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
    with pytest.raises(updater.UpdateError, match="signature"):
        updater.parse_manifest(manifest, KEY)


def test_a_manifest_signed_with_another_key_is_rejected():
    with pytest.raises(updater.UpdateError, match="signature"):
        updater.parse_manifest(signed(secret=b"\x01" * 32), KEY)


def test_even_a_signed_manifest_cannot_point_outside_the_projects_releases():
    manifest = signed(url="https://example.com/Cagentic-Setup.exe")
    with pytest.raises(updater.UpdateError, match="somewhere other"):
        updater.parse_manifest(manifest, KEY)


def test_a_build_without_a_key_verifies_nothing():
    with pytest.raises(updater.UpdateError, match="no update key"):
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
    import requests

    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResponse(data=signed("9.0.0")))
    assert updater.check(key=KEY).version == "9.0.0"
    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResponse(data=signed(__version__)))
    assert updater.check(key=KEY) is None


def test_no_release_yet_is_not_an_error(monkeypatch):
    import requests

    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResponse(status=404))
    assert updater.check(key=KEY) is None


def test_offline_is_an_update_error(monkeypatch):
    import requests

    def offline(*a, **k):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(requests, "get", offline)
    with pytest.raises(updater.UpdateError, match="reach GitHub"):
        updater.check(key=KEY)


# ---------------------------------------------------------------- downloading --------------


def test_a_download_that_matches_the_signature_is_kept(monkeypatch, tmp_path):
    import requests

    payload = b"the real installer"
    monkeypatch.setattr(updater.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResponse(body=payload))
    seen: list[tuple[int, int]] = []
    path = updater.download(
        updater.parse_manifest(signed(payload=payload), KEY), lambda d, t: seen.append((d, t))
    )
    assert path.read_bytes() == payload
    assert seen[-1] == (len(payload), len(payload))


def test_a_swapped_installer_is_deleted_never_run(monkeypatch, tmp_path):
    import requests

    monkeypatch.setattr(updater.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResponse(body=b"evil installer!"))
    update = updater.parse_manifest(signed(payload=b"real installer!"), KEY)
    with pytest.raises(updater.UpdateError, match="doesn't match"):
        updater.download(update, lambda d, t: None)
    assert list((tmp_path / "cagentic-update").iterdir()) == []


def test_a_download_larger_than_signed_stops_early(monkeypatch, tmp_path):
    import requests

    monkeypatch.setattr(updater.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResponse(body=b"x" * 64))
    update = updater.parse_manifest(signed(payload=b"x" * 8), KEY)
    with pytest.raises(updater.UpdateError, match="larger"):
        updater.download(update, lambda d, t: None)
    assert list((tmp_path / "cagentic-update").iterdir()) == []


# ---------------------------------------------------------------- the update card ----------


def manager(checker):
    states: list[dict] = []
    restarted = threading.Event()
    mgr = updater.UpdateManager(states.append, restarted.set, checker=checker)
    return mgr, states, restarted


def failing():
    raise updater.UpdateError("couldn't reach GitHub to check for updates")


def test_a_background_check_that_fails_stays_silent():
    mgr, states, _ = manager(failing)
    mgr.check_now(quiet=True)
    assert [s["step"] for s in states] == ["idle"]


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
    mgr.check_now(quiet=True)
    assert states[-1]["step"] == "available" and states[-1]["version"] == "9.0.0"
    mgr.dismiss()
    mgr.check_now(quiet=True)
    assert states[-1]["step"] == "idle"
    mgr.check_now()
    assert states[-1]["step"] == "available"
    mgr.dismiss()
    offered[0] = updater.parse_manifest(signed("9.1.0"), KEY)
    mgr.check_now(quiet=True)
    assert states[-1]["version"] == "9.1.0"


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


def test_a_failed_install_shows_try_again_and_does_not_quit(monkeypatch):
    update = updater.parse_manifest(signed(), KEY)

    def bad_download(u, progress, cancelled=None):
        raise updater.UpdateError("the download doesn't match the signed update")

    monkeypatch.setattr(updater, "download", bad_download)
    mgr, states, restarted = manager(lambda: update)
    mgr.check_now()
    mgr.install()
    for _ in range(100):
        if states[-1]["step"] == "error":
            break
        threading.Event().wait(0.02)
    assert states[-1]["step"] == "error"
    assert not restarted.is_set()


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


def test_the_update_card_ships():
    assert desktop._asset_path("update.js").is_file()
    text = desktop._asset_path("update.js").read_text(encoding="utf-8")
    assert "Update and restart" in text and "Restarting to finish" in text
    assert "#settingsModal .modal-body" in text  # the Settings "Updates" row
    page = (ROOT / "cagentic" / "gateway_assets" / "index.html").read_text(encoding="utf-8")
    assert 'id="settingsModal"' in page and 'class="modal-body"' in page


def test_the_installer_waits_for_the_app_and_reopens_it():
    iss = (ROOT / "packaging" / "windows" / "installer.iss").read_text(encoding="utf-8")
    assert "{param:RELAUNCH|0}" in iss and "Check: ShouldRelaunch" in iss
    assert f"CheckForMutexes('{desktop.RUNNING_MUTEX}')" in iss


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
    iss = (ROOT / "packaging" / "windows" / "installer.iss").read_text(encoding="utf-8")
    assert f"CheckForMutexes('{updater.CLI_MUTEX}')" in iss
    assert f"SetupMutex={updater.SETUP_MUTEX}" in iss
    assert 'Name: "addtopath"' in iss and "ChangesEnvironment=yes" in iss
    assert "RemoveAppFromPath;" in iss.split("procedure CurUninstallStepChanged")[1]


def test_the_entry_script_picks_cli_or_window_by_its_own_name():
    path = ROOT / "packaging" / "windows" / "entry.py"
    module_spec = importlib.util.spec_from_file_location("cagentic_entry", path)
    entry = importlib.util.module_from_spec(module_spec)
    assert module_spec.loader is not None
    module_spec.loader.exec_module(entry)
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


def test_no_private_key_is_committed():
    for path in ROOT.rglob("*.key"):
        assert ".venv" in path.parts, f"a key file is in the repository: {path}"
