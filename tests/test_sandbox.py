"""Shell sandbox regressions.

`run_bash` was a bare subprocess.run: approving one shell command approved
arbitrary access to the machine, with no confinement and full network. These
tests cover the profile construction (pure, runs everywhere) and — on a Mac
with sandbox-exec — that the confinement is real rather than nominal.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from cagentic import sandbox, tools
from cagentic.tools import ToolContext, shell_sandbox_settings, t_run_bash


class _Engine:
    """Minimal stand-in — the tool only reads .config off the engine."""

    def __init__(self, config: dict) -> None:
        self.config = config


class TestProfile(unittest.TestCase):
    def test_workspace_is_writable_and_writes_are_denied_by_default(self) -> None:
        profile = sandbox.seatbelt_profile(Path("/tmp/proj"), network=False)
        self.assertIn("(deny file-write*)", profile)
        self.assertIn("(deny network*)", profile)
        # The resolved path is what Seatbelt matches on.
        quoted = sandbox._quote_profile_path(str(Path("/tmp/proj").resolve()))
        self.assertIn(f'(subpath "{quoted}")', profile)

    def test_network_can_be_granted(self) -> None:
        profile = sandbox.seatbelt_profile(Path("/tmp/proj"), network=True)
        self.assertNotIn("(deny network*)", profile)

    def test_quotes_in_a_path_cannot_break_out_of_the_profile(self) -> None:
        profile = sandbox.seatbelt_profile(Path('/tmp/we"ird'), network=False)
        # The quote must be escaped, not left to terminate the string literal.
        self.assertNotIn('"/tmp/we"ird"', profile)
        self.assertIn('\\"', profile)


class TestWrap(unittest.TestCase):
    def test_disabled_passes_the_invocation_through_untouched(self) -> None:
        cmd, shell, note = sandbox.wrap(
            "echo hi", True, workspace=Path("/tmp"), network=False, enabled=False
        )
        self.assertEqual((cmd, shell), ("echo hi", True))
        self.assertIn("off", note)

    def test_missing_backend_is_reported_not_hidden(self) -> None:
        """A sandbox that silently isn't there is worse than none at all."""
        original = sandbox.backend
        sandbox.backend = lambda: "none"
        try:
            cmd, shell, note = sandbox.wrap("echo hi", True, workspace=Path("/tmp"), network=False)
            self.assertEqual((cmd, shell), ("echo hi", True))
            self.assertTrue(note.startswith("NOT sandboxed"), note)
        finally:
            sandbox.backend = original

    def test_shell_string_becomes_an_argv_list_under_the_sandbox(self) -> None:
        original = sandbox.backend
        sandbox.backend = lambda: "seatbelt"
        try:
            cmd, shell, note = sandbox.wrap("echo hi", True, workspace=Path("/tmp"), network=False)
            self.assertFalse(shell, "the sandbox binary must exec the shell, not the reverse")
            self.assertEqual(cmd[0], "sandbox-exec")
            self.assertEqual(cmd[-3:], ["/bin/sh", "-c", "echo hi"])
            self.assertIn("no network", note)
        finally:
            sandbox.backend = original

    def test_bwrap_confines_writes_to_the_workspace(self) -> None:
        original = sandbox.backend
        sandbox.backend = lambda: "bwrap"
        try:
            cmd, shell, _note = sandbox.wrap("ls", True, workspace=Path("/tmp"), network=False)
            self.assertEqual(cmd[0], "bwrap")
            self.assertIn("--ro-bind", cmd)
            self.assertIn("--unshare-net", cmd)
            self.assertFalse(shell)
        finally:
            sandbox.backend = original


class TestSettings(unittest.TestCase):
    def _ctx(self, config: dict) -> ToolContext:
        return ToolContext(root=Path("/tmp"), engine=_Engine(config))

    def test_defaults_are_confined_and_offline(self) -> None:
        enabled, network = shell_sandbox_settings(self._ctx({}), {})
        self.assertTrue(enabled, "the sandbox must be on by default")
        self.assertFalse(network, "network must be denied by default")

    def test_per_call_network_opt_in(self) -> None:
        _enabled, network = shell_sandbox_settings(self._ctx({}), {"network": True})
        self.assertTrue(network)

    def test_config_can_disable_the_sandbox(self) -> None:
        enabled, _network = shell_sandbox_settings(self._ctx({"shell": {"sandbox": "off"}}), {})
        self.assertFalse(enabled)

    def test_config_can_allow_network_globally(self) -> None:
        _enabled, network = shell_sandbox_settings(self._ctx({"shell": {"network": "allow"}}), {})
        self.assertTrue(network)

    def test_malformed_shell_config_falls_back_to_the_safe_defaults(self) -> None:
        enabled, network = shell_sandbox_settings(self._ctx({"shell": "nonsense"}), {})
        self.assertTrue(enabled)
        self.assertFalse(network)


@pytest.mark.parametrize(
    ("platform", "confined", "network", "printed", "says", "not_said"),
    [
        # A folder outside the workspace was "the shell sandbox denies network access" on a Mac.
        (
            "darwin",
            True,
            False,
            "mkdir: /Users/a/b: Operation not permitted",
            "change files",
            "NET",
        ),
        (
            "darwin",
            True,
            False,
            "ls: Documents: Operation not permitted",
            "Files and Folders",
            "NET",
        ),
        (
            "darwin",
            True,
            True,
            "rm: x: Operation not permitted",
            "inside the workspace.",
            "network",
        ),
        ("darwin", False, True, "rm: x: Operation not permitted", "Files and Folders", "workspace"),
        ("linux", True, False, "touch: /x: Read-only file system", "change files", "macOS"),
        ("linux", False, True, "chown: /x: Operation not permitted", "", "NOTE"),
        (
            "linux",
            True,
            False,
            "curl: (6) Could not resolve host: a.org",
            "denies network",
            "macOS",
        ),
    ],
)
def test_a_command_that_was_refused_hears_why(
    monkeypatch, platform, confined, network, printed, says, not_said
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    said = tools.command_result(1, [("stderr", printed)], network=network, confined=confined)
    assert says in said and not_said not in said.replace("denies network access", "NET"), said


@pytest.mark.parametrize("session", [True, False])
def test_no_sandbox_is_not_blamed_for_a_server_that_is_not_up_yet(tmp_path, monkeypatch, session):
    """On Windows, where nothing confines a command, the model was told to ask for the network."""
    monkeypatch.setattr(sandbox, "backend", lambda config=None: "none")
    ctx = ToolContext(root=tmp_path, engine=_Engine({}))
    said = t_run_bash({"command": "echo Connection refused && exit 7", "session": session}, ctx)
    assert said.startswith("FAIL (exit code 7)") and "network" not in said.lower(), said


class TestDenialHeuristic(unittest.TestCase):
    def test_recognises_common_offline_failures(self) -> None:
        self.assertTrue(sandbox.looks_like_network_denial("curl: (6) Could not resolve host"))
        self.assertTrue(sandbox.looks_like_network_denial("Network is unreachable"))

    def test_does_not_fire_on_ordinary_failures(self) -> None:
        self.assertFalse(sandbox.looks_like_network_denial("SyntaxError: invalid syntax"))
        self.assertFalse(sandbox.looks_like_network_denial("test failed: 3 assertions"))


@unittest.skipUnless(
    sys.platform == "darwin" and shutil.which("sandbox-exec"),
    "needs macOS sandbox-exec",
)
class TestRealSeatbelt(unittest.TestCase):
    """The confinement has to be real, not just present in the argv."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.ctx = ToolContext(root=self.root, engine=_Engine({}))

    def tearDown(self) -> None:
        try:
            self._tmp.cleanup()
        except (OSError, PermissionError):
            pass

    def _run(self, command: str, **extra) -> str:
        # session=False pins these to the one-shot path they were written for.
        # The persistent-session path is confined by the same profile and is
        # covered separately in TestSessionIsSandboxedToo.
        extra.setdefault("session", False)
        return t_run_bash({"command": command, "timeout": 30, **extra}, self.ctx)

    def test_a_normal_command_still_works(self) -> None:
        out = self._run("echo hello-from-sandbox")
        self.assertIn("hello-from-sandbox", out)
        self.assertIn("PASS", out)

    def test_writes_inside_the_workspace_succeed(self) -> None:
        out = self._run("echo written > inside.txt && cat inside.txt")
        self.assertIn("PASS", out)
        self.assertTrue((self.root / "inside.txt").exists())

    def test_writes_outside_the_workspace_are_blocked(self) -> None:
        target = Path.home() / ".cagentic-sandbox-escape-probe"
        try:
            out = self._run(f"echo escaped > {target}")
            self.assertIn("FAIL", out, "the sandbox let a write escape the workspace")
            self.assertFalse(target.exists(), "file was created outside the workspace")
        finally:
            if target.exists():  # pragma: no cover - only on a real escape
                target.unlink()

    def test_reads_outside_the_workspace_still_work(self) -> None:
        """Read access is deliberately broad — the agent has to see the system."""
        out = self._run("cat /etc/hosts")
        self.assertIn("PASS", out)

    def test_temp_dirs_are_writable_on_purpose(self) -> None:
        """Documents the one hole in "workspace only": pip/npm/cargo/pytest all
        write scratch outside the project, and a sandbox that breaks every build
        is one the user switches off. If this ever tightens, the notes in
        sandbox.wrap() and the module docstring have to change with it."""
        probe = Path("/tmp/.cagentic-sandbox-tmp-probe")
        try:
            out = self._run(f"echo scratch > {probe}")
            self.assertIn("PASS", out)
        finally:
            if probe.exists():
                probe.unlink()


@unittest.skipUnless(
    sys.platform == "darwin" and shutil.which("sandbox-exec"),
    "needs macOS sandbox-exec",
)
class TestSessionIsSandboxedToo(unittest.TestCase):
    """The persistent shell is launched *inside* the sandbox, so it must be as
    confined as a one-shot run — a session that escaped would be a silent hole
    in the guarantee run_bash advertises."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.ctx = ToolContext(root=self.root, engine=_Engine({}))

    def tearDown(self) -> None:
        from cagentic.shell_session import POOL

        POOL.close_all()
        try:
            self._tmp.cleanup()
        except (OSError, PermissionError):
            pass

    def _run(self, command: str) -> str:
        return t_run_bash({"command": command, "timeout": 30}, self.ctx)

    def test_state_persists_between_calls(self) -> None:
        (self.root / "sub").mkdir()
        self._run("cd sub")
        self.assertIn("/sub", self._run("pwd"))
        self._run("export CAG_TEST=marker")
        self.assertIn("marker", self._run('echo "$CAG_TEST"'))

    def test_writes_outside_the_workspace_are_still_blocked(self) -> None:
        target = Path.home() / ".cagentic-session-escape-probe"
        try:
            out = self._run(f"echo escaped > {target}")
            self.assertIn("FAIL", out, "the session escaped the sandbox")
            self.assertFalse(target.exists())
        finally:
            if target.exists():  # pragma: no cover - only on a real escape
                target.unlink()

    def test_a_failing_command_still_reports_its_exit_code(self) -> None:
        out = self._run("false")
        self.assertIn("exit code 1", out)
        self.assertIn("FAIL", out)

    def test_a_command_that_kills_the_shell_falls_back_instead_of_erroring(self) -> None:
        """`exit` ends the session by definition. The user should still get
        their result, and the next command should work on a fresh shell."""
        out = self._run("exit 3")
        self.assertIn("exit code 3", out)
        self.assertIn("hello", self._run("echo hello"))

    def test_session_false_bypasses_the_session(self) -> None:
        (self.root / "sub").mkdir()
        t_run_bash({"command": "cd sub", "timeout": 30}, self.ctx)
        out = t_run_bash({"command": "pwd", "timeout": 30, "session": False}, self.ctx)
        self.assertNotIn("/sub", out, "session=False must start from the workspace root")


@unittest.skipUnless(
    sys.platform == "darwin" and shutil.which("sandbox-exec"),
    "needs macOS sandbox-exec",
)
class TestRealNetworkDenial(unittest.TestCase):
    def test_network_is_denied_by_default(self) -> None:
        profile = sandbox.seatbelt_profile(Path("/tmp"), network=False)
        proc = subprocess.run(
            [
                "sandbox-exec",
                "-p",
                profile,
                "/bin/sh",
                "-c",
                # A raw socket connect, so the result doesn't depend on curl
                # or on DNS being reachable in the first place.
                "python3 -c \"import socket;socket.create_connection(('1.1.1.1',53),3)\"",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertNotEqual(proc.returncode, 0, "the sandbox allowed an outbound connection")


if __name__ == "__main__":
    unittest.main()


# -- the Windows AppContainer (checklist audit, gap 2) ---------------------------

APPCONTAINER_ON = {"shell": {"windows_sandbox": "appcontainer"}}


class TestAMissingSandboxIsSaidOnce(unittest.TestCase):
    """ "NOTE: NOT sandboxed (none — …)" came under every command, and didn't say what it means."""

    def setUp(self) -> None:
        for name, value in (("backend", lambda config=None: self.kind), ("os", self.windows())):
            patched = mock.patch.object(sandbox, name, value)
            patched.start()
            self.addCleanup(patched.stop)
        self.kind = "none"

    @staticmethod
    def windows() -> SimpleNamespace:
        return SimpleNamespace(name="nt", environ=os.environ)

    def test_it_says_what_it_means_and_what_to_do(self) -> None:
        note = sandbox.unconfined({})
        self.assertIn("can change any file you can", note)
        self.assertIn("Confine commands", note)
        self.assertNotIn("sandbox", note.lower())
        self.kind = "appcontainer"
        self.assertEqual(sandbox.unconfined({}), "")
        self.assertIn("any file", sandbox.unconfined({"shell": {"sandbox": "off"}}))

    def test_a_result_carries_it_once_a_chat(self) -> None:
        from cagentic.tools import _confinement_note

        engine = SimpleNamespace(session_id="one", config={})
        ctx = SimpleNamespace(engine=engine)
        self.assertEqual(len(_confinement_note(ctx)), 1)
        self.assertEqual(_confinement_note(ctx), [])
        engine.session_id = "two"
        self.assertEqual(len(_confinement_note(ctx)), 1)

    def test_the_terminal_says_it_before_the_first_command_only(self) -> None:
        from cagentic import agent, ui

        said: list[str] = []
        me = SimpleNamespace(_unconfined_said=False, engine=SimpleNamespace(config={}))
        with mock.patch.object(ui, "meta", said.append):
            for tool in ("read_file", "run_bash", "run_bash", "bash_async"):
                agent.Agent._say_unconfined(me, tool, agent._RenderState())
        self.assertEqual(said, [sandbox.unconfined({})])


class TestWindowsBackendSelection(unittest.TestCase):
    def test_it_is_opt_in(self) -> None:
        self.assertFalse(sandbox.windows_sandbox_enabled({}))
        self.assertFalse(sandbox.windows_sandbox_enabled(None))
        self.assertTrue(sandbox.windows_sandbox_enabled(APPCONTAINER_ON))

    def test_it_only_exists_on_windows(self) -> None:
        if sys.platform != "win32":
            self.assertNotEqual(sandbox.backend(APPCONTAINER_ON), "appcontainer")

    @unittest.skipUnless(sys.platform == "win32", "Windows only")
    def test_windows_without_the_setting_says_how_to_turn_it_on(self) -> None:
        self.assertEqual(sandbox.backend({}), "none")
        self.assertIn("Confine commands", sandbox.describe({}))
        _cmd, _shell, note = sandbox.wrap(
            ["cmd", "/c", "echo"], False, workspace=Path("."), network=False
        )
        self.assertTrue(note.startswith("NOT sandboxed"))


class TestAppContainerHelpers(unittest.TestCase):
    def test_the_grant_is_inheritable_modify_for_the_container_sid_only(self) -> None:
        from cagentic import appcontainer

        cmd = appcontainer.grant_command(Path("C:/work"), "S-1-15-2-1")
        self.assertEqual(Path(cmd[0]).stem.lower(), "icacls")
        self.assertIn("*S-1-15-2-1:(OI)(CI)M", cmd)

    def test_temp_points_somewhere_the_container_may_write(self) -> None:
        from cagentic import appcontainer

        env = appcontainer.child_environment(
            {"TEMP": "C:/Users/me/AppData/Local/Temp", "X": "1"}, Path("C:/s")
        )
        self.assertEqual(env["TEMP"], str(Path("C:/s")))
        self.assertEqual(env["TMP"], str(Path("C:/s")))
        self.assertEqual(env["X"], "1")

    def test_the_environment_block_is_sorted_and_double_terminated(self) -> None:
        from cagentic import appcontainer

        block = appcontainer.environment_block({"b": "2", "A": "1"})
        self.assertEqual(block, "A=1\0b=2\0\0")

    def test_run_goes_through_the_container_when_it_is_on(self) -> None:
        """No silent fallback: with the backend on, subprocess.run is never used."""
        from unittest import mock

        from cagentic import appcontainer

        done = subprocess.CompletedProcess(["x"], 0, "ok", "")
        with (
            mock.patch.object(sandbox, "backend", return_value="appcontainer"),
            mock.patch.object(appcontainer, "run", return_value=done) as ran,
            mock.patch.object(subprocess, "run", side_effect=AssertionError("unconfined")),
        ):
            proc, note = sandbox.run(
                ["cmd", "/c", "echo"],
                False,
                cwd=Path("."),
                timeout=5,
                network=False,
                config=APPCONTAINER_ON,
            )
        self.assertIs(proc, done)
        self.assertIn("AppContainer", note)
        self.assertEqual(ran.call_args.kwargs["network"], False)

    def test_a_container_that_cannot_start_is_an_error_not_an_unconfined_run(self) -> None:
        from unittest import mock

        from cagentic import appcontainer

        ws = Path(tempfile.mkdtemp())
        ctx = ToolContext(root=ws, state=None, engine=_Engine(APPCONTAINER_ON))  # type: ignore[call-arg]
        with (
            mock.patch.object(sandbox, "backend", return_value="appcontainer"),
            mock.patch.object(appcontainer, "run", side_effect=OSError("profile")),
            mock.patch.object(subprocess, "run", side_effect=AssertionError("unconfined")),
        ):
            out = t_run_bash({"command": "echo hi", "session": False}, ctx)
        self.assertTrue(out.startswith("ERROR: could not start the Windows sandbox"))


@unittest.skipUnless(sys.platform == "win32", "needs Windows")
class TestAppContainerIsReal(unittest.TestCase):
    """The confinement itself, on a real Windows machine (CI's Windows jobs)."""

    def setUp(self) -> None:
        import os

        self.root = Path(tempfile.mkdtemp())
        self.ws = self.root / "work"
        (self.ws / "existing").mkdir(parents=True)
        self.outside = self.root / "outside"
        self.outside.mkdir()
        self._old = os.environ.get("XDG_CONFIG_HOME")
        os.environ["XDG_CONFIG_HOME"] = str(self.root / "config")

    def tearDown(self) -> None:
        import os

        if self._old is None:
            os.environ.pop("XDG_CONFIG_HOME", None)
        else:
            os.environ["XDG_CONFIG_HOME"] = self._old

    def _run(self, command: str, network: bool = False):
        proc, _note = sandbox.run(
            ["cmd", "/c", command],
            False,
            cwd=self.ws,
            timeout=60,
            network=network,
            config=APPCONTAINER_ON,
        )
        return proc

    def test_it_can_write_in_the_workspace_and_its_existing_folders(self) -> None:
        proc = self._run("echo hi> made.txt && echo deep> existing\\deep.txt && echo ok")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("ok", proc.stdout)
        self.assertTrue((self.ws / "made.txt").exists())
        self.assertTrue((self.ws / "existing" / "deep.txt").exists())

    def test_it_cannot_write_outside_the_workspace(self) -> None:
        target = self.outside / "escape.txt"
        proc = self._run(f'echo no> "{target}"')
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse(target.exists())

    def test_it_has_no_network_unless_asked(self) -> None:
        ps = "powershell -NoProfile -Command \"try { (New-Object Net.Sockets.TcpClient).Connect('1.1.1.1',443); 'connected' } catch { 'blocked' }\""
        proc = self._run(ps)
        self.assertIn("blocked", proc.stdout)

    def test_a_timeout_kills_it(self) -> None:
        # The waiter has to be something that can't fail to start inside an
        # AppContainer, or the test sees a quick exit instead of a timeout. `ping
        # 127.0.0.1` failed (no loopback), and `powershell Start-Sleep` exited early
        # on a windows-latest py3.12 runner (PR 31, Dec 2026). cmd.exe is what every
        # other test here runs, and a `for /l` loop with no end is a cmd built-in:
        # no other program, file or network is involved.
        import time

        started = time.monotonic()
        try:
            proc, _note = sandbox.run(
                ["cmd", "/c", "for /l %i in (0,0,1) do @rem"],
                False,
                cwd=self.ws,
                timeout=2,
                network=False,
                config=APPCONTAINER_ON,
            )
        except subprocess.TimeoutExpired:
            pass
        else:
            self.fail(
                f"exited instead of timing out: rc={proc.returncode} "
                f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
            )
        self.assertLess(time.monotonic() - started, 20)
