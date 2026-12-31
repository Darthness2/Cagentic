"""Commands run once, end when they should, and leave nothing behind.

Every case here was seen by a person: `printf hello` took a minute and ran twice, a
question nobody could answer held the chat until its time-out, Stop left the command
running, and a server started in the background outlived the app.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from cagentic import coding_tools, processes, tools
from cagentic.background import BackgroundExecutor
from cagentic.state import AppState
from cagentic.tools import (
    ToolContext,
    _cmd_line,
    command_result,
    dispatch,
    seconds_argument,
    windows_posix_shell,
)

POSIX = pytest.mark.skipif(os.name == "nt", reason="one shell for all commands of a chat")
SH = pytest.mark.skipif(os.name == "nt" and not windows_posix_shell(), reason="needs Git Bash")
WINDOWS = pytest.mark.skipif(os.name != "nt", reason="cmd.exe")


class _Engine:
    def __init__(self, session: str = "auto") -> None:
        self.config = {"shell": {"session": session}}
        self.session_id = "chat"
        self.stop = threading.Event()
        self.stopping = self.stop.is_set


def _context(root: Path, session: str = "auto") -> ToolContext:
    state = AppState(workspace=root, home=root)
    return ToolContext(
        **state.to_tool_ctx_kwargs(),
        state=state,
        engine=_Engine(session),
        background=BackgroundExecutor(),
    )


def _run(ctx: ToolContext, command: str, **args) -> tuple[str, float]:
    started = time.monotonic()
    result = dispatch("run_bash", {"command": command, **args}, ctx)
    return result, time.monotonic() - started


def _note_down(which: str) -> str:
    """The sh that writes the number of a program into the file "pid". In Git Bash $$ and $! are
    numbers of its own, which Windows doesn't know."""
    return f"cat /proc/{which}/winpid > pid" if os.name == "nt" else f"echo {which} > pid"


# Git Bash alone can take a second to start.
_A_MOMENT = 4 if os.name == "nt" else 1


def _gone(pid: int) -> bool:
    if os.name == "nt":  # where os.kill(pid, 0) presses Ctrl-C
        return any(not processes.born(pid) or time.sleep(0.05) for _ in range(100))
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        # A killed orphan can stay as a zombie where nothing collects them.
        try:
            if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
                return True
        except OSError:
            pass
        time.sleep(0.05)
    return False


both_ways = pytest.mark.parametrize("session", ["auto", "off"])


@SH
@both_ways
def test_output_without_a_line_end_is_not_waited_for(tmp_path: Path, session: str) -> None:
    """The marker that says "done" was glued to it and never seen."""
    result, took = _run(_context(tmp_path, session), "printf hello", timeout=20)
    assert "hello" in result and "__cagentic" not in result
    assert took < 5


@SH
@both_ways
@pytest.mark.parametrize("ending", ["sleep 30", "exit 3", 'echo "open quote'])
def test_a_command_runs_once(tmp_path: Path, session: str, ending: str) -> None:
    """One that was slow, or ended the shell, was run again from the top."""
    result, _took = _run(_context(tmp_path, session), f"echo x >> ran\n{ending}", timeout=_A_MOMENT)
    assert (tmp_path / "ran").read_text().count("x") == 1
    assert not result.startswith("PASS")


@SH
@both_ways
def test_a_program_installed_after_the_app_was_opened_is_found(
    tmp_path: Path, session: str, monkeypatch
) -> None:
    """The app keeps the PATH it was started with, and from the Dock of a Mac it gets one without
    Homebrew: "node: command not found", for a program that every terminal had."""
    tool = tmp_path / "new" / "my-node"
    tool.parent.mkdir()
    tool.write_text("#!/bin/sh\necho v24\n")
    tool.chmod(0o755)
    monkeypatch.setattr(processes, "_places_of_a_new_terminal", lambda: [str(tool.parent)])
    result, _ = _run(_context(tmp_path, session), "my-node")
    assert "v24" in result


def test_homebrew_goes_before_apples_own_programs_as_in_a_terminal(monkeypatch) -> None:
    def looked_in(path: list[str]) -> list[str]:
        return processes.path_of_a_new_terminal(os.pathsep.join(path)).split(os.pathsep)

    monkeypatch.setattr(processes, "_places_of_a_new_terminal", lambda: ["/opt/homebrew/bin"])
    monkeypatch.setattr(processes.sys, "platform", "darwin")
    from_the_dock = ["/usr/bin", "/bin", "/usr/sbin", "/sbin"]
    assert looked_in(from_the_dock) == ["/opt/homebrew/bin", *from_the_dock]
    # Whoever opens it from a terminal has said themselves what comes first.
    own = ["/my/python/bin", *from_the_dock]
    assert looked_in(own) == [*own, "/opt/homebrew/bin"]


@SH
@both_ways
def test_what_was_printed_before_the_time_out_is_kept(tmp_path: Path, session: str) -> None:
    command = f"echo listening on 3000; sleep 30 & {_note_down('$!')}; wait"
    result, _took = _run(_context(tmp_path, session), command, timeout=_A_MOMENT)
    assert result.splitlines()[0] == f"ERROR: {processes.timed_out(_A_MOMENT)}"
    assert "listening on 3000" in result and "bash_async" in result
    assert _gone(int((tmp_path / "pid").read_text())), "the child it started is still running"


@SH
@both_ways
def test_nobody_can_answer_so_a_question_fails_at_once(tmp_path: Path, session: str) -> None:
    ask = f"'{Path(sys.executable).as_posix()}' -c \"input('Proceed? [y/N] ')\""
    result, took = _run(_context(tmp_path, session), ask, timeout=20)
    assert took < 10
    assert "Proceed?" in result and "nobody can type into a command here" in result


@SH
@both_ways
def test_stop_ends_the_command_and_not_only_the_reply(tmp_path: Path, session: str) -> None:
    ctx = _context(tmp_path, session)
    threading.Timer(_A_MOMENT / 2, ctx.engine.stop.set).start()
    result, took = _run(ctx, f"{_note_down('$$')}; echo started; exec sleep 30", timeout=30)
    assert took < 8
    assert result.startswith("ERROR: stopped by the user") and "started" in result
    assert _gone(int((tmp_path / "pid").read_text()))


@POSIX
def test_a_shell_that_was_ended_says_that_cd_is_gone(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    ctx = _context(tmp_path)
    _run(ctx, "cd sub")
    assert "sub" in _run(ctx, "pwd")[0]
    assert "back to the start" in _run(ctx, "exit 1")[0]
    assert "sub" not in _run(ctx, "pwd")[0]


@POSIX
def test_one_chats_cd_does_not_move_another_chats_commands(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    ctx = _context(tmp_path)
    _run(ctx, "cd sub")
    ctx.engine.session_id = "another chat"
    assert "/sub" not in _run(ctx, "pwd")[0]


@SH
def test_a_server_left_in_the_background_does_not_hold_the_call(tmp_path: Path) -> None:
    result, took = _run(_context(tmp_path, "off"), "sleep 8 & echo started", timeout=20)
    assert "started" in result and took < 6


def test_colours_and_progress_bars_come_out_as_a_person_would_see_them() -> None:
    raw = b"\x1b[31mred\x1b[0m\r\n 10%\r 50%\r100%\r\ndone\n\x1b]0;title\x07"
    assert processes.readable(raw) == "red\n100%\ndone\n"


def test_output_in_two_encodings(monkeypatch) -> None:
    """cmd's `dir` in the console's code page and a UTF-8 program in one result."""
    monkeypatch.setattr(processes, "_encodings", lambda: ("utf-8", "cp857"))
    raw = "Masaüstü ğış\n".encode("cp857") + "şöyle 😀\n".encode()
    assert processes.readable(raw) == "Masaüstü ğış\nşöyle 😀\n"


def test_endless_output_keeps_its_start_and_its_end() -> None:
    capture = processes.Capture()
    capture.add(b"first line\n")
    for _ in range(60):
        capture.add(b"0123456789abcde\n" * 4096)
    capture.add(b"last line")
    text = capture.text()
    assert text.startswith("first line\n") and text.endswith("last line")
    assert "bytes left out" in text and len(text) < 3 * processes.KEEP_BYTES


@pytest.mark.parametrize(
    ("written", "seconds"),
    [(None, 120), ("90", 90), ("30s", 30), (120000, 120), (0, 120), ("soon", 120), (1e6, 1000)],
)
def test_a_time_out_however_the_model_wrote_it(written, seconds) -> None:
    assert seconds_argument({"timeout": written}, 120) == seconds


@pytest.mark.parametrize(
    ("there", "name"),
    [
        ((), ""),
        (("WindowsApps/python.exe",), ""),
        (("WindowsApps/python.exe", "Windows/py.exe"), "py"),  # as python.org's installer does it
        (("Python312/python.exe", "Windows/py.exe"), "python"),
        (
            ("WindowsApps/python.exe", "WindowsApps/PythonSoftwareFoundation.Python.3.12_x"),
            "python",
        ),
    ],
)
def test_the_store_link_is_not_python(tmp_path, monkeypatch, there, name) -> None:
    """`python x.py` fails on a PC with Python: its installer leaves that name to Windows' link."""
    for file in there:
        (tmp_path / file).parent.mkdir(exist_ok=True)
        (tmp_path / file).touch()
    programs = {Path(file).stem: str(tmp_path / file) for file in reversed(there)}
    monkeypatch.setattr(processes, "program", lambda asked: programs.get(asked))
    windows = SimpleNamespace(name="nt", environ=os.environ, path=os.path, pathsep=os.pathsep)
    monkeypatch.setattr(tools, "os", windows)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(tools, "windows_posix_shell", lambda: None)
    assert tools.python_here() == name
    said = "Python was not found; run without arguments to install from the Microsoft Store"
    turkish = "Python bulunamadı; Microsoft Store'dan yüklemek için bağımsız değişkenler olmadan"
    for told in (
        command_result(9009, [("stderr", said)]),
        command_result(49, [("stderr", turkish)]),
        "\n".join(tools.end_on_windows("pip install x", 1, "'pip' is not recognized as an")[1]),
    ):
        assert (f"`{name} -m pip install" if name else "from python.org") in told
    system = tools.shell_description()
    assert (f"Python is `{name}`." if name else "There is no Python on this PC.") in system


def test_cmd_gets_the_command_as_it_was_written() -> None:
    """As a list, subprocess wrote the quotes as \\", which cmd doesn't know, and
    everything after the first line break was dropped."""
    assert _cmd_line('type "My notes.txt"').endswith('& cmd /d /s /c ^"type ^"My notes.txt^"^""')
    assert _cmd_line("cd app\r\n\r\nnpm test\n").endswith('/c ^"cd app ^& npm test^""')


@WINDOWS
def test_quotes_lines_and_letters_on_the_real_cmd(tmp_path: Path) -> None:
    (tmp_path / "My notes.txt").write_text("içerik", encoding="utf-8")
    (tmp_path / "ğüşiöç.txt").write_text("", encoding="utf-8")
    done = processes.Command(_cmd_line('type "My notes.txt"\ndir /b'), cwd=tmp_path).wait(60)
    assert done.returncode == 0, done.stderr
    assert "içerik" in done.stdout and "ğüşiöç.txt" in done.stdout, done


@WINDOWS
@pytest.mark.parametrize(
    ("command", "printed"),
    [
        ('echo a & echo "b & c"', ["a", '"b & c"']),
        ("echo 1 ^& 2 ^| 3", ["1 & 2 | 3"]),
        ("echo %OS%", ["Windows_NT"]),
        ("echo 100% sure", ["100% sure"]),
        ("for %i in (1 2) do @echo n%i", ["n1", "n2"]),
        ("echo wow! ^^ (x)", ["wow! ^ (x)"]),
        ("(echo one) && (echo two) || echo three", ["one", "two"]),
        ("echo hi>out.txt & type out.txt", ["hi"]),
        ('set "word=a b"\nset word', ["word=a b"]),
        ('findstr /c:"b c" "in put.txt"', ["a b c"]),
        ("echo x| findstr x", ["x"]),
    ],
)
def test_the_real_cmd_reads_a_command_the_way_it_always_does(
    tmp_path: Path, command: str, printed: list[str]
) -> None:
    (tmp_path / "in put.txt").write_text("a b c\n", encoding="utf-8")
    done = processes.Command(_cmd_line(command), cwd=tmp_path).wait(60)
    assert [line.strip() for line in done.stdout.splitlines() if line.strip()] == printed, done
    assert processes.Command(_cmd_line("exit /b 3"), cwd=tmp_path).wait(60).returncode == 3


def test_a_build_goes_on_when_the_laptop_is_opened_again(tmp_path: Path, monkeypatch) -> None:
    """Windows' clock goes on while the computer sleeps, and the build had taken eight hours."""
    began = time.monotonic()

    def clock() -> float:
        now = time.monotonic()
        return now + (8 * 3600 if now - began > 0.4 else 0)

    monkeypatch.setattr(processes, "time", SimpleNamespace(monotonic=clock, sleep=time.sleep))
    build = [sys.executable, "-c", "import time; time.sleep(1); print('built')"]
    assert processes.Command(build, cwd=tmp_path).wait(30).stdout.strip() == "built"
    # What it has left once the lid is open counts as before.
    began = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        nap = [sys.executable, "-c", "import time; time.sleep(60)"]
        processes.Command(nap, cwd=tmp_path).wait(1)
    assert 0.8 < time.monotonic() - began < 20


@WINDOWS
def test_a_time_out_on_windows_does_not_wait_for_the_children(tmp_path: Path) -> None:
    nested = f"\"{sys.executable}\" -c \"import subprocess,sys; subprocess.run([sys.executable, '-c', 'import time; time.sleep(60)'])\""
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        processes.Command(_cmd_line(nested), cwd=tmp_path).wait(2)
    assert time.monotonic() - started < 30


# What Git Bash has to get letter by letter. It takes the line that starts it apart itself, and
# every "\\\\" in there was one backslash for it.
_LETTER_BY_LETTER = [
    (r"echo 'C:\Users\x' | sed 's/\\/\//g'", "C:/Users/x"),
    (r"""printf '%s\n' "it's \"quoted\"" '$HOME' '*'""", 'it\'s "quoted"\n$HOME\n*'),
    ("cat <<'EOF'\nç – 😀 \\\\ $1\nEOF", "ç – 😀 \\\\ $1"),
    ("# first\nfalse ||\n  echo two", "two"),
    ("echo ${CAGENTIC_COMMAND-nothing}", "nothing"),
]


@pytest.mark.skipif(shutil.which("bash") is None and os.name != "nt", reason="needs bash")
@pytest.mark.parametrize(("command", "printed"), _LETTER_BY_LETTER)
def test_git_bash_gets_the_command_as_it_was_written(
    tmp_path: Path, monkeypatch, command: str, printed: str
) -> None:
    bash = shutil.which("bash") if os.name != "nt" else tools.windows_posix_shell()
    if not bash:
        pytest.skip("no Git Bash here")
    monkeypatch.setattr(tools, "windows_posix_shell", lambda: bash)
    with monkeypatch.context() as windows:
        windows.setattr(tools.os, "name", "nt")
        args, shell, variables = tools._shell_run_invocation(command)
    assert not shell and not any(command in arg for arg in args)
    env = {**processes.child_environment(), **variables}
    done = processes.Command(args, cwd=tmp_path, env=env).wait(60)
    assert (done.returncode, done.stdout.strip()) == (0, printed), done.stderr


def test_a_folder_that_is_gone_is_not_the_sandboxs_fault(tmp_path: Path) -> None:
    """The project was renamed, or its stick pulled out: the advice was to switch off a sandbox."""
    ctx = _context(tmp_path / "gone", "off")
    ctx.engine.config["shell"]["sandbox"] = "off"
    result, _ = _run(ctx, "echo hi")
    assert result.startswith("ERROR: the working dir") and "isn't there any more" in result
    job = _job(ctx, "echo hi")
    assert "isn't there any more" in _until(ctx, job, "status=failed")


def test_a_folder_on_a_network_drive_goes_by_its_letter(monkeypatch) -> None:
    drives = {"P": r"\\nas\papers", "Z": r"\\nas\music\Old"}
    monkeypatch.setattr(processes, "_on_the_network", lambda letter: drives.get(letter, ""))
    assert processes.by_its_letter(r"\\NAS\Papers\Taxes\2026") == r"P:\Taxes\2026"
    assert processes.by_its_letter(r"\\nas\music\Old") == "Z:\\"
    for as_it_is in (r"\\nas\music\New", r"\\nas\papers2\Taxes", r"C:\Users"):
        assert processes.by_its_letter(as_it_is) == as_it_is


def test_which_commands_keep_their_slashes_in_git_bash() -> None:
    for windows in (
        "taskkill /F /PID 12",
        "ipconfig /all | grep IPv4",
        "cd build && tree /f",
        'findstr /s /i "TODO" *.py',
        "explorer.exe /select,C:\\\\Users\\\\Ada\\\\a.txt",
        "shutdown /s /t 3600",
    ):
        assert tools._SLASH_OPTIONS.search(windows), windows
    for unix in ("ls /c/Users", "python /c/app/run.py", "grep -r net /tmp", "cat tree /c/x", "net"):
        assert not tools._SLASH_OPTIONS.search(unix), unix


@pytest.mark.skipif(os.name != "nt" or not windows_posix_shell(), reason="Git Bash's own way")
def test_a_windows_program_gets_its_options_through_git_bash(tmp_path: Path) -> None:
    """`taskkill /F /PID 12` arrived as "taskkill F:/ C:/Program Files/Git/PID 12"."""
    context = ToolContext(root=tmp_path, state=AppState(workspace=tmp_path, home=tmp_path))
    for command in ("cmd /d /c echo /F /PID", "cmd //d //c echo //F //PID"):
        said = tools.t_run_bash({"command": command}, context)
        assert said.startswith("PASS") and "/F /PID" in said, said


def test_explorer_has_not_failed(monkeypatch) -> None:
    """ "Open my Downloads" opened them, and the model was told FAIL (exit code 1)."""
    ends = tools.end_on_windows
    if os.name != "nt":
        assert ends("explorer .", 1, "") == (1, [])
        monkeypatch.setattr(tools.os, "name", "nt")
    for opened in (
        "explorer .",
        'explorer.exe "C:\\\\Users\\\\Ada"',
        "mkdir a && explorer a",
        "explorer",
    ):
        code, said = ends(opened, 1, "")
        assert code == 0 and "window" in said[0], opened
    for failed in (
        ("explorer . && dir nothing", 1, ""),
        ("explorer .", 9009, ""),
        ("dir x", 1, ""),
    ):
        assert ends(*failed) == (failed[1], []), failed


def test_a_copy_with_robocopy_has_not_failed(monkeypatch) -> None:
    """It ends with 1 when it copied everything, and that was a FAIL: "The backup didn't work"."""
    monkeypatch.setattr(tools.os, "name", "nt")
    ends = tools.end_on_windows
    for copied in (
        'robocopy "C:\\Users\\Ada\\Documents" D:\\Backup /E',
        "mkdir b; Robocopy.exe a b /MIR /R:1 > log.txt 2>&1",
    ):
        for code in (1, 3, 7):
            told, said = ends(copied, code, "Total Copied Skipped")
            assert told == 0 and f"ended with {code}." in said[0], copied
        assert ends(copied, 8, "ERROR 5") == (8, [])
    assert ends("robocopy a b /E && del a", 1, "") == (1, []), "that is the end of del"


@pytest.mark.parametrize(
    ("command", "printed", "says"),
    [
        ("zip -r a.zip a", "/usr/bin/bash: line 1: zip: command not found", "Compress-Archive"),
        ("cd a && zip -r a.zip .", "'zip' is not recognized as an internal or external", "Compr"),
        ("wmic cpu get name", 'Der Befehl "wmic" ist entweder falsch geschrieben', "Get-Cim"),
        ("sudo reboot", "bash: sudo: command not found", "administrator"),
        ("xdg-open a.html", "bash: xdg-open: command not found", "`start report.html`"),
        ("brew install vlc", "bash: brew: command not found", "winget"),
        (".\\tidy.ps1", "tidy.ps1 cannot be loaded, see about_Execution_Policies at", "Bypass"),
        ("python zip.py", "NameError: name 'zip' is not defined", ""),
        ("cat open", "cat: 'open': No such file or directory", ""),
        ("make", "make: command not found", ""),
    ],
)
def test_what_windows_has_not_is_said_with_what_it_has(monkeypatch, command, printed, says) -> None:
    assert os.name == "nt" or tools.end_on_windows(command, 127, printed) == (127, [])
    monkeypatch.setattr(tools.os, "name", "nt")
    code, said = tools.end_on_windows(command, 127, printed)
    assert code == 127
    assert says in said[0] if says else not said


@pytest.mark.parametrize(
    ("script", "begins"),
    [
        ("Get-Date", ""),
        ("# a comment\nGet-Date", ""),
        ("using namespace System.IO\nGet-Date", "using namespace System.IO\n"),
        ("# a\nUsing Module x; using assembly y\n1", "# a\nUsing Module x; using assembly y\n"),
        ("$using = 1", ""),
    ],
)
def test_a_powershell_script_keeps_its_first_lines_first(script: str, begins: str) -> None:
    whole = coding_tools._whole_script(script)
    assert whole.startswith(begins + ("\n" if begins else "") + coding_tools._BEFORE)
    assert "& {" not in whole
    for start in ("", "<# what it\ndoes #>\n[CmdletBinding()]\n"):
        body = f"{start}param([string]$Name)\n$Name"
        assert f"& {{\n{body}\n}}" in coding_tools._whole_script(begins + body)


def test_a_wide_table_comes_without_its_empty_space() -> None:
    rows = (("FullName", "Length"), ("C:\\a b\\c.txt", "5".rjust(332)), ("", "", "end"))
    table = "\n".join("".join(cell.ljust(333) for cell in row) for row in rows)
    code = "\n                                deep()"  # 32 spaces: eight steps into a program
    assert coding_tools._without_the_room(table + code) == (
        "FullName    Length\nC:\\a b\\c.txt    5\n    end" + code
    )


POWERSHELLS = [name for name in ("pwsh", "powershell") if shutil.which(name)]


@pytest.mark.skipif(not POWERSHELLS, reason="PowerShell")
@pytest.mark.parametrize("name", POWERSHELLS)
def test_powershell_for_real(name: str, tmp_path: Path, monkeypatch) -> None:
    """A list of files came with half of each path, or without its sizes: it was made to fit a
    window of 120 letters that nobody sees. `using` and `param` failed behind our own words."""
    program = shutil.which(name)
    monkeypatch.setattr(processes, "program", lambda asked: program)
    ctx = ToolContext(root=tmp_path, state=AppState(workspace=tmp_path, home=tmp_path))

    def run(command: str) -> str:
        return coding_tools.t_powershell({"command": command, "timeout": 60}, ctx)

    assert run("using namespace System.IO\n[Path]::GetFileName('/a/b.txt')").endswith("b.txt\n")
    said = run('param([string]$Name = "Işık")\nWrite-Output "Hi $Name"')
    assert said.startswith("PASS") and "Hi Işık" in said and "stderr" not in said, said
    assert run("exit 3").startswith("FAIL (exit code 3)")
    failing = f"& '{sys.executable}' -c 'raise SystemExit(5)'"
    assert run(failing).startswith("FAIL (exit code 5)"), "1, whatever it was"
    assert run(f"{failing}; 'then'").startswith("PASS")
    assert run("Get-Item nothing.txt").startswith("FAIL (exit code 1)")
    assert "nobody can type" in run('Read-Host "Your name"')
    if os.name == "nt":  # the window of a Mac or Linux PowerShell can't be made wider
        folder = tmp_path / ("a folder with a long name " * 4).strip()
        folder.mkdir()
        (folder / "an invoice with a rather long name.pdf").write_bytes(b"12345")
        said = run("Get-ChildItem -Recurse -File | Select-Object FullName, Length, LastWriteTime")
        assert f"{folder}\\an invoice with a rather long name.pdf    " in said, said
        assert "Length" in said and " 5 " in said and "LastWriteTime" in said, said


@pytest.mark.skipif(os.name != "nt", reason="cmd.exe's own way")
def test_cmd_does_not_run_in_the_windows_folder_instead(tmp_path: Path, monkeypatch) -> None:
    """It can't work in a folder called \\\\nas\\papers, and takes C:\\Windows instead."""
    shared = "\\\\nas\\papers"
    asked = shared + str(tmp_path)[2:]
    monkeypatch.setattr(
        processes, "_on_the_network", lambda letter: shared if letter == tmp_path.drive[0] else ""
    )
    done = processes.Command("cmd /d /c cd", cwd=asked).wait(20)
    assert Path(done.stdout.strip()) == tmp_path
    monkeypatch.setattr(processes, "_on_the_network", lambda letter: "")
    with pytest.raises(OSError, match="without a drive letter"):
        processes.Command("cmd /d /c cd", cwd=asked)


def test_a_command_too_long_for_windows_says_what_to_do_instead(tmp_path: Path) -> None:
    too_long = OSError(22, "The filename or extension is too long")
    too_long.winerror = 206
    said = tools.not_started(too_long, "x" * 40_000, tmp_path, "appcontainer")
    assert "40,000 characters" in said and "write_file" in said
    assert "Confine commands" in tools.not_started(OSError("no"), "x", tmp_path, "appcontainer")
    assert "sandbox" not in tools.not_started(OSError("no"), "x", tmp_path)


def test_the_shell_tools_say_what_they_are_on_windows(monkeypatch) -> None:
    """They told of one shell that keeps its `cd`, and of a sandbox. There it has neither."""
    monkeypatch.setattr(tools, "_WINDOWS", True)
    groups = frozenset({"shell"})
    told = {
        tool["function"]["name"]: tool["function"]
        for tool in tools._cached_tool_schemas.__wrapped__(groups, False, False, False)
    }
    for name in ("run_bash", "bash_async"):
        assert "persist" not in told[name]["description"], name
        assert "network" not in told[name]["description"], name
        assert "session" not in told[name]["parameters"]["properties"], name
    assert "that folder again" in told["run_bash"]["description"]
    monkeypatch.setattr(tools, "_WINDOWS", False)
    elsewhere = tools._cached_tool_schemas.__wrapped__(groups, False)[0]["function"]
    assert "persist" in elsewhere["description"]
    assert "session" in elsewhere["parameters"]["properties"], "changed for everybody"


def _python_in(shell_command: str) -> str:
    return shell_command.replace("PYTHON", f'"{sys.executable}"'.replace("\\", "/"))


@WINDOWS
def test_stop_ends_what_git_bash_has_started(tmp_path: Path) -> None:
    """A program there takes the place of the shell that started it, so nothing led from the command
    to its dev server, and the next one found the port taken."""
    if not tools.windows_posix_shell():
        pytest.skip("no Git Bash here")
    (tmp_path / "server.py").write_text(
        "import os, time\nopen('pid', 'w').write(str(os.getpid()))\ntime.sleep(90)"
    )
    args, _shell, variables = tools._shell_run_invocation(
        _python_in("PYTHON server.py | cat; echo done")
    )
    env = {**processes.child_environment(), **variables}
    running = processes.Command(args, cwd=tmp_path, env=env)
    pid = 0
    for _ in range(300):
        with contextlib.suppress(OSError, ValueError):
            pid = int((tmp_path / "pid").read_text())
            break
        time.sleep(0.1)
    try:
        assert processes.born(pid) and pid in running._family.running()
    finally:
        threading.Timer(0.5, running.kill).start()
        running.wait(60)
    for _ in range(100):
        if not processes.born(pid):
            break
        time.sleep(0.1)
    assert not processes.born(pid), "it still runs"
    assert running._family.running() == []


_CONSOLE = set("cmd.exe bash.exe py.exe python.exe node.exe powershell.exe".split())


@pytest.mark.parametrize(
    ("running", "left"),  # "+" shows a window, "?" a message box
    [
        ("cmd.exe cmd.exe Notepad.exe+", "notepad.exe"),
        ("bash.exe python.exe python.exe+", "python.exe"),  # a game, in a virtual environment
        ("cmd.exe py.exe python.exe+", "python.exe"),
        ("powershell.exe python.exe+", "python.exe"),
        ("powershell.exe notepad.exe+", ""),  # it never waits for these: it is still busy itself
        ("powershell.exe?", ""),  # there for the answer
        ("cmd.exe python.exe?", ""),
        ("cmd.exe setup.exe?", "setup.exe"),  # what many installers are made of
        ("cmd.exe setup.exe", ""),  # one that installs silently
        ("cmd.exe node.exe chrome.exe+ chrome.exe", ""),  # tests in a browser
        ("cmd.exe", ""),
    ],
)
def test_which_command_only_waits_for_its_window(monkeypatch, running: str, left: str) -> None:
    programs = dict(enumerate(running.split()))
    family = processes._Family.__new__(processes._Family)
    family._pids = lambda: list(programs)
    family._program = lambda pid: (
        "C:\\apps\\" + programs[pid].strip("+?"),
        programs[pid].strip("+?") in _CONSOLE,
    )
    shown = {pid: name[-1] == "+" for pid, name in programs.items() if name[-1] in "+?"}
    monkeypatch.setattr(processes, "_with_a_window", lambda: shown)
    assert family.window() == left


_WINDOW = """\
import ctypes, os
from ctypes import wintypes
print("ready", flush=True)
with open("pid", "w") as file:
    file.write(str(os.getpid()))
if WHAT == "question":
    ctypes.windll.user32.MessageBoxW(0, "Are you sure?", "A question", 0)
ctypes.windll.user32.CreateWindowExW(
    0, "STATIC", "A game", 0x10CF0000, 100, 100, 300, 200, None, None, None, None
)
message = wintypes.MSG()
while ctypes.windll.user32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
    ctypes.windll.user32.DispatchMessageW(ctypes.byref(message))
"""


def _that_shows(folder: Path, what: str) -> str:
    (folder / "shows.py").write_text(_WINDOW.replace("WHAT", repr(what)))
    return _python_in("PYTHON shows.py")


@WINDOWS
@pytest.mark.parametrize("shell", ["cmd", "Git Bash"])
def test_what_has_a_window_is_left_to_the_person(tmp_path: Path, monkeypatch, shell: str) -> None:
    """The reply waited two minutes for Notepad to be closed, and then ended it with everything that
    had been typed into it."""
    if shell == "cmd":
        monkeypatch.setattr(tools, "windows_posix_shell", lambda: None)
    elif not windows_posix_shell():
        pytest.skip("no Git Bash here")
    monkeypatch.setattr(processes, "LOOK_FOR_A_WINDOW", 0.5)
    command = _that_shows(tmp_path, "game") + " && echo finished"
    said, took = _run(_context(tmp_path), command, timeout=60)
    pid = int((tmp_path / "pid").read_text())
    try:
        assert took < 45 and "python.exe has a window open" in said, said
        assert "ready" in said and "finished" not in said
        assert processes.born(pid), "it was ended"
    finally:
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)


@WINDOWS
def test_who_asks_something_in_a_window_gets_an_answer(tmp_path: Path, monkeypatch) -> None:
    """A script that shows a message box is there for what is clicked. And a hook that was taken for
    done would have said yes to whatever it was there to stop, with any window."""
    monkeypatch.setattr(processes, "LOOK_FOR_A_WINDOW", 0.3)
    said, _took = _run(_context(tmp_path), _that_shows(tmp_path, "question"), timeout=6)
    assert "timed out" in said and "window open" not in said, said
    _that_shows(tmp_path, "game")
    hook = processes.Command([sys.executable, "shows.py"], cwd=tmp_path)
    with pytest.raises(subprocess.TimeoutExpired):
        hook.wait(6)
    assert _gone(int((tmp_path / "pid").read_text()))


@WINDOWS
def test_a_build_tool_may_start_its_helper_on_its_own(tmp_path: Path) -> None:
    """Outside of every job, which Windows refuses where the job doesn't allow it."""
    (tmp_path / "tool.py").write_text(
        "import subprocess, sys\n"
        "start = subprocess.CREATE_BREAKAWAY_FROM_JOB\n"
        "print(subprocess.call([sys.executable, '-c', 'print(1)'], creationflags=start))"
    )
    done = processes.Command([sys.executable, "tool.py"], cwd=tmp_path).wait(60)
    assert (done.returncode, done.stderr) == (0, "")


# ---------------------------------------------------------- in the background --


def _job(ctx: ToolContext, command: str) -> str:
    started = dispatch("bash_async", {"command": command}, ctx)
    assert started.startswith("OK: started"), started
    return started.split()[2]


def _until(ctx: ToolContext, job: str, text: str) -> str:
    for _ in range(100):
        status = dispatch("task_status", {"task_id": job}, ctx)
        if text in status:
            return status
        time.sleep(0.05)
    raise AssertionError(status)


@SH
def test_a_running_job_shows_its_output_and_can_really_be_ended(tmp_path: Path) -> None:
    ctx = _context(tmp_path)
    job = _job(ctx, f"{_note_down('$$')}; echo ready on $((3000 + 1)); sleep 60")
    assert "status=running" in _until(ctx, job, "ready on 3001")
    ended = dispatch("task_stop", {"id": job}, ctx)
    assert ended.startswith("OK") and "cancelled" in ended
    assert _gone(int((tmp_path / "pid").read_text())), "marked as cancelled, still running"
    assert ctx.background.drain_notifications("chat") == []


@SH
def test_nothing_started_in_the_background_outlives_the_app(tmp_path: Path) -> None:
    ctx = _context(tmp_path)
    _until(ctx, _job(ctx, f"{_note_down('$$')}; echo ready on $((3000 + 1)); sleep 60"), "on 3001")
    ctx.background.close()
    assert _gone(int((tmp_path / "pid").read_text()))
    assert [job.status for job in ctx.background.list()] == ["closed"], "still in the list"


@SH
def test_a_finished_job_is_reported_to_the_chat_that_started_it(tmp_path: Path) -> None:
    ctx = _context(tmp_path)
    ctx.background.wait(_job(ctx, "echo done"), timeout=20)
    assert ctx.background.drain_notifications("another chat") == []
    assert len(ctx.background.drain_notifications("chat")) == 1
