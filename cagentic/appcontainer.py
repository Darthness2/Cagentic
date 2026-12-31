"""Windows shell sandbox: run a command inside an AppContainer.

macOS and Linux confine an approved `run_bash` with the platform's own sandbox
(sandbox.py). Windows had nothing, so an approved command ran with the user's
full account, on the only platform with an installer (Dec 2026 checklist audit,
gap 2). This runs it in an AppContainer instead, the isolation Store apps use,
through ctypes (no new dependency):

  * One profile, `Cagentic.Shell`, created on first use. Its SID is granted
    modify access to the workspace and to a scratch folder under the config
    folder (`sandbox-tmp`, handed to the command as TEMP/TMP). Everything else
    the container can only read where Windows already lets every app package
    read: the Windows folder, Program Files.
  * No capabilities means no network. A call that asks for the network adds
    `internetClient` and `privateNetworkClientServer`, which the approval prompt
    shows the user first.
  * The process runs in a job object that kills everything it started if
    Cagentic stops waiting (timeout) or exits.

The trade, said plainly, and why it is opt-in (shell.windows_sandbox=appcontainer,
Settings > Tools): tools installed for one user only, such as Python or Node
from their default installers under %LOCALAPPDATA%, can't be read from inside
the container, so commands that need them fail until the setting is turned off
or those folders are granted by hand. Granting the workspace also adds one ACE
for the container's SID to the workspace folder's permissions, which stays
there afterwards; it grants nothing to any other account.

A failure to start the container is an error the user sees, never a silent fall
back to running unconfined.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable

from . import processes

_log = logging.getLogger(__name__)

PROFILE_NAME = "Cagentic.Shell"
# Well-known capability SIDs: internetClient, privateNetworkClientServer.
NETWORK_CAPABILITIES = ("S-1-15-3-1", "S-1-15-3-3")

_granted: set[str] = set()
_grant_lock = threading.Lock()
_sid_cache: str | None = None


def available() -> bool:
    return sys.platform == "win32"


def scratch_dir() -> Path:
    from .config import config_dir

    return config_dir() / "sandbox-tmp"


def grant_command(path: Path, sid: str) -> list[str]:
    """The icacls call that lets the container modify `path` and what's under it.

    (OI)(CI) makes the ACE inheritable, and Windows applies it to what is
    already there, so a workspace is granted once, not file by file.
    """
    icacls = processes.program("icacls") or "icacls"
    return [icacls, str(path), "/grant", f"*{sid}:(OI)(CI)M", "/Q"]


def child_environment(base: dict[str, str], scratch: Path) -> dict[str, str]:
    """The command's environment: the user's, with temp pointed somewhere it may write."""
    env = dict(base)
    for key in ("TEMP", "TMP", "TMPDIR"):
        env[key] = str(scratch)
    return env


def environment_block(env: dict[str, str]) -> str:
    """CreateProcessW's environment: NUL-separated, sorted case-insensitively."""
    items = sorted(env.items(), key=lambda kv: kv[0].upper())
    return "".join(f"{k}={v}\0" for k, v in items if k and "=" not in k[1:]) + "\0"


if sys.platform == "win32":  # pragma: no cover - exercised on Windows CI
    import ctypes
    import msvcrt
    from ctypes import wintypes

    _userenv = ctypes.WinDLL("userenv", use_last_error=True)
    _advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    PSID = ctypes.c_void_p
    _HRESULT_ALREADY_EXISTS = 0x800700B7
    _SE_GROUP_ENABLED = 0x4
    _PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES = 0x00020009
    _PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x00020002
    _EXTENDED_STARTUPINFO_PRESENT = 0x00080000
    _CREATE_UNICODE_ENVIRONMENT = 0x00000400
    _CREATE_NO_WINDOW = 0x08000000
    _CREATE_SUSPENDED = 0x00000004
    _STARTF_USESTDHANDLES = 0x00000100
    _WAIT_TIMEOUT = 0x102
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
    _JobObjectExtendedLimitInformation = 9

    class _SidAndAttributes(ctypes.Structure):
        _fields_ = [("Sid", PSID), ("Attributes", wintypes.DWORD)]

    class _SecurityCapabilities(ctypes.Structure):
        _fields_ = [
            ("AppContainerSid", PSID),
            ("Capabilities", ctypes.POINTER(_SidAndAttributes)),
            ("CapabilityCount", wintypes.DWORD),
            ("Reserved", wintypes.DWORD),
        ]

    class _StartupInfo(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("lpReserved", wintypes.LPWSTR),
            ("lpDesktop", wintypes.LPWSTR),
            ("lpTitle", wintypes.LPWSTR),
            ("dwX", wintypes.DWORD),
            ("dwY", wintypes.DWORD),
            ("dwXSize", wintypes.DWORD),
            ("dwYSize", wintypes.DWORD),
            ("dwXCountChars", wintypes.DWORD),
            ("dwYCountChars", wintypes.DWORD),
            ("dwFillAttribute", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("wShowWindow", wintypes.WORD),
            ("cbReserved2", wintypes.WORD),
            ("lpReserved2", ctypes.c_void_p),
            ("hStdInput", wintypes.HANDLE),
            ("hStdOutput", wintypes.HANDLE),
            ("hStdError", wintypes.HANDLE),
        ]

    class _StartupInfoEx(ctypes.Structure):
        _fields_ = [("StartupInfo", _StartupInfo), ("lpAttributeList", ctypes.c_void_p)]

    class _ProcessInformation(ctypes.Structure):
        _fields_ = [
            ("hProcess", wintypes.HANDLE),
            ("hThread", wintypes.HANDLE),
            ("dwProcessId", wintypes.DWORD),
            ("dwThreadId", wintypes.DWORD),
        ]

    class _IoCounters(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in ("r", "w", "o", "rb", "wb", "ob")]

    class _BasicLimit(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _ExtendedLimit(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _BasicLimit),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    _userenv.CreateAppContainerProfile.restype = ctypes.c_long
    _userenv.CreateAppContainerProfile.argtypes = [
        wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR,
        ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(PSID),
    ]  # fmt: skip
    _userenv.DeriveAppContainerSidFromAppContainerName.restype = ctypes.c_long
    _userenv.DeriveAppContainerSidFromAppContainerName.argtypes = [
        wintypes.LPCWSTR, ctypes.POINTER(PSID),
    ]  # fmt: skip
    _advapi32.ConvertSidToStringSidW.argtypes = [PSID, ctypes.POINTER(wintypes.LPWSTR)]
    _advapi32.ConvertStringSidToSidW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(PSID)]
    _advapi32.FreeSid.argtypes = [PSID]
    _kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    _kernel32.LocalFree.restype = ctypes.c_void_p
    _kernel32.InitializeProcThreadAttributeList.argtypes = [
        ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.c_size_t),
    ]  # fmt: skip
    _kernel32.UpdateProcThreadAttribute.argtypes = [
        ctypes.c_void_p, wintypes.DWORD, ctypes.c_size_t, ctypes.c_void_p,
        ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
    ]  # fmt: skip
    _kernel32.DeleteProcThreadAttributeList.argtypes = [ctypes.c_void_p]
    _kernel32.CreateProcessW.argtypes = [
        wintypes.LPCWSTR, wintypes.LPWSTR, ctypes.c_void_p, ctypes.c_void_p, wintypes.BOOL,
        wintypes.DWORD, ctypes.c_void_p, wintypes.LPCWSTR, ctypes.c_void_p,
        ctypes.POINTER(_ProcessInformation),
    ]  # fmt: skip
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
    ]  # fmt: skip
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _kernel32.ResumeThread.argtypes = [wintypes.HANDLE]
    _kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    _kernel32.WaitForSingleObject.restype = wintypes.DWORD
    _kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

    def _winerr(what: str) -> OSError:
        code = ctypes.get_last_error()
        return OSError(f"{what} failed ({ctypes.FormatError(code).strip()}, {code})")

    def _container_sid() -> PSID:
        sid = PSID()
        hr = _userenv.CreateAppContainerProfile(
            PROFILE_NAME, "Cagentic shell", "Confines shell commands Cagentic runs",
            None, 0, ctypes.byref(sid),
        )  # fmt: skip
        if hr & 0xFFFFFFFF == _HRESULT_ALREADY_EXISTS:
            hr = _userenv.DeriveAppContainerSidFromAppContainerName(PROFILE_NAME, ctypes.byref(sid))
        if hr != 0:
            raise OSError(
                f"could not create the AppContainer profile (HRESULT {hr & 0xFFFFFFFF:#x})"
            )
        return sid

    def _sid_string(sid: PSID) -> str:
        out = wintypes.LPWSTR()
        if not _advapi32.ConvertSidToStringSidW(sid, ctypes.byref(out)):
            raise _winerr("ConvertSidToStringSidW")
        try:
            return str(out.value)
        finally:
            _kernel32.LocalFree(out)

    def container_sid_string() -> str:
        global _sid_cache
        if _sid_cache is None:
            sid = _container_sid()
            try:
                _sid_cache = _sid_string(sid)
            finally:
                _advapi32.FreeSid(sid)
        return _sid_cache

    def _job() -> wintypes.HANDLE:
        job = _kernel32.CreateJobObjectW(None, None)
        if not job:
            raise _winerr("CreateJobObjectW")
        info = _ExtendedLimit()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not _kernel32.SetInformationJobObject(
            job, _JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info)
        ):
            _kernel32.CloseHandle(job)
            raise _winerr("SetInformationJobObject")
        return job

    def _spawn(
        cmdline: str, cwd: str, env_block: str, network: bool, handles: tuple[int, int, int]
    ) -> tuple[_ProcessInformation, wintypes.HANDLE]:
        caps_sids: list[PSID] = []
        app_sid = _container_sid()
        try:
            for text in NETWORK_CAPABILITIES if network else ():
                cap = PSID()
                if not _advapi32.ConvertStringSidToSidW(text, ctypes.byref(cap)):
                    raise _winerr("ConvertStringSidToSidW")
                caps_sids.append(cap)
            caps = (_SidAndAttributes * max(1, len(caps_sids)))()
            for i, cap in enumerate(caps_sids):
                caps[i].Sid = cap
                caps[i].Attributes = _SE_GROUP_ENABLED
            sc = _SecurityCapabilities(
                app_sid,
                ctypes.cast(caps, ctypes.POINTER(_SidAndAttributes)) if caps_sids else None,
                len(caps_sids),
                0,
            )
            size = ctypes.c_size_t()
            _kernel32.InitializeProcThreadAttributeList(None, 2, 0, ctypes.byref(size))
            attr_buf = (ctypes.c_byte * size.value)()
            if not _kernel32.InitializeProcThreadAttributeList(attr_buf, 2, 0, ctypes.byref(size)):
                raise _winerr("InitializeProcThreadAttributeList")
            try:
                if not _kernel32.UpdateProcThreadAttribute(
                    attr_buf, 0, _PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES,
                    ctypes.byref(sc), ctypes.sizeof(sc), None, None,
                ):  # fmt: skip
                    raise _winerr("UpdateProcThreadAttribute(security capabilities)")
                # Only these three handles reach the child, not every inheritable
                # handle Cagentic happens to hold open.
                handle_list = (wintypes.HANDLE * 3)(*handles)
                if not _kernel32.UpdateProcThreadAttribute(
                    attr_buf, 0, _PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                    handle_list, ctypes.sizeof(handle_list), None, None,
                ):  # fmt: skip
                    raise _winerr("UpdateProcThreadAttribute(handle list)")
                si = _StartupInfoEx()
                si.StartupInfo.cb = ctypes.sizeof(si)
                si.StartupInfo.dwFlags = _STARTF_USESTDHANDLES
                si.StartupInfo.hStdInput, si.StartupInfo.hStdOutput, si.StartupInfo.hStdError = (
                    handles
                )
                si.lpAttributeList = ctypes.cast(attr_buf, ctypes.c_void_p)
                pi = _ProcessInformation()
                cmd_buf = ctypes.create_unicode_buffer(cmdline)
                env_buf = (ctypes.c_wchar * len(env_block))(*env_block)
                job = _job()
                ok = _kernel32.CreateProcessW(
                    None, cmd_buf, None, None, True,
                    _EXTENDED_STARTUPINFO_PRESENT | _CREATE_UNICODE_ENVIRONMENT
                    | _CREATE_NO_WINDOW | _CREATE_SUSPENDED,
                    env_buf, cwd, ctypes.byref(si), ctypes.byref(pi),
                )  # fmt: skip
                if not ok:
                    err = _winerr("CreateProcessW")
                    _kernel32.CloseHandle(job)
                    raise err
                # Into the job before it runs a single instruction, so nothing it
                # starts can escape the kill on timeout.
                if not _kernel32.AssignProcessToJobObject(job, pi.hProcess):
                    err = _winerr("AssignProcessToJobObject")
                    _kernel32.TerminateProcess(pi.hProcess, 1)
                    for h in (pi.hThread, pi.hProcess, job):
                        _kernel32.CloseHandle(h)
                    raise err
                _kernel32.ResumeThread(pi.hThread)
                _kernel32.CloseHandle(pi.hThread)
                return pi, job
            finally:
                _kernel32.DeleteProcThreadAttributeList(attr_buf)
        finally:
            for cap in caps_sids:
                _kernel32.LocalFree(cap)
            _advapi32.FreeSid(app_sid)

    def _run_windows(
        argv: "list[str] | str",
        cwd: str,
        timeout: float,
        network: bool,
        env: dict[str, str],
        stop: "Callable[[], bool] | None" = None,
    ) -> subprocess.CompletedProcess:
        out_r, out_w = os.pipe()
        err_r, err_w = os.pipe()
        null = os.open(os.devnull, os.O_RDONLY)
        child_ends = (null, out_w, err_w)
        handles = tuple(msvcrt.get_osfhandle(fd) for fd in child_ends)
        for h in handles:
            os.set_handle_inheritable(h, True)
        try:
            pi, job = _spawn(
                argv if isinstance(argv, str) else subprocess.list2cmdline(argv),
                cwd, environment_block(env), network,
                handles,  # type: ignore[arg-type]
            )  # fmt: skip
        finally:
            for fd in child_ends:
                os.close(fd)

        chunks = {out_r: processes.Capture(), err_r: processes.Capture()}

        def drain(fd: int) -> None:
            try:
                while True:
                    block = os.read(fd, 65536)
                    if not block:
                        break
                    chunks[fd].add(block)
            except OSError:
                pass
            finally:
                os.close(fd)

        readers = [threading.Thread(target=drain, args=(fd,), daemon=True) for fd in chunks]
        for t in readers:
            t.start()
        try:
            patience = processes.Patience(max(0.0, timeout))
            while _kernel32.WaitForSingleObject(pi.hProcess, 100) == _WAIT_TIMEOUT:
                stopped = stop is not None and stop()
                if not stopped and patience.left() > 0:
                    continue
                _kernel32.TerminateJobObject(job, 1)
                for t in readers:
                    t.join(2)
                out, err = chunks[out_r].text(), chunks[err_r].text()
                if stopped:
                    raise processes.Stopped(out, err)
                raise subprocess.TimeoutExpired(argv, timeout, output=out, stderr=err)
            code = wintypes.DWORD()
            _kernel32.GetExitCodeProcess(pi.hProcess, ctypes.byref(code))
            # Same as subprocess.run with capture_output: wait for the streams to
            # close. Something it left running in the background that still holds
            # them is ended with the job rather than hanging the tool call.
            for t in readers:
                t.join(5)
            if any(t.is_alive() for t in readers):
                _kernel32.TerminateJobObject(job, 1)
                for t in readers:
                    t.join(2)
        finally:
            _kernel32.CloseHandle(pi.hProcess)
            _kernel32.CloseHandle(job)

        return subprocess.CompletedProcess(
            argv, int(code.value), chunks[out_r].text(), chunks[err_r].text()
        )

else:

    def container_sid_string() -> str:
        raise OSError("AppContainer is Windows-only")

    def _run_windows(
        argv: "list[str] | str",
        cwd: str,
        timeout: float,
        network: bool,
        env: dict[str, str],
        stop: "Callable[[], bool] | None" = None,
    ) -> subprocess.CompletedProcess:
        raise OSError("AppContainer is Windows-only")


def grant(path: Path) -> None:
    """Let the container modify `path`, once per path per run."""
    key = str(Path(path).resolve()).lower()
    with _grant_lock:
        if key in _granted:
            return
        sid = container_sid_string()
        Path(path).mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            grant_command(Path(path), sid), capture_output=True, text=True, errors="replace"
        )
        if proc.returncode != 0:
            raise OSError(
                f"could not give the sandbox access to {path}: "
                f"{(proc.stderr or proc.stdout).strip()}"
            )
        _granted.add(key)


def run(
    argv: "list[str] | str",
    *,
    cwd: Path,
    timeout: float,
    network: bool,
    stop: "Callable[[], bool] | None" = None,
    base_env: "dict[str, str] | None" = None,
) -> subprocess.CompletedProcess:
    """processes.Command(argv).wait() inside the container.

    Raises subprocess.TimeoutExpired, or processes.Stopped once `stop` says so,
    after killing everything the command started.
    """
    if not available():  # pragma: no cover - callers check first
        raise OSError("AppContainer is Windows-only")
    scratch = scratch_dir()
    grant(Path(cwd))
    grant(scratch)
    env = child_environment(base_env or processes.child_environment(), scratch)
    return _run_windows(argv, str(cwd), timeout, network, env, stop)
