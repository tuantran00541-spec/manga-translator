from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import threading
import time

MAX_OUTPUT_BYTES = 8_000_000
RUNAWAY_BYTES = 200_000_000
SECRET_NAME = re.compile(r"(?i)(api_?key|key|token|secret|passw(or)?d|credentials?|auth|cookie|session_?id|private|bearer)")
DROP_ENV = {"SSH_AUTH_SOCK", "DBUS_SESSION_BUS_ADDRESS", "GPG_AGENT_INFO", "GNOME_KEYRING_CONTROL", "KRB5CCNAME"}
BASH = shutil.which("bash") if os.name == "posix" else None


def clean_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in DROP_ENV and not SECRET_NAME.search(k)}


def decode_output(data: bytes) -> str:
    return data.decode("utf-8", errors="replace").replace("\r\n", "\n")


def _target(command: str) -> tuple[list[str] | str, bool]:
    return ([BASH, "-c", command], False) if BASH else (command, True)


def _env(env: dict | None) -> dict:
    base = clean_env()
    base.setdefault("DEBIAN_FRONTEND", "noninteractive")
    if os.name == "nt":
        base.setdefault("PYTHONUTF8", "1")
        base.setdefault("PYTHONIOENCODING", "utf-8")
    merged = dict(base)
    for k, v in (env or {}).items():
        if k.upper() == "PATH":
            # On Windows os.environ typically uses "Path"; match case-insensitively
            # so we append to the existing system PATH instead of creating a second key.
            existing_key = next((ek for ek in merged if ek.upper() == "PATH"), k) if os.name == "nt" else k
            # Append tool shim dirs so created tools can never shadow system commands (grep/cat/git)
            merged[existing_key] = os.pathsep.join(filter(None, [merged.get(existing_key), v]))
        elif k.upper() == "PYTHONPATH":
            existing_key = next((ek for ek in merged if ek.upper() == "PYTHONPATH"), k) if os.name == "nt" else k
            merged[existing_key] = os.pathsep.join(filter(None, [v, merged.get(existing_key)]))
        else:
            merged[k] = v
    return merged


class Job:
    def __init__(self, command: str, root: Path, tty: bool = False, env: dict | None = None):
        self.command = command
        self.started = time.time()
        self.tty = tty and os.name == "posix"
        master = slave = -1
        try:
            target, shell = _target(command)
            merged_env = _env(env)
            if self.tty:
                import pty

                master, slave = pty.openpty()
                merged_env = {**merged_env, "TERM": "dumb"}
                self.proc = subprocess.Popen(
                    target,
                    shell=shell,
                    cwd=root,
                    stdout=slave,
                    stderr=slave,
                    stdin=slave,
                    start_new_session=True,
                    env=merged_env,
                )
                os.close(slave)
                slave = -1
                dup_master = os.dup(master)
                try:
                    self.stdout = os.fdopen(master, "rb", buffering=0)
                    master = -1
                    self.stdin = os.fdopen(dup_master, "wb", buffering=0)
                except Exception:
                    os.close(dup_master)
                    raise
            else:
                self.proc = subprocess.Popen(
                    target,
                    shell=shell,
                    cwd=root,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.PIPE,
                    start_new_session=os.name == "posix",
                    env=merged_env,
                )
                self.stdout, self.stdin = self.proc.stdout, self.proc.stdin
        except Exception:
            for fd in (slave, master):
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            raise
        self._out = _Capture(self.stdout, lambda: _kill_group(self.proc))
        self._out.start()
        self.cursor = 0

    def close_input(self) -> None:
        if self.tty or self.stdin is None:
            return
        try:
            self.stdin.close()
        except OSError:
            pass
        self.stdin = None

    def write(self, text: str) -> None:
        if self.stdin is None:
            raise OSError("this command's input was closed when it started; start it with start_job to type into it")
        try:
            self.stdin.write(text.encode("utf-8"))
            self.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            raise OSError("the job no longer reads input") from exc

    def read(self) -> str:
        data = self._out.read_from(self.cursor)
        self.cursor += len(data)
        return decode_output(data)

    def output_text(self) -> str:
        return self._out.text()

    def join_output(self, timeout: float | None = None) -> None:
        self._out.join(timeout)

    def output_size(self) -> int:
        return self._out.size()

    @property
    def code(self) -> int | None:
        return self.proc.poll()

    @property
    def alive(self) -> bool:
        return self.proc.poll() is None or (os.name == "posix" and _group_alive(self.proc.pid))

    def detach(self) -> None:
        if os.name == "posix":
            subprocess.Popen(["cat"], stdin=self.stdout, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)

    def stop(self) -> None:
        _kill_group(self.proc)
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                self.proc.kill()
                self.proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
        self._out.join(5)
        for stream in (self.stdin, self.stdout):
            try:
                if stream is not None:
                    stream.close()
            except OSError:
                pass


def run(
    command: str,
    root: Path,
    timeout: int,
    stdin: str | None = None,
    split: bool = False,
) -> tuple[int | None, str]:
    target, shell = _target(command)
    return _execute(target, shell, root, timeout, stdin, split, _env(None))


class _Capture(threading.Thread):
    def __init__(self, stream, on_runaway):
        super().__init__(daemon=True)
        self.stream, self.on_runaway = stream, on_runaway
        self._lock = threading.Lock()
        self.data, self.total = bytearray(), 0

    def run(self) -> None:
        while True:
            try:
                chunk = self.stream.read1(65536) if hasattr(self.stream, "read1") else self.stream.read(65536)
            except OSError:
                return
            if not chunk:
                return
            runaway = False
            with self._lock:
                self.total += len(chunk)
                if len(self.data) < MAX_OUTPUT_BYTES:
                    self.data += chunk[: MAX_OUTPUT_BYTES - len(self.data)]
                runaway = self.total > RUNAWAY_BYTES
            if runaway:
                self.on_runaway()
                return

    def read_from(self, offset: int) -> bytes:
        with self._lock:
            return bytes(self.data[offset:])

    def size(self) -> int:
        with self._lock:
            return len(self.data)

    def text(self) -> str:
        with self._lock:
            raw = bytes(self.data)
            total = self.total
        cut = f"\n[output cut: {total - len(raw)} bytes more]" if total > len(raw) else ""
        return decode_output(raw) + cut


def _group_alive(pgid: int) -> bool:
    procs = Path("/proc")
    if not procs.is_dir():
        try:
            os.killpg(pgid, 0)
            return True
        except OSError:
            return False
    for entry in procs.iterdir():
        if entry.name.isdigit():
            try:
                fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            except (OSError, IndexError):
                continue
            if fields[0] != "Z" and int(fields[2]) == pgid:
                return True
    return False


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            if proc.poll() is None:
                try:
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        capture_output=True,
                        timeout=10,
                    )
                except (OSError, subprocess.TimeoutExpired):
                    pass
            proc.kill()
    except OSError:
        pass


def _execute(target, shell, root: Path, timeout: int, stdin: str | None, split: bool, env: dict | None) -> tuple[int | None, str]:
    posix = os.name == "posix"
    proc = subprocess.Popen(
        target,
        shell=shell,
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE if split else subprocess.STDOUT,
        stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
        start_new_session=posix,
        env=env,
    )
    out = _Capture(proc.stdout, lambda: _kill_group(proc))
    err = _Capture(proc.stderr, lambda: _kill_group(proc)) if split else None
    for reader in (out, err):
        if reader:
            reader.start()
    if stdin is not None and proc.stdin is not None:
        def feed() -> None:
            try:
                proc.stdin.write(stdin.encode("utf-8"))
            except OSError:
                pass
            finally:
                try:
                    proc.stdin.close()
                except OSError:
                    pass

        threading.Thread(target=feed, daemon=True).start()
    code: int | None = None
    try:
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            code = None
    finally:
        _kill_group(proc)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        for reader in (out, err):
            if reader:
                reader.join(5)
        for stream in (proc.stdout, proc.stderr):
            if stream:
                try:
                    stream.close()
                except OSError:
                    pass
    return code, (err if split else out).text()
