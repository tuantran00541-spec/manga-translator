from __future__ import annotations

from dataclasses import dataclass
import functools
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid

MODES = ("read-only", "workspace-write", "full-access")
MAX_OUTPUT_BYTES = 8_000_000
RUNAWAY_BYTES = 200_000_000
HOME_SECRETS = (
    ".ssh", ".aws", ".gnupg", ".kube", ".docker", ".netrc", ".git-credentials", ".npmrc", ".pypirc", ".claude.json",
    ".config/gcloud", ".config/gh", ".config/git", ".config/opencode", ".config/google-chrome", ".config/chromium",
    ".config/BraveSoftware", ".local/share/keyrings", ".local/share/python_keyring", ".password-store", ".mozilla",
    ".claude/.credentials.json", ".codex/auth.json", ".codex/config.toml", ".manga-agent/mcp.json", ".cache/huggingface/token",
    ".config/manga-translator",
    "Library/Keychains", "Library/Application Support/Google/Chrome",
)
SYSTEM_SECRETS = ("/run/user", "/run/secrets", "/var/run/secrets")
EXTRA_DENY: list[str] = []
SECRET_NAME = re.compile(r"(?i)(api_?key|key|token|secret|passw(or)?d|credentials?|auth|cookie|session_?id|private|bearer)")
FULL = ("landlock", "seatbelt", "docker")
DOCKER_IMAGE = "python:3.12-slim"
_DOCKER_IMAGE_RE = re.compile(r"^[A-Za-z0-9][\w./:@-]{0,199}$")
DOCKER_CHECK_S = 60
_SANDBOX_LOCK = threading.Lock()
_docker_seen: list = [0.0, False]
_labelled: set[str] = set()
_MAX_LABELLED = 512
DROP_ENV = {"SSH_AUTH_SOCK", "DBUS_SESSION_BUS_ADDRESS", "GPG_AGENT_INFO", "GNOME_KEYRING_CONTROL", "KRB5CCNAME"}


def clean_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in DROP_ENV and not SECRET_NAME.search(k)}


def secret_paths() -> list[str]:
    home = Path.home()
    found = [home / name for name in HOME_SECRETS] + [Path(p) for p in SYSTEM_SECRETS] + [Path(p) for p in EXTRA_DENY]
    return sorted({os.path.realpath(p) for p in found if p.exists()})


DOTENV_PUBLIC = {".env.example", ".env.sample"}
ENV_DEPTH = 4
ENV_SKIP = {
    ".git", "node_modules", ".venv", "venv", "__pycache__",
    ".mypy_cache", ".pytest_cache", "site-packages", "data", "models",
}


def workspace_secrets(root: Path) -> list[str]:
    hits, top = [], str(root)
    for folder, dirs, names in os.walk(top):
        if folder[len(top) :].count(os.sep) >= ENV_DEPTH:
            dirs[:] = []
        dirs[:] = [d for d in dirs if d not in ENV_SKIP]
        hits += [
            os.path.join(folder, n)
            for n in names
            if n.lower().startswith(".env") and n.lower() not in DOTENV_PUBLIC
        ]
    return sorted({os.path.realpath(p) for p in hits if os.path.isfile(p)})


class NetworkNotEnforcedError(PermissionError):
    """Refusal when network=False cannot be enforced by the active backend."""


@dataclass(frozen=True)
class Policy:
    mode: str = "workspace-write"
    network: bool = False

    def network_enforced(self) -> bool:
        """Whether network=False is actually enforced by the active backend.

        Windows low-integrity and the no-backend fallback cannot block
        network; callers must surface that instead of promising a block.
        """
        if self.network or self.mode == "full-access":
            return True
        return backend() not in ("low-integrity", "none")

    def describe(self, root: Path) -> str:
        if self.mode == "full-access":
            return "Commands run without a sandbox: full file and network access."
        kind = backend()
        if kind == "none":
            if not self.network:
                return (
                    "Commands are refused: network=False cannot be enforced because no sandbox backend is available on this "
                    "machine. This machine is UNSANDBOXED with the full privileges of this user: no file confinement, no network "
                    "block, and no credential-folder protection; enable network for the session or configure the Docker "
                    "sandbox engine to run commands."
                )
            return (
                "Commands run UNSANDBOXED with the full privileges of this user: no sandbox backend is available "
                "on this machine, so there is no file confinement, no network block, and no credential-folder "
                "protection — treat every command as running with your user's full access."
            )
        net = "allowed" if self.network else "blocked"
        if kind == "docker":
            mount = "read-only" if self.mode == "read-only" else "writable"
            return (
                f"Commands run in a Linux container ({settings()['image']}): the workspace is mounted {mount} at /workspace and nothing else "
                f"of this machine is visible; use /workspace paths in commands; network {net}."
            )
        if kind == "low-integrity":
            where = f"only inside {root} and a private temp folder"
            if self.mode == "read-only":
                where += " (read-only is not enforced inside a workspace an earlier session opened for writing; do not write there)"
            if not self.network:
                return (
                    f"Commands are refused: network=False cannot be enforced because the low-integrity backend cannot block "
                    f"network; commands would write {where}, but can still read files. Enable network for the session or "
                    "configure the Docker sandbox engine to run commands."
                )
            return f"Commands run at low integrity: they can write {where}, but can still read files and use the network."
        where = "nowhere except a private temp folder" if self.mode == "read-only" else f"only inside {root} and the temp folder"
        return f"Commands run in a sandbox: they can read everything except credential folders, write {where}; network {net}."


def _valid_docker_image(image: object) -> str:
    candidate = image.strip() if isinstance(image, str) else ""
    if candidate and _DOCKER_IMAGE_RE.fullmatch(candidate):
        return candidate
    return DOCKER_IMAGE


def settings() -> dict:
    data = {}
    try:
        data = json.loads((Path.home() / ".manga-agent" / "sandbox.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    engine = os.environ.get("MANGA_AGENT_SANDBOX") or (data.get("engine") if isinstance(data, dict) else "") or "auto"
    image = _valid_docker_image(data.get("image") if isinstance(data, dict) else None)
    return {"engine": engine if engine in ("auto", "docker") else "auto", "image": image}


def save_settings(engine: str, image: str = "") -> dict:
    if engine not in ("auto", "docker"):
        raise ValueError("engine must be auto or docker")
    cleaned_image = image.strip() if isinstance(image, str) else ""
    if cleaned_image and not _DOCKER_IMAGE_RE.fullmatch(cleaned_image):
        raise ValueError("image must be a plain image name such as python:3.12-slim")
    path = Path.home() / ".manga-agent" / "sandbox.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"engine": "docker" if engine == "docker" else "auto", "image": cleaned_image or DOCKER_IMAGE})
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text)
    for pause in (0.0, 0.2, 0.5, 1.0):
        if pause:
            time.sleep(pause)
        try:
            os.replace(tmp, path)
            return settings()
        except PermissionError:
            if path.exists():
                try:
                    path.chmod(0o600)
                except OSError:
                    pass
    tmp.unlink(missing_ok=True)
    raise PermissionError(f"cannot write {path}")


def docker_ready() -> bool:
    now = time.time()
    with _SANDBOX_LOCK:
        if now - _docker_seen[0] < DOCKER_CHECK_S:
            return bool(_docker_seen[1])
    ok = False
    if shutil.which("docker"):
        try:
            done = subprocess.run(
                ["docker", "info", "--format", "{{.OSType}}"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            ok = done.returncode == 0 and done.stdout.strip() == "linux"
        except (OSError, subprocess.TimeoutExpired):
            ok = False
    with _SANDBOX_LOCK:
        _docker_seen[:] = [time.time(), ok]
    return ok


def backend() -> str:
    if settings()["engine"] == "docker":
        return "docker" if docker_ready() else "unavailable"
    return _os_backend()


def full() -> bool:
    return backend() in FULL


@functools.lru_cache(maxsize=1)
def _os_backend() -> str:
    system = platform.system()
    if system == "Linux":
        from app.agent import landlock_run

        return "landlock" if landlock_run.abi() >= 1 else "none"
    if system == "Darwin" and shutil.which("sandbox-exec"):
        return "seatbelt"
    if system == "Windows":
        return "low-integrity"
    return "none"


def writable_roots(policy: Policy, root: Path, scratch: str) -> list[str]:
    roots = [scratch, "/dev"]
    if policy.mode == "workspace-write":
        roots = [str(root), os.path.realpath(tempfile.gettempdir())] + roots
    return roots


def _sb_quote(path: str) -> str | None:
    if any(ch in path for ch in ("\x00", "\r", "\n")):
        return None
    escaped = path.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _seatbelt_profile(policy: Policy, root: Path, scratch: str) -> str:
    forms = [
        "(version 1)",
        "(allow default)",
        "(deny file-write*)",
        '(allow file-write* (literal "/dev/null") (literal "/dev/tty") (subpath "/dev/fd"))',
    ]
    paths = [os.path.realpath(p) for p in writable_roots(policy, root, scratch) if p != "/dev"]
    quoted_write = [q for p in paths if (q := _sb_quote(p)) is not None]
    if quoted_write:
        forms.append("(allow file-write* " + " ".join(f"(subpath {q})" for q in quoted_write) + ")")
    for secret in secret_paths() + workspace_secrets(root):
        q = _sb_quote(secret)
        if q is not None:
            forms.append(f"(deny file-read* (subpath {q}))")
    if not policy.network:
        forms.append("(deny network-outbound (remote ip))")
    return " ".join(forms)


BASH = shutil.which("bash") if os.name == "posix" else None


def _docker_mount_args(src: str, dst: str, *, readonly: bool = False) -> list[str]:
    if "," not in src:
        spec = f"type=bind,src={src},dst={dst}" + (",readonly" if readonly else "")
        return ["--mount", spec]
    return ["-v", f"{src}:{dst}" + (":ro" if readonly else "")]


def wrap(command: str, policy: Policy, root: Path, scratch: str) -> tuple[list[str] | str, bool]:
    kind = backend()
    if policy.mode == "full-access":
        return ([BASH, "-c", command], False) if BASH else (command, True)
    if kind in ("none", "low-integrity") and not policy.network:
        raise NetworkNotEnforcedError(
            f"Refusing to run with network=False: the sandbox backend {kind!r} cannot block network. "
            "Enable network for the session, or configure the Docker sandbox engine."
        )
    if kind == "none":
        return ([BASH, "-c", command], False) if BASH else (command, True)
    if kind == "unavailable":
        raise RuntimeError("Docker sandbox is configured but unavailable")
    if kind == "docker":
        image = settings()["image"]
        root_real = os.path.realpath(root)
        args = [
            "docker", "run", "--rm", "-i", "--init",
            "--name", f"manga-agent-{uuid.uuid4().hex[:12]}",
            "--pids-limit", "512",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            *_docker_mount_args(root_real, "/workspace", readonly=policy.mode == "read-only"),
            *_docker_mount_args(scratch, "/tmp", readonly=False),
            "-w", "/workspace", "-e", "HOME=/tmp", "-e", "TMPDIR=/tmp",
        ]
        root_path = Path(root_real)
        secrets = workspace_secrets(root_path)
        if secrets:
            placeholder = Path(scratch) / ".agent-hidden-secret"
            placeholder.touch(mode=0o600, exist_ok=True)
            for secret in secrets:
                try:
                    rel = Path(secret).relative_to(root_path).as_posix()
                except ValueError:
                    continue
                args += _docker_mount_args(str(placeholder), f"/workspace/{rel}", readonly=True)
        if not policy.network:
            args += ["--network", "none"]
        if hasattr(os, "getuid"):
            args += ["--user", f"{os.getuid()}:{os.getgid()}"]
        return args + [image, "sh", "-c", command], False
    if kind == "low-integrity":
        from app.agent import win_low

        win_low.label(scratch)
        root_str = str(root)
        need_label = False
        if policy.mode == "workspace-write":
            with _SANDBOX_LOCK:
                if root_str not in _labelled:
                    need_label = True
        if need_label:
            win_low.label(root_str)
            with _SANDBOX_LOCK:
                if len(_labelled) >= _MAX_LABELLED:
                    _labelled.clear()
                _labelled.add(root_str)
        return [sys.executable, str(Path(__file__).with_name("win_low.py")), "--", command], False
    if kind == "landlock":
        args = [sys.executable, str(Path(__file__).with_name("landlock_run.py"))]
        for path in writable_roots(policy, root, scratch):
            args += ["--write", path]
        for path in secret_paths() + workspace_secrets(root):
            args += ["--deny-read", path]
        if not policy.network:
            args.append("--no-network")
        return args + ["--", BASH or "/bin/sh", "-c", command], False
    return ["sandbox-exec", "-p", _seatbelt_profile(policy, root, scratch), BASH or "/bin/sh", "-c", command], False


def _env_for(policy: Policy, scratch: str) -> dict | None:
    env = None if policy.mode == "full-access" else clean_env()
    if policy.mode == "read-only" or (env is not None and backend() == "low-integrity"):
        env = {**(env or {}), "TMPDIR": scratch, "TMP": scratch, "TEMP": scratch}
    base = env if env is not None else os.environ
    return {**base, "DEBIAN_FRONTEND": base.get("DEBIAN_FRONTEND", "noninteractive")}


def decode_output(data: bytes) -> str:
    return data.decode("utf-8", errors="replace").replace("\r\n", "\n")


class Job:
    def __init__(
        self,
        command: str,
        policy: Policy,
        root: Path,
        tty: bool = False,
        scratch: str | None = None,
        env: dict | None = None,
    ):
        self.command = command
        self.started = time.time()
        self.outside = policy.mode == "full-access"
        self.tty = tty and os.name == "posix"
        self.own_scratch = scratch is None
        self.scratch = scratch or tempfile.mkdtemp(prefix="agent-job-")
        master = slave = -1
        try:
            target, shell = wrap(command, policy, root, os.path.realpath(self.scratch))
            base = _env_for(policy, self.scratch)
            merged_env = {
                **base,
                **{
                    k: os.pathsep.join(filter(None, [v, base.get(k)])) if k in ("PATH", "PYTHONPATH") else v
                    for k, v in (env or {}).items()
                },
            }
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
            if self.own_scratch:
                shutil.rmtree(self.scratch, ignore_errors=True)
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
        if self.own_scratch:
            shutil.rmtree(self.scratch, ignore_errors=True)


def run(
    command: str,
    policy: Policy,
    root: Path,
    timeout: int,
    stdin: str | None = None,
    split: bool = False,
) -> tuple[int | None, str]:
    scratch = tempfile.mkdtemp(prefix="agent-run-")
    try:
        target, shell = wrap(command, policy, root, os.path.realpath(scratch))
        return _execute(target, shell, root, timeout, stdin, split, _env_for(policy, scratch))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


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
    args = proc.args if isinstance(proc.args, list) else []
    if args[:2] == ["docker", "run"] and "--name" in args:
        try:
            subprocess.run(["docker", "rm", "-f", args[args.index("--name") + 1]], capture_output=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            pass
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


def _execute(
    target,
    shell: bool,
    root: Path,
    timeout: int,
    stdin: str | None,
    split: bool,
    env: dict | None,
) -> tuple[int | None, str]:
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
