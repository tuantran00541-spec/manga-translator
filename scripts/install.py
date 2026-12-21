from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WINDOWS = os.name == "nt"
TORCH = "torch==2.5.1"
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
# Winner step4500 opset18 (alpha 1.25 + B-combo baked in; deployed 2026-12-14).
# F1 rename (2026-12-21): slash-free tensor names, CPU bit-identical, lets the
# OpenVINO EP run the graph (ORT 1.24.1 constant-output name bug workaround).
LAMA_URL = "https://github.com/tuantran00541-spec/manga-translator/releases/download/models-v1/lama-winner-a125-opset18.onnx"
LAMA_SHA256 = "ec3c633cc68cbdec7967b1c2c72351eedd4216d56abba76d9e1327bd74af23e2"
LAMA_FILE = "lama-winner-a125-opset18.onnx"
# Previous dynamic model, kept as install fallback (app falls back to it too).
LAMA_FALLBACK_URL = "https://huggingface.co/ogkalu/lama-manga-onnx-dynamic/resolve/main/lama-manga-dynamic.onnx"
LAMA_FALLBACK_SHA256 = "de31ffa5ba26916b8ea35319f6c12151ff9654d4261bccf0583a69bb095315f9"
LAMA_FALLBACK_FILE = "lama-manga-dynamic.onnx"
CTD_URL = "https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/comictextdetector.pt.onnx"
CTD_SHA256 = "1a86ace74961413cbd650002e7bb4dcec4980ffa21b2f19b86933372071d718f"
CTD_SEG_URL = "https://github.com/tuantran00541-spec/manga-translator/releases/download/models-v1/ctd_seg.onnx"
CTD_SEG_SHA256 = "8a0820470be7a118713083de61b8ec966c106e7f53024490a01c68d889915e60"
# Dedicated manga-format detector (the manga pipeline refuses the webtoon
# fallback, so manga chapters cannot run without it).
MANGA_DETECTOR_URL = "https://huggingface.co/Kiuyha/Manga-Bubble-YOLO/resolve/main/onnx/yolo26s.onnx"
MANGA_DETECTOR_SHA256 = "030961ef6041b17d43103e17c8b4dbd8840067e89d8898a4a12081bfe702b7cc"
MANGA_DETECTOR_FILE = "kiuyha-manga-yolo26s.onnx"
# harvest-rs native render lane (optional accelerator; the app falls back to
# the exact Python paths when the wheel is absent). Wheel built + parity-tested
# on windows-latest (run 50754684448); abi3-py311 covers Python 3.11+.
HARVEST_RS_URL = "https://github.com/tuantran00541-spec/manga-translator/releases/download/models-v1/harvest_rs-0.1.0-cp311-abi3-win_amd64.whl"
HARVEST_RS_SHA256 = "55409d33ee9aeedcd6d65d869f73c63ef44355ea75dd96e63965344f0113330e"
HARVEST_RS_FILE = "harvest_rs-0.1.0-cp311-abi3-win_amd64.whl"
# ctd-rs native CTD/blob/PNG kernels (optional accelerator; app.detector
# .ctd_native falls back to the exact Python paths when absent). Wheel
# built + parity-tested on windows-latest (run 50828017234, Shape A e2e
# gate PASS 50802298684); abi3-py311 covers Python 3.11+.
CTD_RS_URL = "https://github.com/tuantran00541-spec/manga-translator/releases/download/models-v1/ctd_rs-0.1.0-cp311-abi3-win_amd64.whl"
CTD_RS_SHA256 = "dd9b5190273ec771a0f2b8044d60757ed054918701c51991e75682e79b288e14"
CTD_RS_FILE = "ctd_rs-0.1.0-cp311-abi3-win_amd64.whl"
KEEP = frozenset({".venv", "models", "data", "logs", ".cache"})
MARKER = ".manga-install.json"
FREE_GB_NEEDED = 5


def _colour_ok() -> bool:
    if os.environ.get("NO_COLOR") or os.environ.get("TERM") == "dumb" or not sys.stdout.isatty():
        return False
    if not WINDOWS:
        return True
    try:
        import ctypes
        kernel = ctypes.windll.kernel32
        handle, mode = kernel.GetStdHandle(-11), ctypes.c_uint32()
        return bool(kernel.GetConsoleMode(handle, ctypes.byref(mode)) and kernel.SetConsoleMode(handle, mode.value | 4))
    except (AttributeError, OSError):
        return False


COLOUR = _colour_ok()
TICK = "√" if WINDOWS else "✓"


def paint(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if COLOUR else text


def took(seconds: float) -> str:
    minutes, seconds = divmod(int(round(seconds)), 60)
    return f"{minutes} phút {seconds:02d} giây" if minutes else f"{seconds} giây"


def note(message: str) -> None:
    print(f"    {paint('·', '2')} {message}", flush=True)


class Steps:

    def __init__(self, total: int):
        self.total, self.number, self.began, self.step_began = total, 0, time.monotonic(), None

    def next(self, title: str) -> None:
        self.close()
        self.number += 1
        print(f"\n{paint(f'[{self.number}/{self.total}]', '1;36')} {paint(title, '1')}", flush=True)
        self.step_began = time.monotonic()

    def close(self) -> None:
        if self.step_began is not None:
            print(paint(f"    {TICK} {took(time.monotonic() - self.step_began)}", "32"), flush=True)
            self.step_began = None

    def elapsed(self) -> str:
        self.close()
        return took(time.monotonic() - self.began)


def app_version(target: Path) -> str:
    match = re.search(r'^VERSION = "(.+)"', (target / "run.py").read_text(encoding="utf-8"), re.M)
    return match.group(1) if match else "?"


def default_home() -> Path:
    if os.environ.get("MANGA_HOME"):
        return Path(os.environ["MANGA_HOME"])
    if WINDOWS:
        home = Path(os.environ["LOCALAPPDATA"]) / "manga-translator"
        return home if str(home).isascii() else Path(os.environ.get("ProgramData", r"C:\ProgramData")) / "manga-translator"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "manga-translator"


def venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if WINDOWS else "bin/python")


def run(*args, cwd: Path | None = None) -> None:
    subprocess.run([str(a) for a in args], check=True, cwd=cwd)


def find_uv() -> str | None:
    uv = os.environ.get("MANGA_UV")
    return uv if uv and Path(uv).is_file() else shutil.which("uv")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, path: Path, expected: str | None, attempts: int = 4) -> None:
    if path.is_file():
        # A pinned hash defines the managed file's content: keep a matching
        # file, replace a stale one so model updates reach existing installs.
        if not expected or sha256(path) == expected:
            return
    if not url.startswith("https://"):
        raise ValueError(f"only https downloads are allowed: {url}")
    part = path.with_name(path.name + ".part")
    print(f"    {url}", flush=True)
    for attempt in range(1, attempts + 1):
        have = part.stat().st_size if part.is_file() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                mode = "ab" if have and response.status == 206 else "wb"
                with part.open(mode) as out:
                    shutil.copyfileobj(response, out, 1 << 20)
            break
        except OSError as exc:
            if attempt == attempts:
                raise SystemExit(f"Không tải được {path.name}: {exc}. Kiểm tra mạng rồi chạy lại bộ cài.") from exc
            print(f"    mạng lỗi ({exc}), thử lại lần {attempt + 1}…", flush=True)
            time.sleep(3 * attempt)
    if expected and sha256(part) != expected:
        part.unlink()
        raise SystemExit(f"Tải {path.name} bị lỗi (sai mã kiểm tra), hãy chạy lại bộ cài.")
    part.replace(path)


def sync_code(source: Path, target: Path) -> None:
    if target.exists() and any(target.iterdir()) and not (target / MARKER).is_file():
        raise SystemExit(f"{target} đã có dữ liệu không phải của bộ cài; chọn thư mục khác bằng MANGA_HOME.")
    target.mkdir(parents=True, exist_ok=True)
    source_root = source.resolve()
    for entry in target.iterdir():
        if entry.name in KEEP or entry.name == MARKER:
            continue
        if entry.resolve() == source_root or entry.resolve() in source_root.parents:
            continue
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()
    for entry in source.iterdir():
        if entry.name in (MARKER, ".git"):
            continue
        destination = target / entry.name
        if entry.is_dir():
            shutil.copytree(entry, destination, dirs_exist_ok=True)
        else:
            shutil.copy2(entry, destination)


def write_marker(target: Path, home: Path, uv: str | None, done: bool) -> None:
    (target / MARKER).write_text(json.dumps({
        "mode": "clone" if (target / ".git").exists() else "download",
        "ref": os.environ.get("MANGA_REF", "main"),
        "channel": os.environ.get("MANGA_CHANNEL", "ref"),
        "uv": uv,
        "home": str(home),
        "complete": done,
        "installed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=2), encoding="utf-8")


def check_disk(target: Path) -> None:
    probe = target if target.exists() else target.parent
    free_gb = shutil.disk_usage(probe).free / 1e9
    if free_gb < FREE_GB_NEEDED:
        raise SystemExit(f"Ổ đĩa còn {free_gb:.1f} GB, cần khoảng {FREE_GB_NEEDED} GB trống để cài.")


def vc_runtime_problems() -> list[str]:
    if not WINDOWS:
        return []
    sys.path.insert(0, str(ROOT))
    from app import vc_runtime

    return vc_runtime.problems()


def ensure_vc_runtime(found: list[str]) -> None:
    from app import vc_runtime

    note(f"cần: {', '.join(found)}; Windows sẽ hỏi quyền admin")
    try:
        outcome = vc_runtime.install()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    if outcome:
        note(outcome)


def python_version(python: Path) -> tuple[int, int] | None:
    try:
        out = subprocess.run([str(python), "-c", "import sys; print(sys.version_info[0], sys.version_info[1])"],
                             capture_output=True, text=True, check=True).stdout.split()
        return int(out[0]), int(out[1])
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        return None


def ensure_venv(target: Path, uv: str | None) -> Path:
    venv = target / ".venv"
    python = venv_python(venv)
    version = python_version(python) if python.is_file() else None
    if version and (3, 10) <= version <= (3, 12):
        return python
    if uv:
        run(uv, "venv", "-q", "--clear", "--python", "3.12", venv)
    else:
        if not (3, 10) <= sys.version_info[:2] <= (3, 12):
            raise SystemExit("Cần Python 3.10–3.12; hãy dùng lệnh cài một dòng trong README để tự có Python 3.12.")
        if venv.exists():
            shutil.rmtree(venv)
        run(sys.executable, "-m", "venv", venv)
    return python


def install_packages(python: Path, target: Path, uv: str | None, exact: bool) -> None:
    requirements = target / "requirements.txt"
    if uv:
        run(uv, "pip", "install", "-q", "--python", python, "-r", requirements, *(["--exact"] if exact else []))
    else:
        run(python, "-m", "pip", "install", "-q", "--upgrade", "pip")
        run(python, "-m", "pip", "install", "-q", "-r", requirements)
    if subprocess.run([str(python), "-m", "playwright", "install", "chromium"]).returncode != 0:
        print("    Chưa cài được Chromium: vẫn dùng được ảnh/ZIP, chỉ tải chương từ vài trang web là cần nó.")


def rust_wheel_applies(machine: str | None = None) -> bool:
    """Both native wheels ship as abi3 win_amd64 only."""
    return WINDOWS and (machine or platform.machine()).upper() in {"AMD64", "X86_64"}


def harvest_rs_wheel_applies(machine: str | None = None) -> bool:
    return rust_wheel_applies(machine)


def install_harvest_rs(python: Path, target: Path, uv: str | None) -> bool:
    """Install the optional harvest-rs wheel. Never fatal: any failure keeps
    the Python fallback lane and the install continues."""
    if not harvest_rs_wheel_applies():
        return False
    try:
        wheel = target / ".cache" / HARVEST_RS_FILE
        wheel.parent.mkdir(parents=True, exist_ok=True)
        download(HARVEST_RS_URL, wheel, HARVEST_RS_SHA256)
        if uv:
            run(uv, "pip", "install", "-q", "--python", python, wheel)
        else:
            run(python, "-m", "pip", "install", "-q", wheel)
        probe = subprocess.run([str(python), "-c", "import harvest_rs"],
                               capture_output=True)
        if probe.returncode != 0:
            raise RuntimeError("harvest_rs import failed after install")
    except (Exception, SystemExit) as exc:  # noqa: BLE001 - optional accelerator
        note(f"không cài được harvest-rs ({exc}); app vẫn chạy bằng đường Python")
        return False
    note("đã cài harvest-rs (tăng tốc render)")
    return True


def install_ctd_rs(python: Path, target: Path, uv: str | None) -> bool:
    """Install the optional ctd-rs wheel. Never fatal: any failure keeps
    the Python fallback lane and the install continues."""
    if not rust_wheel_applies():
        return False
    try:
        wheel = target / ".cache" / CTD_RS_FILE
        wheel.parent.mkdir(parents=True, exist_ok=True)
        download(CTD_RS_URL, wheel, CTD_RS_SHA256)
        if uv:
            run(uv, "pip", "install", "-q", "--python", python, wheel)
        else:
            run(python, "-m", "pip", "install", "-q", wheel)
        probe = subprocess.run([str(python), "-c", "import ctd_rs"],
                               capture_output=True)
        if probe.returncode != 0:
            raise RuntimeError("ctd_rs import failed after install")
    except (Exception, SystemExit) as exc:  # noqa: BLE001 - optional accelerator
        note(f"không cài được ctd-rs ({exc}); app vẫn chạy bằng đường Python")
        return False
    note("đã cài ctd-rs (tăng tốc mask)")
    return True


def remove_old_caches() -> None:
    old = Path.home() / ".cache" / "huggingface" / "hub" / "models--kha-white--manga-ocr-base"
    if old.is_dir():
        note("xóa model manga-ocr cũ không còn dùng")
        shutil.rmtree(old, ignore_errors=True)


def build_ctd(target: Path, uv: str | None) -> None:
    model = target / "models" / "ctd_seg.onnx"
    if model.is_file():
        return
    try:
        download(CTD_SEG_URL, model, CTD_SEG_SHA256)
        return
    except SystemExit as exc:
        note(f"{exc}; tự dựng model này (cần tải torch, lâu hơn)")
    cache = target / ".cache"
    cache.mkdir(exist_ok=True)
    raw = cache / "comictextdetector.pt.onnx"
    download(CTD_URL, raw, CTD_SHA256)
    build = cache / "ctd-build"
    python = venv_python(build)
    packages = ["numpy==1.26.4", "onnx==1.17.0", "onnx2torch==1.5.15", "onnxruntime==1.20.1"]
    if uv:
        run(uv, "venv", "--no-cache", "--clear", "--python", "3.12", build)
        run(uv, "pip", "install", "--no-cache", "--python", python, TORCH, *packages, "--torch-backend", "cpu")
    else:
        run(sys.executable, "-m", "venv", "--clear", build)
        torch_index = [] if sys.platform == "darwin" else ["--index-url", TORCH_CPU_INDEX]
        run(python, "-m", "pip", "install", "-q", TORCH, *torch_index)
        run(python, "-m", "pip", "install", "-q", *packages)
    run(python, target / "scripts" / "export_ctd_onnx.py")
    shutil.rmtree(cache / "ctd-build", ignore_errors=True)
    raw.unlink(missing_ok=True)


def with_dir(path_value: str, folder: str) -> str:
    parts = [p for p in path_value.split(os.pathsep) if p]
    if any(os.path.normcase(p.rstrip("\\/")) == os.path.normcase(folder.rstrip("\\/")) for p in parts):
        return path_value
    return os.pathsep.join([folder] + parts)


def launcher_text(python: Path, entry: Path, windows: bool = WINDOWS, local_appdata: str | None = None) -> str:
    if not windows:
        return f'#!/bin/sh\nexec "{python}" "{entry}" --link "$@"\n'
    python_s, entry_s = str(python), str(entry)
    if local_appdata and python_s.lower().startswith(local_appdata.lower() + "\\"):
        python_s = "%LOCALAPPDATA%" + python_s[len(local_appdata):]
        entry_s = "%LOCALAPPDATA%" + entry_s[len(local_appdata):] if entry_s.lower().startswith(local_appdata.lower()) else entry_s
    line = f'"{python_s}" "{entry_s}" --link %*'
    if line.isascii():
        return f"@echo off\r\n{line}\r\n"
    return ('@echo off\r\nfor /f "tokens=2 delims=:." %%c in (\'chcp\') do set "_mt_cp=%%c"\r\n'
            f"chcp 65001 >nul\r\n{line}\r\nchcp %_mt_cp% >nul\r\n")


def add_to_user_path_windows(folder: Path) -> None:
    import ctypes
    import winreg

    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_READ | winreg.KEY_WRITE) as key:
        try:
            value, kind = winreg.QueryValueEx(key, "Path")
        except FileNotFoundError:
            value, kind = "", winreg.REG_EXPAND_SZ
        updated = with_dir(value, str(folder))
        if updated != value:
            winreg.SetValueEx(key, "Path", 0, kind, updated)
    ctypes.windll.user32.SendMessageTimeoutW(0xFFFF, 0x001A, 0, "Environment", 0x0002, 1000, None)


RC_LINE = 'export PATH="{folder}:$PATH"  # manga-translator'
PRIMARY_RC = {"zsh": ".zshrc", "fish": ".config/fish/config.fish",
              "bash": ".bash_profile" if sys.platform == "darwin" else ".bashrc"}


def add_to_shell_path(folder: Path, home: Path | None = None) -> list[Path]:
    home = home or Path.home()
    primary = PRIMARY_RC.get(os.path.basename(os.environ.get("SHELL", "")), ".profile")
    files = [home / primary] + [home / name for name in (".bashrc", ".bash_profile", ".zshrc", ".profile")
                                if name != primary and (home / name).is_file()]
    changed = []
    for rc in files:
        line = f"fish_add_path {folder}  # manga-translator" if rc.name == "config.fish" else RC_LINE.format(folder=folder)
        text = rc.read_text(encoding="utf-8") if rc.is_file() else ""
        if str(folder) in text:
            continue
        rc.parent.mkdir(parents=True, exist_ok=True)
        with rc.open("a", encoding="utf-8") as handle:
            handle.write(("\n" if text and not text.endswith("\n") else "") + line + "\n")
        changed.append(rc)
    return changed


def shortcut_script(pythonw: Path, entry: Path, icon: Path) -> str:
    def quoted(value) -> str:
        return "'" + str(value).replace("'", "''") + "'"

    return "\n".join([
        "$shell = New-Object -ComObject WScript.Shell",
        "foreach ($folder in @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))) {",
        "  $link = $shell.CreateShortcut((Join-Path $folder 'Manga Translator.lnk'))",
        f"  $link.TargetPath = {quoted(pythonw)}",
        f"  $link.Arguments = {quoted(chr(34) + str(entry) + chr(34) + ' --window')}",
        f"  $link.WorkingDirectory = {quoted(entry.parent)}",
        f"  $link.IconLocation = {quoted(icon)}",
        "  $link.Description = 'Manga Translator'",
        "  $link.Save()",
        "}",
    ])


def add_shortcuts_windows(python: Path, target: Path) -> None:
    import base64

    pythonw = python.with_name("pythonw.exe")
    script = shortcut_script(pythonw if pythonw.is_file() else python, target / "run.py",
                             target / "app" / "static" / "favicon.ico")
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded], check=True)


def install_command(python: Path, target: Path, home: Path) -> Path:
    entry = target / "run.py"
    if WINDOWS:
        folder = home / "bin"
        folder.mkdir(parents=True, exist_ok=True)
        shim = folder / "manga.cmd"
        data = launcher_text(python, entry, local_appdata=os.environ.get("LOCALAPPDATA")).encode("utf-8")
        if not shim.is_file() or shim.read_bytes() != data:
            shim.write_bytes(data)
        add_to_user_path_windows(folder)
        return shim
    folder = Path.home() / ".local" / "bin"
    folder.mkdir(parents=True, exist_ok=True)
    shim = folder / "manga"
    shim.write_text(launcher_text(python, entry), encoding="utf-8")
    shim.chmod(0o755)
    if str(folder) not in os.environ.get("PATH", "").split(os.pathsep):
        for rc in add_to_shell_path(folder):
            print(f"    Đã thêm {folder} vào PATH trong {rc}")
    return shim


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=ROOT, help="where the app is installed (default: this folder)")
    args = parser.parse_args(argv)
    target = args.target.resolve()
    home = default_home()
    uv = find_uv()

    check_disk(target)
    missing_runtime = vc_runtime_problems()
    steps = Steps(4 + (target != ROOT) + bool(missing_runtime))
    print(f"\n{paint('Manga Translator ' + app_version(ROOT), '1')} {paint('→ ' + str(target), '2')}", flush=True)
    if target != ROOT:
        steps.next("Chép mã nguồn")
        sync_code(ROOT, target)
    write_marker(target, home, uv, done=False)
    if missing_runtime:
        steps.next("Cài Microsoft Visual C++ Runtime")
        ensure_vc_runtime(missing_runtime)
    steps.next("Chuẩn bị Python 3.12")
    python = ensure_venv(target, uv)
    steps.next("Cài thư viện (lần đầu mất vài phút, lần cập nhật nhanh hơn nhiều)")
    install_packages(python, target, uv, exact=target != ROOT)
    install_harvest_rs(python, target, uv)
    install_ctd_rs(python, target, uv)
    if target != ROOT:
        remove_old_caches()
    steps.next("Tải model")
    (target / "models").mkdir(exist_ok=True)
    try:
        download(LAMA_URL, target / "models" / LAMA_FILE, LAMA_SHA256)
    except SystemExit:
        print("    không tải được model LaMa mới, dùng model dự phòng…", flush=True)
        download(LAMA_FALLBACK_URL, target / "models" / LAMA_FALLBACK_FILE, LAMA_FALLBACK_SHA256)
    build_ctd(target, uv)
    try:
        download(MANGA_DETECTOR_URL, target / "models" / MANGA_DETECTOR_FILE, MANGA_DETECTOR_SHA256)
    except SystemExit:
        print("    không tải được model detector manga; chương manga sẽ báo thiếu model khi bắt đầu…", flush=True)
    steps.next("Tạo lệnh `manga`" + (" và biểu tượng trên desktop" if WINDOWS else ""))
    shim = install_command(python, target, home)
    note(str(shim))
    if WINDOWS:
        try:
            add_shortcuts_windows(python, target)
        except (OSError, subprocess.CalledProcessError) as exc:
            note(f"không tạo được biểu tượng ({exc}); vẫn mở app bằng lệnh `manga`")
    write_marker(target, home, uv, done=True)
    elapsed = steps.elapsed()
    print(f"\n{paint(f'{TICK} Đã cài Manga Translator {app_version(target)} sau {elapsed}', '1;32')}")
    opening = ("bấm đúp biểu tượng Manga Translator trên desktop, hoặc gõ  manga  trong terminal mới" if WINDOWS
               else "mở một terminal MỚI rồi gõ  manga")
    for label, text in (("Mở app", opening), ("Cập nhật", "manga update"), ("Thư mục", str(target))):
        print(f"  {paint(f'{label:<9}', '2')} {text}")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        name = Path(str(exc.cmd[0])).name if exc.cmd else "?"
        sys.exit(f"\nBước vừa rồi bị lỗi ({name}, mã {exc.returncode}). Chạy lại lệnh cài; "
                 "nếu vẫn lỗi, gửi đoạn chữ phía trên để được hỗ trợ.")
    except KeyboardInterrupt:
        sys.exit("\nĐã dừng. Chạy lại lệnh cài để tiếp tục từ chỗ dở.")
