"""
WhisperStenograff Launcher.

Bootstraps Python venv, installs deps, then launches the GUI.
Uses only stdlib so it can run from a fresh PyInstaller-built EXE.

Design goals:
  - All temp/cache redirected to project folder (never C: drive)
  - Step markers allow resuming after interrupted install
  - Full logging to install.log for debugging crashes
  - Window never closes silently on error
"""

import os
import sys
import shutil
import subprocess
import time
import traceback
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

# When frozen by PyInstaller the exe runs from a temp dir; make sure the
# sibling cli_anim.py (next to the exe) is importable so the install
# animation works even if it was not bundled.
if getattr(sys, "frozen", False):
    sys.path.insert(0, str(Path(sys.executable).resolve().parent))

try:
    from cli_anim import CliAnimator
except Exception:  # pragma: no cover - animation is optional
    CliAnimator = None


def _resolve_root() -> Path:
    """Get the folder where the EXE/script lives, even when frozen."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


ROOT = _resolve_root()
VENV_DIR = ROOT / "whisperx-env"
VENV_PYTHON = VENV_DIR / "Scripts" / "python.exe"
VENV_PYTHONW = VENV_DIR / "Scripts" / "pythonw.exe"
VENV_PIP = VENV_DIR / "Scripts" / "pip.exe"
APP_ENTRY = ROOT / "app.py"
TMP_DIR = ROOT / "tmp"
CACHE_DIR = ROOT / "pip-cache"
MARKERS_DIR = VENV_DIR / ".install_markers"
LOGS_DIR = ROOT / "logs"
LOG_FILE = LOGS_DIR / "install.log"

PYTORCH_INDEX = "https://download.pytorch.org/whl/cu126"
PYTORCH_PKGS = ["torch==2.8.0", "torchaudio==2.8.0", "torchvision==0.23.0"]
# Note: PySide6-Multimedia ships with PySide6, used for the in-app video/audio
# preview. torchcodec is intentionally NOT installed — it needs ffmpeg *shared*
# libraries (most Windows ffmpeg builds are static) and our pipeline decodes
# audio with the ffmpeg executable instead, so torchcodec would only add a
# broken, unused dependency.
MAIN_PKGS = ["whisperx", "PySide6", "python-docx"]
EXTRA_PKGS = ["hf_xet"]

# ffmpeg/ffprobe are required by whisperX (audio decoding) and the duration
# probe. If the user has none on PATH we download a static LGPL build into the
# project so the app works out of the box (no manual ffmpeg install needed).
# BtbN's "latest" is a rolling, stable release tag; the build is self-contained
# (static — just ffmpeg.exe / ffprobe.exe, no extra DLLs).
FFMPEG_DIR = ROOT / "ffmpeg" / "bin"
FFMPEG_URL = ("https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/"
              "ffmpeg-master-latest-win64-lgpl.zip")

# Network resilience for pip: default --timeout=15s kills 3 GB downloads on any
# stall. We force a generous read timeout and let pip resume partial downloads
# (--resume-retries needs pip >= 24.0, which we ensure by upgrading pip first).
PIP_NET_ARGS = [
    "--timeout", "300",
    "--retries", "10",
    "--resume-retries", "20",
]

MIN_FREE_GB = 12

_log_fp = None


def log(msg: str = ""):
    line = f"  [WhisperStenograff] {msg}" if msg else ""
    print(line, flush=True)
    if _log_fp:
        try:
            _log_fp.write(line + "\n")
            _log_fp.flush()
        except Exception:
            pass


def log_raw(msg: str):
    print(msg, flush=True, end="")
    if _log_fp:
        try:
            _log_fp.write(msg)
            _log_fp.flush()
        except Exception:
            pass


def _file_only(msg: str):
    """Write to install.log without touching the console (animation owns it)."""
    if _log_fp:
        try:
            _log_fp.write(msg)
            _log_fp.flush()
        except Exception:
            pass


def pause(msg: str):
    try:
        input(f"\n  {msg}")
    except (EOFError, KeyboardInterrupt):
        pass


def _new_animator(label: str):
    """Indeterminate kitten animation for a long-running step (or None)."""
    if CliAnimator is None:
        return None
    try:
        anim = CliAnimator(enabled=True)
        anim.pulse(label)
        return anim
    except Exception:
        return None


def _stream_process(proc: "subprocess.Popen", label: str):
    """Stream subprocess output: lines scroll above, kitten runs below."""
    anim = _new_animator(label)
    if anim is None:
        # Fallback: plain streaming (no TTY / animation unavailable).
        assert proc.stdout is not None
        for line in proc.stdout:
            log_raw(line)
        proc.wait()
        return

    anim.start()
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            _file_only(line)
            anim.log(line.rstrip("\n"))
        proc.wait()
    finally:
        anim.stop()


def open_log():
    global _log_fp
    try:
        LOGS_DIR.mkdir(exist_ok=True)
        _log_fp = open(LOG_FILE, "a", encoding="utf-8", buffering=1)
        _log_fp.write("\n" + "=" * 60 + "\n")
        _log_fp.write(f"  WhisperStenograff Launcher started {datetime.now()}\n")
        _log_fp.write(f"  ROOT = {ROOT}\n")
        _log_fp.write(f"  frozen = {getattr(sys, 'frozen', False)}\n")
        _log_fp.write("=" * 60 + "\n\n")
        _log_fp.flush()
    except OSError:
        _log_fp = None


def pause_and_exit(code: int):
    log("")
    log(f"Подробный лог: {LOG_FILE}")
    try:
        input("\nНажмите Enter для выхода...")
    except (EOFError, KeyboardInterrupt):
        pass
    sys.exit(code)


def free_gb(path: Path) -> float:
    try:
        usage = shutil.disk_usage(str(path))
        return usage.free / (1024 ** 3)
    except OSError:
        return -1.0


def check_disk_space() -> bool:
    free = free_gb(ROOT)
    if free < 0:
        log(f"ВНИМАНИЕ: не удалось определить свободное место на {ROOT.drive}")
        return True
    log(f"Свободно на {ROOT.drive}: {free:.1f} ГБ (нужно минимум {MIN_FREE_GB} ГБ)")
    if free < MIN_FREE_GB:
        log("")
        log(f"ОШИБКА: недостаточно места для установки.")
        log(f"Освободите минимум {MIN_FREE_GB - free:.1f} ГБ на диске {ROOT.drive}")
        return False
    return True


def ensure_ffmpeg() -> bool:
    """Make sure ffmpeg/ffprobe are available, downloading them if needed.

    whisperX decodes audio via the `ffmpeg` executable and the GUI reads
    durations via `ffprobe`. If neither is on PATH nor already in the project,
    fetch a static LGPL build into ROOT/ffmpeg/bin so the app works without any
    manual setup. Falls back to a clear warning if the download fails.
    """
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        log("ffmpeg/ffprobe найдены в PATH.")
        return True

    local_ffmpeg = FFMPEG_DIR / "ffmpeg.exe"
    local_ffprobe = FFMPEG_DIR / "ffprobe.exe"
    if local_ffmpeg.exists() and local_ffprobe.exists():
        log(f"ffmpeg найден в папке проекта: {FFMPEG_DIR}")
        return True

    log("")
    log("ffmpeg не найден — скачиваю автоматически (~80 МБ, разово)...")
    try:
        _download_ffmpeg()
    except Exception as exc:
        log(f"Не удалось скачать ffmpeg автоматически: {exc}")
        log("Установите ffmpeg вручную (https://ffmpeg.org/download.html) "
            "и добавьте в PATH, затем перезапустите.")
        return False

    if local_ffmpeg.exists():
        log(f"ffmpeg установлен в {FFMPEG_DIR}")
        return True
    log("ВНИМАНИЕ: не удалось подготовить ffmpeg.")
    return False


def _download_ffmpeg() -> None:
    """Download and extract ffmpeg.exe + ffprobe.exe into FFMPEG_DIR."""
    import urllib.request
    import zipfile

    TMP_DIR.mkdir(exist_ok=True)
    zip_path = TMP_DIR / "ffmpeg-download.zip"
    log(f"  Источник: {FFMPEG_URL}")
    urllib.request.urlretrieve(FFMPEG_URL, zip_path)

    FFMPEG_DIR.mkdir(parents=True, exist_ok=True)
    extracted = set()
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            if name.endswith("/"):
                continue
            parts = name.replace("\\", "/").split("/")
            # Pull everything that lives in a 'bin' folder (exes + any DLLs for
            # shared builds), flattened into FFMPEG_DIR.
            if "bin" in parts[:-1]:
                base = parts[-1]
                with archive.open(name) as src, open(FFMPEG_DIR / base, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted.add(base)
    try:
        zip_path.unlink()
    except OSError:
        pass

    missing = {"ffmpeg.exe", "ffprobe.exe"} - extracted
    if missing:
        raise RuntimeError(f"в архиве не найдены: {', '.join(sorted(missing))}")


def find_system_python() -> str | None:
    for cmd in ["python", "python3", "py -3"]:
        try:
            parts = cmd.split()
            r = subprocess.run(
                [*parts, "--version"],
                capture_output=True, text=True, timeout=10,
            )
            if r.returncode == 0 and "Python 3" in r.stdout:
                log(f"  {cmd} -> {r.stdout.strip()}")
                return cmd
        except (FileNotFoundError, subprocess.TimeoutExpired) as e:
            log(f"  {cmd} -> {e.__class__.__name__}")
            continue
    return None


def redirect_all_temp():
    """Force every temp/cache/model path to the project folder."""
    TMP_DIR.mkdir(exist_ok=True)
    CACHE_DIR.mkdir(exist_ok=True)
    models = ROOT / "models-cache"
    hf = models / "huggingface"
    torch_home = models / "torch"
    for p in (models, hf, torch_home):
        p.mkdir(parents=True, exist_ok=True)

    overrides = {
        "TMPDIR": str(TMP_DIR),
        "TEMP": str(TMP_DIR),
        "TMP": str(TMP_DIR),
        "PIP_CACHE_DIR": str(CACHE_DIR),
        "PIP_BUILD": str(TMP_DIR / "pip-build"),
        "PIP_NO_INPUT": "1",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        # Keep these in sync with paths.py so models live in the project folder.
        "HF_HOME": str(hf),
        "HF_HUB_CACHE": str(hf / "hub"),
        "HUGGINGFACE_HUB_CACHE": str(hf / "hub"),
        "TRANSFORMERS_CACHE": str(hf),
        "TORCH_HOME": str(torch_home),
        "CUDA_CACHE_PATH": str(models / "cuda"),
        "XDG_CACHE_HOME": str(models),
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "PYANNOTE_METRICS_ENABLED": "false",
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
    }
    for k, v in overrides.items():
        os.environ[k] = v
    log("Все временные файлы и модели будут идти в папку проекта:")
    log(f"  TMP = {TMP_DIR}")
    log(f"  pip-cache = {CACHE_DIR}")
    log(f"  models = {models}")


def step_done(name: str) -> bool:
    return (MARKERS_DIR / name).exists()


def mark_step(name: str):
    MARKERS_DIR.mkdir(parents=True, exist_ok=True)
    (MARKERS_DIR / name).touch()


def run_pip(args: list[str], desc: str, check: bool = True) -> int:
    log(f"{desc}...")
    cmd = [str(VENV_PIP)] + args + [f"--cache-dir={CACHE_DIR}", "--no-input"]
    # Network-tolerant flags only make sense for download-heavy subcommands.
    if args and args[0] in ("install", "download", "wheel"):
        cmd += PIP_NET_ARGS
    log(f"  $ {' '.join(cmd)}")

    scratch = TMP_DIR / "installer"
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="pip-", dir=scratch, ignore_cleanup_errors=True) as work:
        env = dict(os.environ, TMP=work, TEMP=work, TMPDIR=work, PIP_BUILD=str(Path(work) / "build"))
        with subprocess.Popen(
            cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1, env=env,
        ) as proc:
            _stream_process(proc, desc)

    if check and proc.returncode != 0:
        log("")
        log(f"ОШИБКА: {desc} (код {proc.returncode})")
        free = free_gb(ROOT)
        log(f"  Свободно сейчас: {free:.1f} ГБ")
        log("  Если это сетевой таймаут (read timed out / ReadTimeoutError) —")
        log("  просто перезапустите EXE: pip продолжит докачку с того же места.")
        return proc.returncode
    return 0


def run_cmd(args: list[str], desc: str) -> int:
    log(f"{desc}...")
    log(f"  $ {' '.join(args)}")
    proc = subprocess.Popen(
        args, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    _stream_process(proc, desc)
    if proc.returncode != 0:
        log(f"ОШИБКА: {desc} (код {proc.returncode})")
    return proc.returncode


def create_venv(python_cmd: str) -> bool:
    log("Создание виртуального окружения...")
    parts = python_cmd.split()
    rc = run_cmd([*parts, "-m", "venv", str(VENV_DIR)], "venv create")
    if rc != 0:
        return False
    if not VENV_PYTHON.exists():
        log(f"ОШИБКА: venv создан, но {VENV_PYTHON} не найден")
        return False
    return True


def check_torch_cuda() -> bool:
    if not VENV_PYTHON.exists():
        return False
    r = subprocess.run(
        [str(VENV_PYTHON), "-c",
         "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    return r.returncode == 0 and "cuda" in r.stdout


def install_dependencies() -> bool:
    log("")
    log("=" * 50)
    log("  Установка зависимостей")
    log("=" * 50)

    # Make sure venv pip supports --resume-retries (pip >= 24.0). This also
    # gives us the latest network stack with better retry behaviour. We do not
    # mark this as a step — it is cheap and idempotent.
    if not step_done("pip_upgrade"):
        rc = run_pip(
            ["install", "--upgrade", "pip"],
            "Шаг 0/4 — обновление pip (для устойчивой докачки)",
            check=False,
        )
        if rc == 0:
            mark_step("pip_upgrade")

    if not step_done("pytorch"):
        if free_gb(ROOT) < 6:
            log("ОШИБКА: для PyTorch нужно минимум 6 ГБ. Освободите диск.")
            return False
        rc = run_pip(
            ["install", *PYTORCH_PKGS, "--index-url", PYTORCH_INDEX],
            "Шаг 1/4 — PyTorch с CUDA 12.6 (~3 ГБ загрузки)",
        )
        if rc != 0:
            return False
        mark_step("pytorch")
        log("  Шаг 1/4 готов\n")
    else:
        log("Шаг 1/4 — PyTorch уже установлен, пропускаю")

    if not step_done("main"):
        rc = run_pip(
            ["install", *MAIN_PKGS],
            "Шаг 2/4 — whisperX + PySide6 + python-docx",
        )
        if rc != 0:
            return False
        mark_step("main")
        log("  Шаг 2/4 готов\n")
    else:
        log("Шаг 2/4 — основные пакеты уже установлены, пропускаю")

    if not step_done("pytorch_fix"):
        if not check_torch_cuda():
            log("PyTorch CUDA был заменён CPU-версией, восстанавливаю...")
            rc = run_pip(
                ["install", *PYTORCH_PKGS, "--index-url", PYTORCH_INDEX,
                 "--force-reinstall", "--no-deps"],
                "Шаг 3/4 — восстановление PyTorch CUDA",
            )
            if rc != 0:
                return False
        else:
            log("Шаг 3/4 — PyTorch CUDA в порядке")
        mark_step("pytorch_fix")
        log("  Шаг 3/4 готов\n")
    else:
        log("Шаг 3/4 — проверка PyTorch CUDA уже выполнена")

    if not step_done("extras"):
        run_pip(
            ["install", *EXTRA_PKGS],
            "Шаг 4/4 — hf_xet, torchcodec (необязательно)",
            check=False,
        )
        mark_step("extras")
        log("  Шаг 4/4 готов\n")
    else:
        log("Шаг 4/4 — доп. пакеты уже установлены")

    log("")
    log("Все зависимости установлены!")
    return True


def find_exe_path() -> Path | None:
    """Where the launcher EXE actually is on disk (or the .py if not frozen)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve()
    exe_candidate = ROOT / "WhisperStenograff.exe"
    if exe_candidate.exists():
        return exe_candidate
    return None


def desktop_shortcut_path() -> Path | None:
    desktop = os.environ.get("USERPROFILE")
    if not desktop:
        return None
    return Path(desktop) / "Desktop" / "WhisperStenograff.lnk"


def project_shortcut_path() -> Path:
    """A shortcut sitting right inside the project folder, so it is obvious
    what to double-click after the install finishes."""
    return ROOT / "Запустить WhisperStenograff.lnk"


UNINSTALL_BAT = ROOT / "uninstall.bat"
UNINSTALL_ICON = ROOT / "assets" / "launcher.ico"


def uninstall_project_shortcut_path() -> Path:
    return ROOT / "Удалить WhisperStenograff.lnk"


def uninstall_desktop_shortcut_path() -> Path | None:
    desktop = os.environ.get("USERPROFILE")
    if not desktop:
        return None
    return Path(desktop) / "Desktop" / "Удалить WhisperStenograff.lnk"


def _make_shortcut(
    shortcut: Path,
    target: Path,
    icon: Path | None = None,
    description: str = "WhisperStenograff — транскрибация аудио и видео",
    minimized: bool = False,
) -> bool:
    """Create/refresh a single .lnk pointing at the given target."""
    icon_loc = icon if icon and icon.exists() else target
    window_style = 7 if minimized else 1
    ps_script = (
        f'$WshShell = New-Object -ComObject WScript.Shell; '
        f'$Shortcut = $WshShell.CreateShortcut("{shortcut}"); '
        f'$Shortcut.TargetPath = "{target}"; '
        f'$Shortcut.WorkingDirectory = "{target.parent}"; '
        f'$Shortcut.IconLocation = "{icon_loc}"; '
        f'$Shortcut.WindowStyle = {window_style}; '
        f'$Shortcut.Description = "{description}"; '
        f'$Shortcut.Save()'
    )
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
            capture_output=True, text=True, timeout=15,
        )
        if result.returncode == 0 and shortcut.exists():
            log(f"Ярлык создан: {shortcut}")
            return True
        log(f"Не удалось создать ярлык {shortcut.name}. {result.stderr.strip()}")
        return False
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        log(f"Ошибка PowerShell при создании ярлыка: {e}")
        return False


def create_shortcuts():
    """Create launch shortcuts in the project folder and on the Desktop so the
    user always knows what to run. Idempotent — skips ones that already exist."""
    target = find_exe_path()
    if not target or not target.exists():
        log("Ярлыки не создаю: WhisperStenograff.exe не найден рядом с проектом.")
        return

    log("")
    log("=" * 50)
    log("  Ярлыки для запуска")
    log("=" * 50)

    project_lnk = project_shortcut_path()
    if project_lnk.exists():
        log(f"Ярлык в папке проекта уже есть: {project_lnk.name}")
    else:
        _make_shortcut(project_lnk, target)

    desktop_lnk = desktop_shortcut_path()
    if desktop_lnk is None:
        log("Не удалось определить путь к рабочему столу — пропускаю ярлык на столе.")
    elif desktop_lnk.exists():
        log("Ярлык на рабочем столе уже есть.")
    else:
        _make_shortcut(desktop_lnk, target)

    _create_uninstall_shortcuts()

    log("Запускать WhisperStenograff: двойной клик по ярлыку (в папке проекта или на рабочем столе).")


def _create_uninstall_shortcuts():
    """Create 'Удалить WhisperStenograff' shortcuts pointing at uninstall.bat."""
    if not UNINSTALL_BAT.exists():
        log("Скрипт удаления uninstall.bat не найден — ярлык деинсталляции пропускаю.")
        return

    desc = "Полностью удалить WhisperStenograff (папка, кэш, модели и ярлыки)"

    project_lnk = uninstall_project_shortcut_path()
    if project_lnk.exists():
        log(f"Ярлык удаления в папке проекта уже есть: {project_lnk.name}")
    else:
        _make_shortcut(project_lnk, UNINSTALL_BAT, icon=UNINSTALL_ICON,
                       description=desc, minimized=True)

    desktop_lnk = uninstall_desktop_shortcut_path()
    if desktop_lnk is None:
        log("Не удалось определить путь к рабочему столу — ярлык удаления на столе пропускаю.")
    elif desktop_lnk.exists():
        log("Ярлык удаления на рабочем столе уже есть.")
    else:
        _make_shortcut(desktop_lnk, UNINSTALL_BAT, icon=UNINSTALL_ICON,
                       description=desc, minimized=True)


def verify_cuda() -> bool:
    log("Проверка GPU...")
    r = subprocess.run(
        [str(VENV_PYTHON), "-c",
         "import torch; "
         "print('CUDA:', torch.cuda.is_available()); "
         "print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    log_raw(r.stdout)
    if r.stderr:
        log_raw(r.stderr)
    return "CUDA: True" in r.stdout


def launch_app_detached():
    """Start the GUI as an independent process so the console can close."""
    py = VENV_PYTHONW if VENV_PYTHONW.exists() else VENV_PYTHON
    creationflags = 0
    if sys.platform == "win32":
        DETACHED_PROCESS = 0x00000008
        CREATE_NEW_PROCESS_GROUP = 0x00000200
        creationflags = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    try:
        return subprocess.Popen(
            [str(py), str(APP_ENTRY)],
            cwd=str(ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            creationflags=creationflags,
            close_fds=True,
        )
    except Exception as exc:
        log(f"ОШИБКА запуска приложения: {exc}")
        return None


def main():
    open_log()

    print()
    print("=" * 50)
    print("  WhisperStenograff — Запуск")
    print("=" * 50)
    print()

    log(f"Папка проекта: {ROOT}")
    redirect_all_temp()

    if not check_disk_space():
        pause_and_exit(1)

    all_done = (
        VENV_PYTHON.exists()
        and step_done("pytorch")
        and step_done("main")
        and step_done("pytorch_fix")
        and step_done("extras")
    )

    installed_now = not all_done
    if not all_done:
        if not VENV_PYTHON.exists():
            log("Поиск системного Python...")
            python_cmd = find_system_python()
            if not python_cmd:
                log("")
                log("ОШИБКА: Python 3 не найден.")
                log("Установите Python 3.10+ с https://www.python.org/downloads/")
                log("При установке поставьте галочку 'Add to PATH'.")
                pause_and_exit(1)
            if not create_venv(python_cmd):
                pause_and_exit(1)

        if not install_dependencies():
            log("")
            log("Установка не завершена.")
            log("Перезапустите EXE — она продолжится с места остановки.")
            pause_and_exit(1)

        verify_cuda()
        log("")

    if not APP_ENTRY.exists():
        log(f"ОШИБКА: не найден файл приложения {APP_ENTRY}")
        pause_and_exit(1)

    ensure_ffmpeg()

    create_shortcuts()

    log("Запуск WhisperStenograff...")
    proc = launch_app_detached()
    if proc is None:
        pause_and_exit(1)

    # Health-check: if the GUI crashes on startup, surface it instead of
    # closing the console silently.
    time.sleep(3)
    rc = proc.poll()
    if rc is not None and rc != 0:
        log("")
        log(f"ОШИБКА: приложение завершилось сразу (код {rc}).")
        log("Подробности: logs/app.log и logs/crash.log")
        log("Если проблема в пакетах — удалите папку whisperx-env и запустите EXE заново.")
        pause_and_exit(rc)

    log("WhisperStenograff запущен в отдельном окне.")
    if installed_now:
        pause("Установка завершена! Нажмите Enter, чтобы закрыть это окно "
              "(приложение продолжит работу).")
    sys.exit(0)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        traceback.print_exc()
        if _log_fp:
            try:
                _log_fp.write("\n=== UNHANDLED EXCEPTION ===\n")
                _log_fp.write(traceback.format_exc())
                _log_fp.flush()
            except Exception:
                pass
        try:
            input("\nПроизошла непредвиденная ошибка. Нажмите Enter для выхода...")
        except (EOFError, KeyboardInterrupt):
            pass
        sys.exit(1)
