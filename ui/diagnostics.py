"""Diagnostics: environment snapshot and a one-click support bundle.

`collect_environment_text()` gathers everything useful for debugging a user's
issue (OS, GPU/driver, package versions, ffmpeg). `build_diagnostics_zip()`
packs the logs + a masked config + that snapshot into a single zip to attach to
a bug report.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = ROOT / "logs"
CONFIG_PATH = ROOT / "config.json"

_PACKAGES = [
    "torch", "torchaudio", "torchvision", "whisperx", "pyannote.audio",
    "ctranslate2", "faster-whisper", "transformers", "PySide6", "numpy",
    "python-docx",
]


def _run(cmd: list[str], timeout: int = 6) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return (proc.stdout or proc.stderr or "").strip()


def _nvidia_driver() -> str:
    out = _run(["nvidia-smi", "--query-gpu=driver_version,name",
                "--format=csv,noheader"])
    return out.splitlines()[0] if out else "n/a"


def _ffmpeg_info() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        return "не найден в PATH"
    first = _run([exe, "-version"]).splitlines()
    return f"{exe} | {first[0] if first else '?'}"


def _cuda_info() -> str:
    from ui.hardware import get_memory_info
    gpu = get_memory_info()
    if not gpu.cuda_available:
        return "CPU only"
    torch = sys.modules.get("torch")
    runtime = getattr(getattr(torch, "version", None), "cuda", None)
    suffix = f", runtime CUDA={runtime}" if runtime else ""
    capacity = f", {gpu.vram_total_gb:.1f} ГБ" if gpu.vram_total_gb else ""
    return f"{gpu.gpu_name or 'NVIDIA CUDA'}{capacity}{suffix}"


def collect_environment_text() -> str:
    """A best-effort, multi-line environment snapshot. Never raises."""
    lines: list[str] = []

    def add(label: str, fn):
        try:
            lines.append(f"{label}: {fn()}")
        except Exception as exc:
            lines.append(f"{label}: n/a ({type(exc).__name__}: {exc})")

    add("Время", lambda: datetime.now().isoformat(timespec="seconds"))
    add("ОС", lambda: platform.platform())
    if sys.platform == "win32":
        add("Windows build", lambda: str(sys.getwindowsversion()))
    add("Python", lambda: sys.version.replace("\n", " "))
    add("Исполняемый файл", lambda: sys.executable)

    add("GPU/CUDA", _cuda_info)
    add("Драйвер NVIDIA", _nvidia_driver)
    add("torch", lambda: version("torch"))

    add("Медиа-бэкенд Qt", lambda: os.environ.get("QT_MEDIA_BACKEND",
                                                  "(по умолчанию: ffmpeg)"))
    add("ffmpeg", _ffmpeg_info)
    add("ffprobe", lambda: shutil.which("ffprobe") or "не найден в PATH")

    lines.append("Пакеты:")
    for pkg in _PACKAGES:
        try:
            lines.append(f"  {pkg}=={version(pkg)}")
        except Exception:
            lines.append(f"  {pkg}: не установлен")

    add("Свободно на диске (ГБ)",
        lambda: round(shutil.disk_usage(ROOT).free / 1e9, 1))
    add("models-cache", lambda: str(ROOT / "models-cache"))

    return "\n".join(lines)


def _masked_config() -> str | None:
    if not CONFIG_PATH.exists():
        return None
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    if data.get("hf_token"):
        data["hf_token"] = "***masked***"
    return json.dumps(data, ensure_ascii=False, indent=2)


def build_diagnostics_zip(dest: Path) -> Path:
    """Pack logs + masked config + environment snapshot into a zip at `dest`."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        logs = [(LOGS_DIR / name, f"logs/{name}") for name in ("app.log", "crash.log", "install.log")]
        logs.append((ROOT / ".whisperstenograff-setup" / "install.log", "logs/setup-wizard.log"))
        for p, archive_name in logs:
            if p.exists():
                try:
                    z.write(p, archive_name)
                except OSError as exc:
                    logger.debug("Не удалось добавить %s: %s", p.name, exc)
        masked = _masked_config()
        if masked is not None:
            z.writestr("config.json", masked)
        z.writestr("environment.txt", collect_environment_text())
    return dest


def default_zip_name() -> str:
    return f"whisperstenograff-diag-{datetime.now():%Y%m%d-%H%M%S}.zip"
