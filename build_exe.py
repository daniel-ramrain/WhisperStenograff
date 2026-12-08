"""
Build WhisperStenograff.exe launcher using PyInstaller.

The exe only contains the bootstrap logic (launcher.py) — it does NOT bundle
PyTorch, whisperX, or any heavy dependencies. Those are installed at runtime
into the whisperx-env/ venv. All other source files (app.py, transcribe.py,
cli_anim.py, paths.py, ui/) are loaded as plain .py at runtime, so changing
them does NOT require rebuilding the exe — only changes to launcher.py do.

Usage:
    pip install pyinstaller
    python build_exe.py

Output:
    WhisperStenograff.exe (~5-8 MB) in the project root
"""

import os
import subprocess
import sys
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP_NAME = "WhisperStenograff"
ICON = ROOT / "assets" / "launcher.ico"


def main():
    print(f"Building {APP_NAME}.exe...")

    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--onefile",
        "--name", APP_NAME,
        "--console",
        "--clean",
        "--distpath", str(ROOT / "dist"),
        "--workpath", str(ROOT / "build_temp"),
        "--specpath", str(ROOT / "build_temp"),
    ]
    if ICON.exists():
        cmd += ["--icon", str(ICON)]
    else:
        print(f"WARNING: icon not found at {ICON}, building without it.")
    cmd.append(str(ROOT / "launcher.py"))

    scratch = ROOT / "tmp" / "build"
    scratch.mkdir(parents=True, exist_ok=True)
    build_env = dict(os.environ, TMP=str(scratch), TEMP=str(scratch), TMPDIR=str(scratch),
                     PYINSTALLER_CONFIG_DIR=str(scratch / "pyinstaller"))
    result = subprocess.run(cmd, cwd=str(ROOT), env=build_env)
    if result.returncode != 0:
        print("Build failed!")
        sys.exit(1)

    exe_path = ROOT / "dist" / f"{APP_NAME}.exe"
    target = ROOT / f"{APP_NAME}.exe"
    if exe_path.exists():
        shutil.copy2(exe_path, target)
        print(f"\nSuccess! Copied to: {target}")
        print(f"Size: {target.stat().st_size / 1024 / 1024:.1f} MB")

    # Cleanup
    for d in ["build_temp", "dist"]:
        p = ROOT / d
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)

    print(f"\nDone! Double-click {APP_NAME}.exe to launch.")


if __name__ == "__main__":
    main()
