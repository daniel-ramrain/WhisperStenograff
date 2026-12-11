"""Install the pinned private CPython runtime without a system Python or network pip."""
import ctypes
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

from windows_paths import windows_long_path

PIP_SCRATCH_PREFIX = "setup-runtime-"


def check_runtime_workdir(root):
    """CreateProcessW requires space for a trailing separator and a NUL in MAX_PATH."""
    if os.name == "nt":
        # TemporaryDirectory on the pinned CPython appends eight characters.
        cwd = windows_long_path(root) / (PIP_SCRATCH_PREFIX + "00000000")
        if len(str(cwd).encode("utf-16-le")) // 2 + 2 > 260:
            raise OSError("Путь к папке установки слишком длинный для запуска Python в Windows. "
                          "Выберите папку ближе к корню диска, например D:\\Stenograff.")


class RuntimeCommandError(RuntimeError):
    """Keep the wizard message short and preserve subprocess output for the local log."""

    def __init__(self, installing, status, output):
        stage = "Установка пакетов Python" if installing else "Проверка библиотек движка"
        lines = [line.strip() for line in output.splitlines() if line.strip()]
        cause = next((line for line in reversed(lines)
                      if re.match(r"(ERROR:|[\w.]+(?:Error|Exception):)", line, re.I)), "")
        if "[Errno 22]" in cause or "[WinError 123]" in cause:
            reason = "Windows отклонила путь к файлу."
        elif "[Errno 28]" in cause or "[WinError 112]" in cause:
            reason = "На диске закончилось свободное место."
        elif "[WinError 1455]" in cause or "[WinError 8]" in cause or "MemoryError" in cause:
            reason = "Windows не хватило памяти. Освободите память и продолжите установку."
        elif cause:
            reason = cause.removeprefix("ERROR:").strip()
            if len(reason) > 180:
                reason = reason[:179] + "…"
        else:
            reason = f"Процесс завершился с кодом {status}."
        super().__init__(f"{stage}. {reason} Подробности в журнале установки.")
        self.diagnostic = f"{stage} · код выхода {status}\n{output.rstrip()}"


def _configuration(assets, backend):
    if backend not in ("cpu", "cuda"):
        raise ValueError(f"Unknown backend {backend}")
    data = json.loads((assets / "runtime-manifest.json").read_text(encoding="utf-8"))
    if data["format"] != 1:
        raise ValueError("Unsupported runtime manifest")
    return data["python"], data["common"] + data[backend]


def runtime_files(assets, backend):
    """Network resources for the chosen runtime. Bundled wheels need no download."""
    python, wheels = _configuration(Path(assets), backend)
    return [python, *[wheel for wheel in wheels if wheel["url"]]]


def _extract_python(archive, destination):
    destination.mkdir()
    with tarfile.open(archive, mode="r|gz") as source:
        for entry in source:
            path = PurePosixPath(entry.name)
            if path.parts[:1] != ("python",) or ".." in path.parts or any(
                ":" in part or "\\" in part for part in path.parts
            ):
                raise ValueError(f"Некорректный путь в архиве Python: {entry.name}")
            result = destination.joinpath(*path.parts[1:])
            if entry.isdir():
                result.mkdir(parents=True, exist_ok=True)
                continue
            if not entry.isfile():
                raise ValueError(f"Неподдерживаемый тип файла: {entry.name}")
            result.parent.mkdir(parents=True, exist_ok=True)
            with source.extractfile(entry) as src, result.open("xb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)


def _bundled_wheel(assets, spec):
    path = assets / spec["filename"]
    with path.open("rb") as stream:
        if path.stat().st_size != spec["size"] or hashlib.file_digest(stream, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError("Нарушена целостность встроенного компонента " + path.name)
    return path


def _start(command, env, cwd, out):
    # Frozen Windows processes pass their private DLL directory to children.
    # An external CPython must resolve DLLs from its own distribution.
    options = dict(cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if os.name != "nt" or not getattr(sys, "frozen", False):
        return subprocess.Popen(command, **options)
    kernel = ctypes.windll.kernel32
    buf = ctypes.create_unicode_buffer(32768)
    kernel.GetDllDirectoryW(len(buf), buf)
    kernel.SetDllDirectoryW(None)
    try:
        return subprocess.Popen(command, **options)
    finally:
        kernel.SetDllDirectoryW(buf.value or None)


_PORTABLE_WINDOWS_PIP = r"""
import sys
from pip._internal.cli.main import main
from pip._internal.operations.install import wheel

# These are the wheel hooks of the pip bundled in our pinned private Python.
# Keep raw #!python scripts byte-for-byte, including their RECORD checksums.
# Rewriting them would embed the staging directory and make pip reopen a path
# like site-packages/../../Scripts/pygrun, invalid with a Windows device prefix.
wheel.fix_script = lambda path: False
# distlib resolves this token from the generated .exe after setup moves runtime.
wheel.PipScriptMaker.executable = r"<launcher_dir>\..\python.exe"
raise SystemExit(main(sys.argv[1:]))
"""


def _run(python, arguments, temporary, runtime, log, heartbeat):
    env = dict(os.environ)
    env.update(TEMP=str(temporary), TMP=str(temporary), TMPDIR=str(temporary),
               HF_HOME=str(temporary / "hf"), TORCH_HOME=str(temporary / "torch"),
               MPLCONFIGDIR=str(temporary / "matplotlib"), HF_HUB_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", PYANNOTE_METRICS_ENABLED="false",
               PIP_CONFIG_FILE=os.devnull, OMP_NUM_THREADS="1")
    if os.name == "nt":
        windir = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        env["PATH"] = os.pathsep.join(map(str, (runtime, runtime / "DLLs", windir / "System32", windir)))
    with log.open("ab") as output:
        command_start = output.tell()
        child_arguments = arguments
        if os.name == "nt" and arguments[:2] == ["-m", "pip"]:
            child_arguments = ["-c", _PORTABLE_WINDOWS_PIP, *arguments[2:]]
        child = _start([str(python), "-I", "-B", "-X", "utf8", *child_arguments], env, temporary, output)
        try:
            while True:
                try:
                    status = child.wait(timeout=1)
                    break
                except subprocess.TimeoutExpired:
                    heartbeat()
        except BaseException:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            raise
        if status != 0:
            with log.open("rb") as recorded:
                recorded.seek(command_start)
                diagnostic = recorded.read().decode("utf-8", errors="replace")
            raise RuntimeCommandError(arguments[:2] == ["-m", "pip"], status, diagnostic)


def _prepare_native_libraries(runtime, backend):
    site = runtime / "Lib" / "site-packages"
    # The Qt wheel includes redistributable MSVC libraries. Put these next to
    # python.exe so dependencies such as torch can load on a fresh Windows.
    for name in ("msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll",
                 "msvcp140_codecvt_ids.dll", "concrt140.dll", "vcomp140.dll"):
        dest = runtime / name
        if not dest.exists():
            shutil.copyfile(site / "PySide6" / name, dest)
    if backend == "cuda":
        # CTranslate2 loads cuBLAS and cuDNN dynamically. The wheel-provided
        # directories must resolve relative to the installed interpreter after
        # the setup stage is moved into its final directory.
        source = """import os
import sys

_torch_lib = os.path.join(sys.prefix, "Lib", "site-packages", "torch", "lib")
os.environ["PATH"] = _torch_lib + os.pathsep + os.environ.get("PATH", "")
_dll_directory_handle = os.add_dll_directory(_torch_lib)
"""
        (site / "stenograff_dll_paths.py").write_text(source, encoding="ascii")
        (site / "stenograff_dll_paths.pth").write_text("import stenograff_dll_paths\n", encoding="ascii")


def install_runtime(root, backend, assets, fetch, progress, *, packages_done=None):
    """Populate an installer-owned empty stage. fetch verifies remote sizes and hashes."""
    root = windows_long_path(Path(root).resolve())
    check_runtime_workdir(root)
    assets = windows_long_path(Path(assets).resolve())
    runtime = root / "runtime"
    archive, wheels = _configuration(assets, backend)
    if runtime.exists():
        raise FileExistsError(f"Для установки нужна пустая папка: {runtime}")
    root.mkdir(exist_ok=True, parents=True)
    python_archive = fetch(archive["url"], archive["filename"], archive["size"], archive["sha256"])
    progress("Распаковываем Python в выбранную папку…")
    _extract_python(python_archive, runtime)
    python = runtime / "python.exe"
    if not python.is_file() or not (runtime / "pythonw.exe").is_file():
        raise FileNotFoundError("Не найден интерпретатор внутри комплекта Python.")

    # pip needs real wheel filenames, even if the download cache uses content hashes.
    with tempfile.TemporaryDirectory(prefix=PIP_SCRATCH_PREFIX, dir=root) as work:
        scratch = Path(work)
        wheel_paths = []
        for spec in wheels:
            name = spec["filename"]
            if Path(name).name != name or not name.endswith(".whl"):
                raise ValueError("Некорректное имя wheel в каталоге компонентов.")
            if spec["url"]:
                source = Path(fetch(spec["url"], name, spec["size"], spec["sha256"]))
            else:
                source = _bundled_wheel(assets, spec)
            link = scratch / name
            try:
                os.link(source, link)
            except OSError:
                shutil.copyfile(source, link)
            wheel_paths.append(link)

        # A requirements file avoids Windows' process command-line length limit.
        wheel_list = scratch / "wheels.txt"
        wheel_list.write_text("\n".join("./" + p.name for p in wheel_paths) + "\n", encoding="utf-8")
        log = scratch / "runtime.log"
        installing = "Устанавливаем проверенные компоненты распознавания…"
        progress(installing)
        # pip writes INSTALLER after it has copied a wheel and created its scripts.
        site = runtime / "Lib" / "site-packages"
        expected = {"-".join(p.name.split("-")[:2]).casefold() + ".dist-info" for p in wheel_paths}

        def installing_progress():
            if packages_done is None:
                progress(installing)
            else:
                count = sum(marker.parent.name.casefold() in expected for marker in site.glob("*.dist-info/INSTALLER"))
                packages_done(count, len(expected))

        _run(python, ["-m", "pip", "--isolated", "install", "--no-index", "--no-deps",
                      "--no-compile", "--no-cache-dir", "--disable-pip-version-check",
                      "--no-warn-script-location", "-r", wheel_list.name], scratch, runtime, log,
             installing_progress)
        _prepare_native_libraries(runtime, backend)
        checking = "Проверяем библиотеки движка и интерфейса…"
        progress(checking)
        verify = ("import torch,torchaudio,torchvision,ctranslate2,whisperx;"
                  "from PySide6 import QtCore,QtWidgets,QtMultimedia;"
                  f"assert torch.__version__ == '2.8.0+{'cpu' if backend == 'cpu' else 'cu126'}'")
        if backend == "cuda":
            # The CUDA build also works on CPU-only PCs. Select GPU for the first run only
            # when the actual installed torch and CTranslate2 both support it on this host.
            verify += ("\nfrom pathlib import Path\n"
                       "if torch.cuda.is_available():\n"
                       "    try:\n"
                       "        if 'float16' in ctranslate2.get_supported_compute_types('cuda'):\n"
                       "            Path('gpu-ready').touch()\n"
                       "    except (RuntimeError, ValueError):\n"
                       "        pass\n")
        # A DLL import can fail temporarily (e.g. low virtual memory). Treat
        # this like a pip failure so verified downloads survive a retry.
        _run(python, ["-c", verify], scratch, runtime, log, lambda: progress(checking))
        return "cuda" if (scratch / "gpu-ready").is_file() else "cpu"
