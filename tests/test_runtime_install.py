"""The setup runtime can be assembled without a host Python or host pip."""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

import pytest

import runtime_install as runtime
from windows_paths import windows_long_path


def python_tar(path, files):
    with tarfile.open(path, "w:gz") as archive:
        for name, value in files.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(value)
            archive.addfile(entry, io.BytesIO(value))


def test_manifest_covers_cpu_cuda_and_bundled_wheel():
    assets = Path(runtime.__file__).parent / "packaging"
    data = json.loads((assets / "runtime-manifest.json").read_text(encoding="utf-8"))
    for backend, version in (("cpu", "+cpu"), ("cuda", "+cu126")):
        files = runtime.runtime_files(assets, backend)
        assert any(f["filename"].startswith("torch-2.8.0" + version + "-cp311") for f in files)
        assert all(f["size"] > 0 and len(f["sha256"]) == 64 and f["url"].startswith("https://")
                   for f in files)
        assert len({f["filename"] for f in files}) == len(files)
    for dependency in data["common"]:
        if not dependency["url"]:
            assert runtime._bundled_wheel(assets, dependency).is_file()


def test_rejects_escape_from_python_archive(tmp_path):
    archive = tmp_path / "python.tgz"
    python_tar(archive, {"python/../outside.txt": b"escape"})
    with pytest.raises(ValueError):
        runtime._extract_python(archive, tmp_path / "runtime")
    assert not (tmp_path / "outside.txt").exists()


@pytest.mark.parametrize("checking_fails", [False, True])
def test_offline_pip_uses_stage_relative_named_wheels(tmp_path, monkeypatch, checking_fails):
    stage, assets = tmp_path / "Пример с пробелами", tmp_path / "assets"
    assets.mkdir()
    raw = tmp_path / "python.gz"
    python_tar(raw, {"python/python.exe": b"exe", "python/pythonw.exe": b"exe"})
    cache = tmp_path / "sha-named-cache-item"
    cache.write_bytes(b"wheel")
    name = "example-1-py3-none-any.whl"
    extra = "bundled-1-py3-none-any.whl"
    (assets / extra).write_bytes(b"local")
    sha = hashlib.sha256(b"local").hexdigest()
    data = {"format": 1, "python": {"url": "py", "filename": "python.tar.gz", "size": 1, "sha256": ""},
            "common": [{"url": None, "filename": extra, "size": 5, "sha256": sha}],
            "cpu": [{"url": "wheel", "filename": name, "size": 5, "sha256": ""}]}
    (assets / "runtime-manifest.json").write_text(json.dumps(data), encoding="utf-8")
    commands = []
    counts = []
    def run(python, args, scratch, installed, log, heartbeat):
        heartbeat()
        commands.append(args)
        if "install" in args:
            site = installed / "Lib" / "site-packages"
            for package in ("example-1.dist-info", "unrelated-2.dist-info"):
                metadata = site / package
                metadata.mkdir(parents=True)
                (metadata / "INSTALLER").write_text("pip")
            heartbeat()
            requirements = args[args.index("-r") + 1]
            assert requirements == "wheels.txt"
            paths = (scratch / requirements).read_text(encoding="utf-8").splitlines()
            assert paths == ["./" + extra, "./" + name]
            assert all((scratch / p).is_file() for p in paths)
            assert "--no-index" in args and "--no-deps" in args
        elif checking_fails:
            raise runtime.RuntimeCommandError(False, 1, "OSError: [WinError 1455] paging file")
    monkeypatch.setattr(runtime, "_run", run)
    monkeypatch.setattr(runtime, "_prepare_native_libraries", lambda runtime, backend: None)
    def install():
        return runtime.install_runtime(stage, "cpu", assets,
                                       lambda url, *_: raw if url == "py" else cache, lambda message: None,
                                       packages_done=lambda count, total: counts.append((count, total)))
    if checking_fails:
        with pytest.raises(runtime.RuntimeCommandError, match="Windows не хватило памяти"):
            install()
    else:
        install()
    assert len(commands) == 2
    assert counts == [(0, 2), (1, 2)]
    assert (stage / "runtime/pythonw.exe").is_file()


def test_pause_terminates_runtime_subprocess(tmp_path, monkeypatch):
    from unittest.mock import Mock
    process = Mock()
    process.wait.side_effect = [runtime.subprocess.TimeoutExpired("pip", 1), 0]
    monkeypatch.setattr(runtime, "_start", lambda *_: process)

    def pause():
        raise RuntimeError("pause requested")

    with pytest.raises(RuntimeError, match="pause requested"):
        runtime._run(Path("python"), [], tmp_path, tmp_path, tmp_path / "install.log", pause)
    process.terminate.assert_called_once_with()
    assert process.wait.call_count == 2


@pytest.mark.skipif(os.name != "nt", reason="Windows wheel scripts and extended-length paths")
def test_offline_pip_installs_pygrun_and_relocatable_launcher(tmp_path):
    assets = Path(runtime.__file__).parent / "packaging"
    antlr = next(assets.glob("antlr4_python3_runtime-*.whl"))
    # The outer temporary directory handles cleanup even with Windows MAX_PATH enabled.
    with tempfile.TemporaryDirectory(dir=windows_long_path(tmp_path)) as directory:
        work = Path(directory)
        stage = work / "временный движок"
        stage.mkdir()
        # A tiny standalone Python uses the existing standard library and local packages.
        base = Path(sys.base_prefix)
        dll = f"python{sys.version_info.major}{sys.version_info.minor}.dll"
        for binary in [base / "python.exe", base / dll, *base.glob("vcruntime*.dll")]:
            shutil.copyfile(binary, stage / binary.name)
        (stage / Path(dll).with_suffix("._pth")).write_text(
            f"{base / 'Lib'}\n{base / 'DLLs'}\nLib/site-packages\n", encoding="utf-8"
        )
        shutil.copyfile(antlr, work / antlr.name)

        # A second wheel exercises the Windows .exe entry point and deep native package paths.
        info = "probecli-1.dist-info/"
        deep_file = "probecli/" + "a" * 100 + "/" + "b" * 100 + ".txt"
        files = {
            "probecli/__init__.py": b"def main(): print('portable launcher works')",
            deep_file: b"installed",
            info + "WHEEL": b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
            info + "METADATA": b"Metadata-Version: 2.1\nName: probecli\nVersion: 1\n",
            info + "entry_points.txt": b"[console_scripts]\nprobecli=probecli:main\n",
        }
        files[info + "RECORD"] = "".join(name + ",,\n" for name in [*files, info + "RECORD"]).encode()
        wheel = work / "probecli-1-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            for name, content in files.items():
                archive.writestr(name, content)

        runtime._run(Path(sys.executable), ["-m", "pip", "--isolated", "install", "--no-index",
                     "--no-deps", "--no-compile", "--no-cache-dir", "--ignore-installed",
                     "--prefix", str(stage), "./" + antlr.name, "./" + wheel.name],
                     work, stage, work / "pip.log", lambda: None)
        moved = work / "готовый движок"
        stage.rename(moved)
        installed_file = moved / "Lib/site-packages" / deep_file
        assert len(str(installed_file)) > 260
        assert installed_file.read_bytes() == b"installed"
        with zipfile.ZipFile(antlr) as archive:
            original = archive.read(next(name for name in archive.namelist() if name.endswith("/scripts/pygrun")))
        assert (moved / "Scripts/pygrun").read_bytes() == original
        result = subprocess.run([moved / "Scripts/probecli.exe"], capture_output=True)
        assert result.returncode == 0, (result.stdout, result.stderr)
        assert result.stdout.strip() == b"portable launcher works"
