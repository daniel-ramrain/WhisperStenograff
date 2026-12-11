import hashlib
import io
import shutil
import sys
import tarfile

import pytest

import build_windows_setup as build
import runtime_install
import setup_media
import setup_windows as setup


@pytest.fixture
def python_archive(tmp_path):
    source = tmp_path / "python-fixture.tar.gz"
    with tarfile.open(source, "w:gz") as archive:
        for name in ("python.exe", "pythonw.exe"):
            data = name.encode("ascii")
            info = tarfile.TarInfo("python/" + name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    spec = {"filename": source.name, "size": source.stat().st_size,
            "url": "https://example.test/" + source.name,
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    return source, spec


def test_build_pins_both_profiles_and_validates_input(python_archive):
    source, spec = python_archive
    descriptor = build.python_archive_info(source, spec)
    assert descriptor["python_installed_size"] == len(b"python.exepythonw.exe")
    catalog = build.make_manifest({}, {}, descriptor)
    for key in catalog["profiles"].values():
        assert catalog["components"][key]["embedded_python"] == spec["sha256"]
    with pytest.raises(ValueError, match="SHA-256"):
        build.python_archive_info(source, dict(spec, sha256="0" * 64))
    with pytest.raises(ValueError, match="size"):
        build.python_archive_info(source, dict(spec, size=source.stat().st_size + 1))


def test_space_counts_embedded_python_only_on_target_disk(tmp_path, python_archive, monkeypatch):
    source, spec = python_archive
    runtime = {"kind": "runtime-wheels", "profile": "cuda", **build.python_archive_info(source, spec)}
    monkeypatch.setattr(runtime_install, "runtime_files", lambda *_: [spec])
    cache, media = tmp_path / "cache", tmp_path / "offline"
    cache.mkdir()
    media.mkdir()
    size, extracted = spec["size"], runtime["python_installed_size"]
    assert setup.storage_estimate({"runtime": runtime}, media, cache) == (0, size + extracted)
    (cache / (spec["sha256"] + ".part")).write_bytes(b"partial")
    assert setup.storage_estimate({"runtime": runtime}, media, cache) == (0, size + extracted - 7)
    assert setup.storage_estimate({"runtime": {"kind": "runtime-wheels", "profile": "cuda"}},
                                  media, cache)[0] == size - 7


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PE resource test")
def test_runtime_reads_local_pe_without_requesting_github(tmp_path, python_archive, monkeypatch):
    winresource = pytest.importorskip("PyInstaller.utils.win32.winresource")
    tmp_path = setup.windows_long_path(tmp_path)
    source, spec = python_archive
    item = {"kind": "runtime-wheels", "profile": "cuda", **build.python_archive_info(source, spec)}
    exe = tmp_path / "sample.exe"
    shutil.copyfile(sys.executable, exe)
    winresource.add_or_update_resource(str(exe), source.read_bytes(), 10,
                                       [setup_media.PYTHON_RESOURCE_ID], [0])
    monkeypatch.setattr(sys, "executable", str(exe))
    monkeypatch.setattr(setup, "fetch_partial", lambda *_: pytest.fail("unexpected network request"))
    downloads, stage = tmp_path / "downloads", tmp_path / "work"
    downloads.mkdir()
    stage.mkdir()
    # A cached file from an older interrupted run need not be trusted.
    cache = downloads / spec["sha256"]
    cache.write_bytes(b"invalid")
    def install(root, profile, packaging, fetch, notify, *, packages_done):
        assert fetch(spec["url"], spec["filename"], spec["size"], spec["sha256"]) == cache
        runtime_install._extract_python(cache, root / "runtime")
    monkeypatch.setattr(runtime_install, "install_runtime", install)
    setup.unpack_component(stage, "runtime-cuda", item, tmp_path / "media", downloads, lambda *_: None)
    assert {p.name for p in (stage / "runtime").iterdir()} == {"python.exe", "pythonw.exe"}
    assert (stage / "runtime/python.exe").read_bytes() == b"python.exe"
    assert cache.read_bytes() == source.read_bytes()


@pytest.mark.parametrize("data", [b"too short", None])
def test_corrupt_python_is_never_published(tmp_path, python_archive, monkeypatch, data):
    source, spec = python_archive
    resource = data if data is not None else b"!" * source.stat().st_size
    monkeypatch.setattr(setup_media, "media_stream", lambda *_: io.BytesIO(resource))
    cache = tmp_path / "cache"
    cache.mkdir()
    with pytest.raises(setup.IntegrityError, match="Скачайте установщик заново"):
        setup.cached_python_resource(spec, cache, lambda *_: None)
    assert list(cache.iterdir()) == []
