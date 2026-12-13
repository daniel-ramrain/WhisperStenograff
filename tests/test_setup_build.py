import ast
import hashlib
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

import pytest

import build_windows_setup as build
import setup_media


def current_model_names():
    module = ast.parse((build.ROOT / "ui/settings_dialog.py").read_text(encoding="utf-8"))
    for node in module.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "MODEL_CHOICES":
            return {name for name, _ in ast.literal_eval(node.value)}
    raise AssertionError("The installer's models must cover the application's MODEL_CHOICES")


def test_installer_covers_each_backend_language_and_model():
    manifest = build.make_manifest({}, {"embedded": True})
    assert manifest["version"] == build.application_version()
    assert set(manifest["profiles"]) == {"cpu", "cuda"}
    assert set(manifest["languages"]) == {"ru", "en"}
    assert set(manifest["models"]) == current_model_names()
    components = manifest["components"]
    assert all(components[key]["profile"] == profile for profile, key in manifest["profiles"].items())
    assert components[manifest["profiles"]["cuda"]]["installed_size"] == build.MEASURED_FULL_RUNTIME_BYTES
    assert manifest["default_model"] in manifest["models"]
    for key in manifest["models"].values():
        model = components[key]
        assert re.fullmatch(r"[a-f0-9]{40}", model["revision"])
        names = {entry["filename"] for entry in model["files"]}
        assert {"config.json", "model.bin", "tokenizer.json"} <= names
        assert names & {"vocabulary.txt", "vocabulary.json"}
        for item in model["files"]:
            assert item["size"] > 0
            assert re.fullmatch(r"[a-f0-9]{64}", item["sha256"])
            assert item["url"] == (
                f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{item['filename']}"
            )


def test_stages_pinned_windows_trust_provider_for_an_offline_build(tmp_path):
    with build.build_truststore(tmp_path) as libraries:
        assert str(libraries) == sys.path[0]
        assert (libraries / "truststore/_windows.py").is_file()
        license_file = libraries / "truststore-0.10.4.dist-info/licenses/LICENSE"
        assert "MIT License" in license_file.read_text(encoding="utf-8")
    assert str(libraries) not in sys.path


def test_alignment_files_are_installed_under_correct_engine_cache():
    catalog = build.alignment()
    english, russian = catalog["align-en"], catalog["align-ru"]
    assert english["files"][0]["destination"].startswith("models-cache/torch/hub/checkpoints/")
    repository = "models-cache/huggingface/models--jonatasgrosman--wav2vec2-large-xlsr-53-russian/"
    assert russian["reference"]["destination"] == repository + "refs/main"
    for item in russian["files"]:
        assert item["destination"] == (
            repository + f"snapshots/{russian['reference']['revision']}/{item['filename']}"
        )
    for language in catalog.values():
        for item in language["files"]:
            assert urlsplit(item["url"]).scheme == "https"
            assert re.fullmatch(r"[a-f0-9]{64}", item["sha256"])
            assert item["size"] > 0


def test_support_bundle_keeps_both_installer_logs(tmp_path, monkeypatch):
    from ui import diagnostics

    logs = tmp_path / "logs"
    setup = tmp_path / ".whisperstenograff-setup"
    logs.mkdir()
    setup.mkdir()
    (logs / "install.log").write_bytes(b"launcher")
    (setup / "install.log").write_bytes(b"setup")
    monkeypatch.setattr(diagnostics, "ROOT", tmp_path)
    monkeypatch.setattr(diagnostics, "LOGS_DIR", logs)
    monkeypatch.setattr(diagnostics, "CONFIG_PATH", tmp_path / "config.json")
    monkeypatch.setattr(diagnostics, "collect_environment_text", lambda: "fixture")
    with zipfile.ZipFile(diagnostics.build_diagnostics_zip(tmp_path / "report.zip")) as report:
        assert report.read("logs/install.log") == b"launcher"
        assert report.read("logs/setup-wizard.log") == b"setup"


def test_application_payload_excludes_private_source_tree_data():
    sources = {path.relative_to(build.ROOT) for path in build.application_sources()}
    assert Path("ui/main_window.py") in sources
    assert Path("ui/recording_rename.py") in sources
    assert Path("packaging/hf-guide/index.html") in sources
    for language in ("english", "russian"):
        assert Path(f"assets/nltk_data/tokenizers/punkt_tab/{language}/ortho_context.tab") in sources
    for path in sources:
        assert path.parts[0] in {"ui", "assets", "packaging", *build.APP_FILES}
        assert path.name != "config.json"
        if path.parts[0] == "packaging":
            assert path.parts[1] == "hf-guide" and path.name in build.GUIDE_FILES


def test_installer_includes_every_guide_frame():
    root = build.PACKAGING / "hf-guide"
    pages = json.loads((root / "steps.json").read_text(encoding="utf-8"))
    assert len(pages) == 20
    assert [page["stage"] for page in pages] == sorted(page["stage"] for page in pages)
    assert set(build.INSTALLER_GUIDE_FILES) == {"steps.json"} | {page["image"] for page in pages}
    for page in pages:
        assert (root / page["image"]).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert pages[-1]["image"] == pages[-2]["image"] == "stenograff-token-entry.png"


def test_same_application_has_same_identity_across_checkout_dates_and_file_order(tmp_path, monkeypatch):
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    for file in (a, b):
        file.write_text("test data", encoding="utf-8")
    monkeypatch.setattr(build, "ROOT", tmp_path)
    identities = []
    for index, sources in enumerate(((a, b), (b, a))):
        os.utime(a, (1700000000 + index * 60,) * 2)
        monkeypatch.setattr(build, "application_sources", lambda: sources)
        out = tmp_path / str(index)
        out.mkdir()
        identities.append(build.write_application(out))
    assert identities[0] == identities[1]


def test_application_archive_includes_built_uninstaller(tmp_path, monkeypatch):
    source = tmp_path / "app.py"
    source.write_bytes(b"application")
    uninstaller = tmp_path / "compiled" / build.UNINSTALL_EXE
    uninstaller.parent.mkdir()
    payload = b"MZsample uninstaller"
    uninstaller.write_bytes(payload)
    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setattr(build, "application_sources", lambda: [source])

    manifest = build.write_application(tmp_path, uninstaller)

    assert manifest["installed_size"] == len(source.read_bytes()) + len(payload)
    archive_path = tmp_path / manifest["filename"]
    with zipfile.ZipFile(archive_path) as archive:
        assert set(archive.namelist()) == {"app.py", build.UNINSTALL_EXE}
        assert archive.read(build.UNINSTALL_EXE) == payload
    assert manifest["sha256"] == hashlib.sha256(archive_path.read_bytes()).hexdigest()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PE resource test")
def test_install_bundled_ffmpeg_from_native_resource(tmp_path, monkeypatch):
    winresource = pytest.importorskip("PyInstaller.utils.win32.winresource")
    upstream = tmp_path / "upstream.zip"
    prefix = build.FFMPEG_URL.rsplit("/", 1)[1].removesuffix(".zip")
    with zipfile.ZipFile(upstream, "x") as archive:
        for name in ("bin/ffmpeg.exe", "bin/ffprobe.exe", "bin/ffplay.exe", "LICENSE.txt"):
            archive.writestr(f"{prefix}/{name}", name.encode("ascii"))
    monkeypatch.setattr(build, "FFMPEG_SIZE", upstream.stat().st_size)
    monkeypatch.setattr(build, "FFMPEG_SHA256", hashlib.sha256(upstream.read_bytes()).hexdigest())
    item = build.prepare_media(upstream, tmp_path)
    assert item["embedded"] and "url" not in item
    with zipfile.ZipFile(tmp_path / item["filename"]) as archive:
        assert sorted(archive.namelist()) == sorted(setup_media.FILES)
    exe = tmp_path / "sample.exe"
    shutil.copyfile(sys.executable, exe)
    winresource.add_or_update_resource(str(exe), (tmp_path / item["filename"]).read_bytes(),
                                       10, [setup_media.RESOURCE_ID], [0])
    monkeypatch.setattr(sys, "executable", str(exe))
    stage = tmp_path / "папка установки"
    setup_media.install_bundled_ffmpeg(item, stage, lambda *_: None)
    for path in setup_media.FILES:
        assert (stage / "ffmpeg" / path).is_file()
    assert (stage / "ffmpeg/bin/ffmpeg.exe").read_bytes() == b"bin/ffmpeg.exe"
    assert (stage / "ffmpeg/LICENSE.txt").read_bytes() == b"LICENSE.txt"
    assert not (stage / "ffmpeg/bin/ffplay.exe").exists()
    with pytest.raises(ValueError, match="FFmpeg"):
        setup_media.install_bundled_ffmpeg(dict(item, sha256="0" * 64), stage, lambda *_: None)
