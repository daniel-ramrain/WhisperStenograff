"""Small offline fixtures for the Windows installer; no model or environment downloads."""
import hashlib
import json
import zipfile
from pathlib import Path

import pytest

import setup_windows as setup


def bundle(media, name, files):
    path = media / (name + ".zip")
    with zipfile.ZipFile(path, "w") as archive:
        for filename, content in files.items():
            archive.writestr(filename, content)
    return {"filename": path.name, "size": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


@pytest.fixture
def kit(tmp_path):
    media = tmp_path / "source"
    media.mkdir()
    components = {
        "app": bundle(media, "app", {"app.py": "", "ffmpeg/bin/ffmpeg.exe": "ffmpeg",
                                      "ffmpeg/bin/ffprobe.exe": "probe"}),
        "cpu": bundle(media, "engine", {"runtime/python.exe": "cpu", "runtime/pythonw.exe": "cpu"}),
        "asr": bundle(media, "asr", {"models-cache/whisper/model.bin": "asr"}),
        "align": bundle(media, "align", {"models-cache/language/file": "align"}),
    }
    catalog = {"format": 1, "common": ["app"], "profiles": {"cpu": "cpu"},
               "languages": {"ru": "align"}, "models": {"tiny": "asr"},
               "default_model": "tiny", "default_language": "ru", "components": components}
    return catalog, media


def run_install(target, kit):
    catalog, media = kit
    return setup.install(target, catalog, media, "cpu", "tiny", "ru")


def test_resume_old_attempt_when_parent_or_private_folder_is_selected(tmp_path):
    target = tmp_path / "StenograffTest"
    actual = target / setup.STATE
    metadata = actual / setup.STATE
    metadata.mkdir(parents=True)
    (metadata / "owner").write_text("WhisperStenograff Setup 1", encoding="ascii")
    for selected in (target, actual, metadata):
        assert setup.resolve_install_target(selected) == actual
    # A parent with unrelated files isn't a wrapper around a previous attempt.
    (target / "meeting.wav").touch()
    assert setup.resolve_install_target(target) == target


def test_new_install_cannot_create_another_nested_private_folder(tmp_path):
    normal = tmp_path / "Apps" / "Stenograff"
    assert setup.resolve_install_target(normal) == normal
    with pytest.raises(setup.SetupError, match="служебная папка"):
        setup.resolve_install_target(normal / setup.STATE)
    assert not normal.exists()


def test_install_and_reopen_keeps_user_edits(tmp_path, kit):
    target = tmp_path / "Вторая установка"
    run_install(target, kit)
    config_path = target / "config.json"
    assert json.loads(config_path.read_text(encoding="utf-8"))["device"] == "cpu"
    assert "runtime\\pythonw.exe" in (target / setup.START).read_text(encoding="ascii")
    config_path.write_text('{"custom": 123}', encoding="utf-8")
    (target / "result-state").mkdir()
    (target / "result-state/text.json").write_text("edited", encoding="utf-8")
    assert run_install(target, kit) == target
    assert (target / "result-state/text.json").read_text(encoding="utf-8") == "edited"
    assert json.loads(config_path.read_text(encoding="utf-8")) == {"custom": 123}


def test_other_profile_is_never_substituted(tmp_path, kit):
    catalog, media = kit
    with pytest.raises(setup.SetupError, match="CUDA"):
        setup.install(tmp_path / "dest", catalog, media, "cuda", "tiny", "ru")
    assert not (tmp_path / "dest").exists()


def test_refuses_foreign_directory(tmp_path, kit):
    target = tmp_path / "existing"
    target.mkdir()
    note = target / "important.txt"
    note.write_text("keep")
    with pytest.raises(setup.SetupError, match="не пуста"):
        run_install(target, kit)
    assert list(target.iterdir()) == [note]


@pytest.mark.parametrize("filename", ["../outside", "/outside", "C:/outside", "models-cache/../evil", "folder/NUL",
                                       "config.json", "runtime/name:stream", ".whisperstenograff-setup/hack"])
def test_safe_paths_and_retry(tmp_path, kit, filename):
    catalog, media = kit
    original = catalog["components"]["align"]
    catalog["components"]["align"] = bundle(media, "bad-align", {filename: "bad"})
    target = tmp_path / "install"
    with pytest.raises(setup.SetupError):
        run_install(target, kit)
    assert not (tmp_path / "outside").exists()
    assert not (target / "app.py").exists()
    catalog["components"]["align"] = original
    run_install(target, kit)
    assert (target / setup.START).is_file()


def test_damaged_payload_never_appears_installed(tmp_path, kit):
    catalog, media = kit
    catalog["components"]["cpu"]["sha256"] = "0" * 64
    with pytest.raises(setup.SetupError, match="контрольная сумма"):
        run_install(tmp_path / "install", kit)
    assert not (tmp_path / "install/runtime").exists()


def test_direct_model_snapshot(tmp_path, kit):
    catalog, _ = kit
    target = tmp_path / "install"
    files = []
    for name in ("config.json", "model.bin", "tokenizer.json"):
        data = name.encode()
        sha = hashlib.sha256(data).hexdigest()
        files.append({"filename": name, "size": len(data), "sha256": sha,
                      "url": "https://huggingface.co/example/model/resolve/main/" + name})
    revision = "a" * 40
    catalog["components"]["asr"] = {"kind": "asr-files", "repo": "example/model", "revision": revision, "files": files}
    responses = {f["url"]: f["filename"].encode() for f in files}
    import io
    from unittest.mock import patch
    with patch("urllib.request.OpenerDirector.open", side_effect=lambda url, timeout: io.BytesIO(responses[url])):
        run_install(target, kit)
    hub = setup.windows_long_path(target) / "models-cache/huggingface/hub/models--example--model"
    assert (hub / "refs/main").read_text(encoding="ascii") == revision
    assert (hub / "snapshots" / revision / "model.bin").read_bytes() == b"model.bin"


def test_invalid_release_urls():
    for url in ("file:///C:/test", "http://example.org/file", "ftp://localhost/file", "https://user:pass@host/path"):
        assert not setup.trusted_url(url)


def test_official_package_shapes_with_synthetic_files(tmp_path, kit, monkeypatch):
    """No executable is run. Simulate the runtime callback and remote files."""
    import io
    import sys
    import types
    catalog, media = kit
    assets = tmp_path / "assets"
    (assets / "packaging").mkdir(parents=True)
    (assets / "packaging/runtime-manifest.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(setup, "bundle_dir", lambda: assets)
    parts = catalog["components"]
    parts["app"] = bundle(media, "minimal-app", {"app.py": "", "ui/__init__.py": ""})
    parts["cpu"] = {"kind": "runtime-wheels", "profile": "cpu"}
    parts["ffmpeg"] = {"kind": "ffmpeg-zip", **bundle(media, "ffmpeg", {
        "build/bin/ffmpeg.exe": "ffmpeg", "build/bin/ffprobe.exe": "ffprobe", "build/doc.txt": ""})}
    catalog["common"].append("ffmpeg")
    data = b"synthetic component"
    meta = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "filename": "component.bin", "url": "https://example.test/fixture"}
    align_root = "models-cache/huggingface/models--example--align/"
    rev = "4" * 40
    parts["align"] = {"kind": "alignment-files",
                      "files": [{**meta, "destination": align_root + "snapshots/" + rev + "/model.bin"}],
                      "reference": {"revision": rev, "destination": align_root + "refs/main"}}
    stub = types.ModuleType("runtime_install")
    stub.runtime_files = lambda _assets, _backend: [meta]

    def install_runtime(stage, backend, bundle_assets, fetch, notify, *, packages_done):
        assert backend == "cpu" and bundle_assets == assets / "packaging"
        assert fetch(meta["url"], meta["filename"], meta["size"], meta["sha256"]).read_bytes() == data
        (stage / "runtime").mkdir()
        for exe in ("python.exe", "pythonw.exe"):
            (stage / "runtime" / exe).write_bytes(b"fixture")
        notify("Installed fixture runtime")
        packages_done(1, 1)

    stub.install_runtime = install_runtime
    monkeypatch.setitem(sys.modules, "runtime_install", stub)
    monkeypatch.setattr("urllib.request.OpenerDirector.open", lambda *_args, **_kwargs: io.BytesIO(data))
    target = tmp_path / "output"
    setup.install(target, catalog, media, "cpu", "tiny", "ru", token="hf_synthetic_fixture")
    assert json.loads((target / "config.json").read_text(encoding="utf-8"))["hf_token"] == "hf_synthetic_fixture"
    assert "hf_synthetic_fixture" not in (target / setup.STATE / "installed.json").read_text(encoding="utf-8")
    assert (target / "ffmpeg/bin/ffprobe.exe").read_text(encoding="utf-8") == "ffprobe"
    assert not (target / "ffmpeg/doc.txt").exists()
    assert (target / align_root / "refs/main").read_text(encoding="ascii") == rev


def test_recover_after_interrupted_publication(tmp_path, kit, monkeypatch):
    target = tmp_path / "output"
    original = setup.finish_install

    def stop_after_first(target, control, plan, identity, **options):
        name = plan[0]
        (control / "stage" / name).rename(target / name)
        raise OSError("interrupt")

    monkeypatch.setattr(setup, "finish_install", stop_after_first)
    with pytest.raises(OSError, match="interrupt"):
        run_install(target, kit)
    monkeypatch.setattr(setup, "finish_install", original)
    run_install(target, kit)
    assert (target / "app.py").is_file()
    assert not (target / setup.STATE / "publishing.json").exists()


def test_selection_rejects_escape_from_alignment_cache(tmp_path, kit):
    catalog, _ = kit
    catalog["components"]["align"] = {"kind": "alignment-files", "files": [{"destination": "../escape"}]}
    with pytest.raises(setup.SetupError):
        run_install(tmp_path / "output", kit)


def test_repeat_setup_only_saves_explicit_token_and_preserves_settings(tmp_path, kit):
    catalog, media = kit
    target = run_install(tmp_path / "dest", kit)
    path = target / "config.json"
    initial = json.loads(path.read_text(encoding="utf-8"))
    initial["batch_size"] = 3
    path.write_text(json.dumps(initial), encoding="utf-8")
    setup.install(target, catalog, media, "cpu", "tiny", "ru", token="hf_synthetic_token")
    assert json.loads(path.read_text(encoding="utf-8")) == {**initial, "hf_token": "hf_synthetic_token", "diarize": True}


def test_storage_estimate_separates_download_and_expanded_bytes(kit):
    catalog, media = kit
    chosen = setup.selection(catalog, "cpu", "tiny", "ru")
    network, space = setup.storage_estimate(chosen, media)
    assert network == 0
    assert space == sum(len(v) for v in ("ffmpeg", "probe", "cpu", "cpu", "asr", "align"))


def test_hf_probe_uses_head_and_drops_secret_on_cdn_redirect():
    import io
    import urllib.error
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    requests = []
    response = MagicMock()
    response.__enter__.return_value.status = 200

    def open_head(req, timeout):
        requests.append(req)
        if len(requests) == 1:
            raise urllib.error.HTTPError(req.full_url, 302, "", {"Location": "https://cdn-lfs.hf.co/file"}, io.BytesIO())
        return response

    message = setup.hf_access_status("hf_Test123", SimpleNamespace(open=open_head))
    assert "подтверждён" in message
    assert [r.get_method() for r in requests] == ["HEAD", "HEAD"]
    assert requests[0].get_header("Authorization") == "Bearer hf_Test123"
    assert requests[1].get_header("Authorization") is None


@pytest.mark.parametrize("code,needle", [(401, "Токен не принят"), (403, "условия модели"), (503, "HTTP 503")])
def test_hf_probe_describes_errors_without_token(code, needle):
    import io
    import urllib.error
    from unittest.mock import Mock
    error = urllib.error.HTTPError(setup.HF_MODEL_FILE, code, "", {}, io.BytesIO())
    opener = Mock()
    opener.open.side_effect = error
    message = setup.hf_access_status("hf_Test123", opener)
    assert needle in message and "hf_Test123" not in message


def test_hf_probe_offline_blank_token_and_blocked_redirect():
    import io
    import urllib.error
    from unittest.mock import Mock

    opener = Mock()
    assert "без него" in setup.hf_access_status("", opener)
    assert not opener.open.called
    opener.open.side_effect = urllib.error.URLError("offline")
    assert "сеть" in setup.hf_access_status("hf_Test123", opener)
    opener.reset_mock()
    opener.open.side_effect = urllib.error.HTTPError(setup.HF_MODEL_FILE, 302, "",
                                                      {"Location": "https://example.test/secret"}, io.BytesIO())
    assert "Проверка ссылки не завершена" in setup.hf_access_status("hf_Test123", opener)
    assert opener.open.call_count == 1


def test_cancel_verification_keeps_an_initially_valid_cached_component(tmp_path):
    media = tmp_path / "source"
    media.mkdir()
    downloads = tmp_path / "cache"
    downloads.mkdir()
    data = b"valid cached bytes"
    checksum = hashlib.sha256(data).hexdigest()
    cached = downloads / checksum
    cached.write_bytes(data)
    artifact = {"sha256": checksum, "size": len(data), "filename": "component.zip"}

    def cancel_after_read(label, value):
        if value > 0:
            raise setup.SetupError("cancel")

    with pytest.raises(setup.SetupError, match="cancel"):
        with setup.verified_file(artifact, media, downloads, cancel_after_read):
            pytest.fail("cancel was ignored")
    assert cached.read_bytes() == data


def test_full_install_has_every_model_and_language_on_cpu_only_pc(tmp_path, kit):
    catalog, media = kit
    catalog["profiles"]["cuda"] = "universal"
    catalog["components"]["universal"] = bundle(media, "universal-runtime", {
        "runtime/python.exe": "universal", "runtime/pythonw.exe": "universal"})
    for model in ("base", "small", "medium", "large-v3", "large-v3-turbo"):
        catalog["models"][model] = model
        catalog["components"][model] = bundle(media, model, {"models-cache/" + model + "/file": model})
    catalog["languages"]["en"] = "en"
    catalog["components"]["en"] = bundle(media, "en", {"models-cache/english/file": "en"})
    dest = tmp_path / "Программа"
    statuses = []
    assert setup.install_full(dest, catalog, media, lambda label, n: statuses.append(label)) == dest
    assert (dest / "runtime/python.exe").read_text() == "universal"
    assert json.loads((dest / "config.json").read_text())["device"] == "cpu"
    for key in ["universal", *catalog["models"].values(), *catalog["languages"].values()]:
        assert statuses.index(f"component:{key}:start") < statuses.index(f"component:{key}:done")
    assert (dest / "models-cache/large-v3/file").is_file()
    assert (dest / "models-cache/language/file").is_file() and (dest / "models-cache/english/file").is_file()
    assert setup.full_space(dest, catalog, media)[:2] == (0, 0)
    assert (dest / setup.START).exists()


def test_install_remove_and_reinstall_preserves_user_files(tmp_path, kit, monkeypatch):
    from setup_uninstall import remove_installation

    catalog, media = kit
    catalog["profiles"]["cuda"] = "cpu"
    catalog["version"] = "1.7.1"
    catalog["components"]["app"] = bundle(media, "app", {
        "app.py": "", "ffmpeg/bin/ffmpeg.exe": "ffmpeg", "ffmpeg/bin/ffprobe.exe": "probe",
        setup.UNINSTALL_EXE: "uninstaller",
    })
    integrations = []
    target = tmp_path / "Установка Stenograff"
    monkeypatch.setattr(setup, "register_installation", lambda root, version: integrations.append((root, version)))
    setup.install_full(target, catalog, media)
    control = target / setup.STATE
    receipt = json.loads((control / "uninstall.json").read_text(encoding="utf-8"))
    assert receipt["root"] == str(target)
    assert {setup.UNINSTALL_EXE, "runtime/pythonw.exe", "models-cache/whisper/model.bin"} <= set(receipt["files"])
    assert "config.json" not in receipt["files"]
    if setup.os.name == "nt":
        assert integrations == [(target, "1.7.1")]

    retained = {
        "runtime/Личная запись.wav": b"media inside an installed directory",
        "output/Готовый.txt": b"export",
        "tmp/queue.json": b"queue",
        "result-state/history.json": b"edited text",
        "config.json": b'{"model":"tiny","diarize":false,"window_geometry":"preserved"}',
    }
    for relative, data in retained.items():
        file = target / relative
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(data)
    remove_installation(target, remove_integration=lambda root: integrations.append((root, "removed")))
    assert not (control / "installed.json").exists()
    assert not (target / setup.UNINSTALL_EXE).exists()
    assert not (target / "models-cache/whisper/model.bin").exists()
    assert integrations[-1] == (target, "removed")
    assert setup.full_space(target, catalog, media).needed > 0

    # A same-name foreign file blocks publication and survives the retry.
    conflict = target / "runtime/pythonw.exe"
    conflict.write_bytes(b"my own file")
    with pytest.raises(setup.SetupError, match="Ваш файл сохранён"):
        setup.install_full(target, catalog, media)
    assert conflict.read_bytes() == b"my own file"
    assert not (control / "installed.json").exists()
    conflict.unlink()

    setup.install_full(target, catalog, media)
    assert not (control / "uninstalled.json").exists()
    assert (target / setup.UNINSTALL_EXE).is_file()
    assert (target / "runtime/pythonw.exe").read_text() == "cpu"
    assert all((target / name).read_bytes() == content for name, content in retained.items())


def test_full_install_rejects_insufficient_space_before_first_download(tmp_path, kit, monkeypatch):
    catalog, media = kit
    catalog["profiles"]["cuda"] = catalog["profiles"]["cpu"]
    from types import SimpleNamespace
    monkeypatch.setattr(setup.shutil, "disk_usage", lambda _path: SimpleNamespace(free=0))
    monkeypatch.setattr(setup, "verified_file", lambda *_args, **_kw: pytest.fail("download attempted"))
    dest = tmp_path / "New"
    with pytest.raises(setup.SetupError, match="Освободите ещё"):
        setup.install_full(dest, catalog, media)
    assert not (dest / setup.START).exists()


@pytest.mark.skipif(setup.os.name != "nt", reason="Windows CreateProcessW working directory")
def test_long_runtime_working_directory_is_rejected_before_download(tmp_path, kit, monkeypatch):
    catalog, media = kit
    catalog["profiles"]["cuda"] = "pip-runtime"
    catalog["components"]["pip-runtime"] = {"kind": "runtime-wheels", "profile": "cuda"}
    root = setup.windows_long_path(tmp_path)
    dest = root
    while len(str(dest)) < 265:
        dest /= "Каталог"
    monkeypatch.setattr(setup, "verified_file", lambda *_args, **_kw: pytest.fail("download attempted"))
    with pytest.raises(OSError, match="Путь к папке установки слишком длинный"):
        setup.full_space(dest, catalog, media)
    assert not dest.exists()
    with pytest.raises(OSError, match="Путь к папке установки слишком длинный"):
        setup.install_full(dest, catalog, media)


def test_retry_does_not_repeat_completed_runtime_or_require_its_space(tmp_path, kit, monkeypatch):
    catalog, media = kit
    catalog["profiles"]["cuda"] = catalog["profiles"]["cpu"]
    dest = tmp_path / "Stenograff"
    initial = setup.full_space(dest, catalog, media)
    def stop_after_runtime(label, pct):
        if label == "component:cpu:done":
            raise setup.SetupError("pause requested")
    with pytest.raises(setup.SetupError, match="pause requested"):
        setup.install_full(dest, catalog, media, stop_after_runtime)
    assert not (dest / setup.START).exists()
    resumed = setup.full_space(dest, catalog, media)
    assert resumed.needed < initial.needed
    assert resumed.installed == initial.installed > 0
    original = setup.unpack_component
    def remaining(stage, key, item, media, downloads, notify):
        assert key not in {"cpu", "app"}
        return original(stage, key, item, media, downloads, notify)
    monkeypatch.setattr(setup, "unpack_component", remaining)
    setup.install_full(dest, catalog, media)
    complete = setup.full_space(dest, catalog, media)
    assert complete.needed == 0
    assert complete.installed == initial.installed
    assert (dest / "runtime/pythonw.exe").is_file()
    assert not (dest / setup.STATE / "progress.json").exists()


def test_explicit_recovery_frees_only_own_unfinished_unpack(tmp_path, kit):
    catalog, media = kit
    catalog["profiles"]["cuda"] = catalog["profiles"]["cpu"]
    dest = tmp_path / "Stenograff"
    def interrupt(label, percent):
        if label == "component:asr:start":
            raise setup.SetupError("pause")
    with pytest.raises(setup.SetupError):
        setup.install_full(dest, catalog, media, interrupt)
    control = dest / setup.STATE
    work = control / "work"
    work.mkdir()
    (work / "incomplete").write_bytes(b"partial library")
    partial = control / "downloads" / "fixture.part"
    partial.write_bytes(b"partial network data")
    assert setup.has_interrupted_work(dest, catalog)
    setup.full_space(dest, catalog, media)
    assert work.exists()  # Typing a path or refreshing a view must not delete files.
    with setup.install_lock(control / "install.lock"), pytest.raises((setup.SetupError, BlockingIOError)):
        setup.recover_space(dest, catalog, media)
    assert work.exists()
    setup.recover_space(dest, catalog, media)
    assert not work.exists() and partial.is_file() and (control / "ready/cpu").is_dir()
    work.mkdir()
    (control / "progress.json").write_text('{"identity": "different"}')
    assert not setup.has_interrupted_work(dest, catalog)
    setup.recover_space(dest, catalog, media)
    assert work.is_dir()


def artifact(data):
    return {"filename": "component.bin", "size": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "url": "https://example.test/asset?signature=never-log-this"}


@pytest.mark.parametrize("supports_range", [True, False])
def test_partial_download_survives_pause_and_resumes(tmp_path, monkeypatch, supports_range):
    import io
    media = tmp_path / "source"
    media.mkdir()
    cache = tmp_path / "cache"
    cache.mkdir()
    data = b"abcdefghij"
    item = artifact(data)
    monkeypatch.setattr(setup, "CHUNK", 4)
    class Response(io.BytesIO):
        pass
    requests = []
    def open_file(_opener, request, timeout):
        requests.append(request)
        if len(requests) == 1 or not supports_range:
            return Response(data)
        response = Response(data[4:])
        response.status = 206
        response.headers = {"Content-Range": "bytes 4-9/10"}
        return response
    monkeypatch.setattr("urllib.request.OpenerDirector.open", open_file)
    def pause(label, pct):
        if label.startswith("Загружаем") and pct:
            raise setup.SetupError("Пауза")
    with pytest.raises(setup.SetupError, match="Пауза"), setup.verified_file(item, media, cache, pause):
        pytest.fail("should pause")
    partial = (cache / item["sha256"]).with_suffix(".part")
    assert partial.read_bytes() == data[:4]
    with setup.verified_file(item, media, cache, lambda *_: None) as resumed:
        assert resumed.read() == data
    assert requests[1].get_header("Range") == "bytes=4-"
    assert not partial.exists()


def test_space_estimate_counts_partial_and_shared_digests_once(tmp_path):
    item = artifact(b"sample-data")
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / (item["sha256"] + ".part")).write_bytes(b"sam")
    part = {"kind": "alignment-files", "files": [item]}
    packs = {"a": part, "b": part}
    remaining = item["size"] - 3
    assert setup.storage_estimate(packs, tmp_path, cache) == (remaining, remaining + 2 * item["size"])
    assert setup.storage_estimate(packs, tmp_path, cache, model_links=True) == (remaining, remaining)


def test_model_copy_fallback_updates_resume_estimate(tmp_path, monkeypatch):
    tmp_path = setup.windows_long_path(tmp_path)
    data = b"fixture model"
    item = artifact(data)
    control = tmp_path / setup.STATE
    downloads = control / "downloads"
    downloads.mkdir(parents=True)
    (downloads / item["sha256"]).write_bytes(data)
    checkpoint = control / "progress.json"
    checkpoint.write_text('{"device":"cpu"}')
    monkeypatch.setattr(setup, "volume_supports_hardlinks", lambda path: True)
    def deny_link(*args):
        raise PermissionError("link disabled")
    monkeypatch.setattr(setup.os, "link", deny_link)
    packages = {"align": {"kind": "alignment-files", "files": [item]}}
    assert setup.remaining_space(control, packages, tmp_path, {}) == (0, 0)
    output = tmp_path / "model.bin"
    setup.install_cached_file(item, tmp_path, downloads, output, lambda *_: None)
    assert output.read_bytes() == data
    assert json.loads(checkpoint.read_text()) == {"device":"cpu", "copy_models":True}
    assert setup.remaining_space(control, packages, tmp_path, {}) == (0, len(data))


def test_aggregate_download_survives_pause_and_server_replaying_prefix(tmp_path, kit, monkeypatch):
    import io
    catalog, media = kit
    catalog["profiles"]["cuda"] = "cpu"
    parts = catalog["components"]
    remote = {}
    for key in ("cpu", "asr", "align"):
        part = parts[key]
        path = media / part["filename"]
        part["url"] = "https://example.test/" + path.name
        remote[part["url"]] = path.read_bytes()
        path.unlink()
    def serve(_opener, request, timeout):
        url = request if isinstance(request, str) else request.full_url
        return io.BytesIO(remote[url])
    monkeypatch.setattr("urllib.request.OpenerDirector.open", serve)
    monkeypatch.setattr(setup, "CHUNK", 13)
    dest = tmp_path / "Программа"
    snapshots = []
    def pause(label, percent):
        if label.startswith("Загружаем asr.zip") and percent > 0:
            raise setup.SetupError("Пауза")
    pause.download_progress = snapshots.append
    with pytest.raises(setup.SetupError, match="Пауза"):
        setup.install_full(dest, catalog, media, pause)
    total = sum(len(data) for data in remote.values())
    assert snapshots[0] == setup.DownloadProgress(0, total, "local")
    downloads = setup.windows_long_path(dest) / setup.STATE / "downloads"
    partial_size = (downloads / (parts["asr"]["sha256"] + ".part")).stat().st_size
    assert 0 < partial_size < parts["asr"]["size"]
    assert snapshots[-1].downloaded == parts["cpu"]["size"] + partial_size
    # A prepared component needs no network even if its original archive has gone.
    (downloads / parts["cpu"]["sha256"]).unlink()
    (downloads / parts["align"]["sha256"]).write_bytes(remote[parts["align"]["url"]])
    snapshots.clear()
    def report(label, percent):
        assert isinstance(label, str)
    report.download_progress = snapshots.append
    setup.install_full(dest, catalog, media, report)
    assert snapshots[0] == setup.DownloadProgress(parts["cpu"]["size"] + partial_size + parts["align"]["size"],
                                                   total, "local")
    assert snapshots[-1] == setup.DownloadProgress(total, total, "local")
    assert all(v.total == total for v in snapshots)
    assert [v.downloaded for v in snapshots] == sorted(v.downloaded for v in snapshots)
    assert any(v.phase == "waiting" and v.eta_seconds is None for v in snapshots)


def test_aggregate_counts_shared_digest_once_and_excludes_local_work_from_eta(tmp_path, monkeypatch):
    from types import SimpleNamespace
    file = artifact(b"x" * 100)
    component = {"kind": "alignment-files", "files": [file]}
    packs = {"a": component, "b": component, "tools": {"kind": "ffmpeg-zip", "embedded": True}}
    snapshots = []
    def report(*_):
        pass
    report.download_progress = snapshots.append
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(setup, "time", SimpleNamespace(monotonic=lambda: clock.now))
    progress = setup._InstallDownloads(report, packs, tmp_path, tmp_path / "cache", tmp_path / "ready")
    def update(saved, phase):
        progress.update(file["sha256"], file["size"], saved, phase)
    update(0, "waiting")
    clock.now += 2
    update(20, "downloading")
    assert snapshots[-1] == setup.DownloadProgress(20, 100, "downloading", 8)
    update(20, "local")
    clock.now += 50
    update(20, "waiting")
    assert snapshots[-1].eta_seconds is None
    clock.now += 2
    update(40, "downloading")
    assert snapshots[-1] == setup.DownloadProgress(40, 100, "downloading", 6)


@pytest.mark.parametrize("damage", ["model", "ref", "alignment", "runtime-dll"])
def test_full_receipt_never_marks_a_damaged_install_ready(tmp_path, kit, monkeypatch, damage):
    import io
    catalog, media = kit
    catalog["profiles"]["cuda"] = "cpu"  # Tiny fixture package stands in for the universal runtime.
    data = b"contents"
    revision = "f" * 40
    def file(name):
        return {**artifact(data), "filename": name}
    catalog["components"]["asr"] = {"kind": "asr-files", "repo": "example/fake", "revision": revision,
                                    "files": [file(n) for n in ("config.json", "model.bin", "tokenizer.json")]}
    catalog["components"]["align"] = {"kind": "alignment-files",
                                      "files": [{**file("file.bin"), "destination": "models-cache/alignment.bin"}]}
    monkeypatch.setattr("urllib.request.OpenerDirector.open", lambda *_args, **_kw: io.BytesIO(data))
    dest = tmp_path / "Пример"
    setup.install_full(dest, catalog, media)
    if damage == "runtime-dll":
        # Verify the runtime-wheel branch independently of an installed Python or DLL.
        with pytest.raises(setup.SetupError, match=r"msvcp140\.dll"):
            setup.check_installed_files(dest, {"runtime": {"kind": "runtime-wheels", "profile": "cuda"}})
        return
    folder = setup.windows_long_path(dest) / setup.model_cache_root(catalog["components"]["asr"])
    if damage == "model":
        (folder / "snapshots" / revision / "model.bin").unlink()
    elif damage == "ref":
        (folder / "refs/main").write_bytes(b"0" * len(revision))
    else:
        (dest / "models-cache/alignment.bin").write_bytes(data[:-1])
    for action in (setup.full_space, setup.install_full):
        with pytest.raises(setup.SetupError, match="выберите пустую папку"):
            action(dest, catalog, media)


def test_download_log_reports_actual_source_and_timeout_without_query(tmp_path, kit, monkeypatch):
    import urllib.error
    from types import SimpleNamespace
    now = [0.0]
    def sleep(seconds):
        now[0] += seconds
    monkeypatch.setattr(setup, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=sleep))
    catalog, media = kit
    item = artifact(b"sample-data")
    item["destination"] = "models-cache/model"
    catalog["components"]["align"] = {"kind": "alignment-files", "files": [item]}
    def fail(_opener, _url, timeout):
        raise urllib.error.URLError(TimeoutError())
    monkeypatch.setattr("urllib.request.OpenerDirector.open", fail)
    dest = tmp_path / "new"
    with pytest.raises(setup.SetupError, match="время ожидания"):
        run_install(dest, kit)
    log = (dest / setup.STATE / "install.log").read_text(encoding="utf-8")
    assert "example.test" in log and "время ожидания" in log and "never-log-this" not in log
