"""Discard an interrupted setup using tiny local packages, never a real installation."""
import json

import pytest

import setup_windows as setup
from tests.test_setup_windows import kit


@pytest.fixture
def failed(tmp_path, kit):
    catalog, media = kit
    catalog["profiles"]["cuda"] = catalog["profiles"]["cpu"]
    target = setup.windows_long_path(tmp_path / "Stenograff")

    def pause(label, _value):
        if label == "component:cpu:start":
            raise setup.SetupError("offline")

    with pytest.raises(setup.SetupError, match="offline"):
        setup.install_full(target, catalog, media, pause)
    control = target / setup.STATE
    downloads = control / "downloads"
    digest = catalog["components"]["app"]["sha256"]
    (downloads / digest).write_bytes(b"fixture")
    (downloads / (catalog["components"]["asr"]["sha256"] + ".part")).write_bytes(b"part")
    return target, catalog, media


def test_discard_then_reinstall_preserves_user_files_and_log(failed):
    target, catalog, media = failed
    control = target / setup.STATE
    user_files = [target / "family.mp4", control / "my-notes.txt", control / "downloads/user.wav",
                  control / "downloads" / ("b" * 64)]
    for path in user_files:
        path.write_bytes(b"keep")
    old_log = (control / "install.log").read_bytes()
    assert setup.cleanup_candidate(target, catalog)
    assert setup.discard_failed_install(target, catalog)
    assert all(path.read_bytes() == b"keep" for path in user_files)
    assert (control / "install.log").read_bytes().startswith(old_log)
    assert {p.name for p in (control / "downloads").iterdir()} == {p.name for p in user_files[2:]}
    assert not (control / "ready").exists()
    assert not setup.cleanup_candidate(target, catalog)
    assert not setup.discard_failed_install(target, catalog)
    user_files[0].rename(target.parent / "family.mp4")
    setup.install_full(target, catalog, media)
    assert (target / setup.START).is_file()
    assert not setup.discard_failed_install(target, catalog)
    assert all(path.read_bytes() == b"keep" for path in user_files[1:])


@pytest.mark.parametrize("reason", ["installed", "publishing", "owner", "foreign-checkpoint", "unknown-component"])
def test_cleanup_refuses_unrecognised_state(failed, reason):
    target, catalog, _media = failed
    control = target / setup.STATE
    if reason in ("installed", "publishing"):
        (control / (reason + ".json")).write_text("{}")
    elif reason == "owner":
        (control / "owner").write_text("different")
    elif reason == "foreign-checkpoint":
        (control / "progress.json").write_text(json.dumps({"identity": {"edition": "other"}}))
    else:
        (control / "ready" / "personal").mkdir()
        with pytest.raises(setup.SetupError, match="неизвестные"):
            setup.discard_failed_install(target, catalog)
        assert not (control / "discarding.json").exists()
        return
    assert not setup.cleanup_candidate(target, catalog)
    assert not setup.discard_failed_install(target, catalog)
    assert (control / "ready/app/app.py").is_file()


def test_cleanup_refuses_active_installer(failed):
    target, catalog, _media = failed
    control = target / setup.STATE
    with setup.install_lock(control / "install.lock"), pytest.raises((setup.SetupError, BlockingIOError)):
        setup.discard_failed_install(target, catalog)
    assert (control / "progress.json").is_file()
    assert (control / "ready/app/app.py").is_file()


@pytest.mark.parametrize("close", [False, True])
def test_pause_before_publication_allows_resume_or_discard(tmp_path, kit, close):
    catalog, media = kit
    catalog["profiles"]["cuda"] = catalog["profiles"]["cpu"]
    target = tmp_path / "final-boundary"

    def interrupt(label, _value):
        if label == "Завершаем подготовку файлов…":
            raise setup.SetupError("window interrupted assembly")

    with pytest.raises(setup.SetupError, match="interrupted assembly"):
        setup.install_full(target, catalog, media, interrupt)
    control = target / setup.STATE
    assert (control / "stage" / "app.py").is_file()
    assert not (control / "publishing.json").exists()
    if close:
        assert setup.discard_failed_install(target, catalog)
        assert not (control / "stage").exists()
        assert not (target / setup.START).exists()
    else:
        setup.install_full(target, catalog, media)
        assert (control / "installed.json").is_file()
        assert (target / setup.START).is_file()


def test_fatal_error_rolls_back_but_preserves_original_diagnosis_and_private_log(failed, monkeypatch):
    target, catalog, media = failed
    control = target / setup.STATE
    note = control / "my-notes.txt"
    note.write_text("keep")

    def broken(*args):
        raise setup.IntegrityError("wrong digest for test.whl")

    monkeypatch.setattr(setup, "unpack_component", broken)
    with pytest.raises(setup.FatalInstallError, match="wrong digest.*") as error:
        setup.install_full(target, catalog, media)
    assert "удалены автоматически" in str(error.value)
    assert "wrong digest" in (control / "install.log").read_text(encoding="utf-8")
    assert not list((control / "downloads").iterdir())
    assert not any((control / name).exists() for name in ("work", "ready", "stage", "progress.json", "discarding.json"))
    assert note.read_text() == "keep"


def test_stalling_and_pausing_keep_resume_state(failed, monkeypatch):
    target, catalog, media = failed
    control = target / setup.STATE

    def stalled(*args):
        raise setup.NetworkStall("five minutes")

    monkeypatch.setattr(setup, "unpack_component", stalled)
    with pytest.raises(setup.NetworkStall):
        setup.install_full(target, catalog, media)
    assert (control / "progress.json").exists()
    assert (control / "ready/app/app.py").exists()
    assert list((control / "downloads").iterdir())

    def broken(*args):
        raise setup.FatalInstallError("terminal")

    def pause(message, percent):
        if "Отменяем" in message:
            raise setup.SetupError("pause requested")

    monkeypatch.setattr(setup, "unpack_component", broken)
    with pytest.raises(setup.SetupError, match="pause requested"):
        setup.install_full(target, catalog, media, pause)
    assert (control / "progress.json").exists()
    assert (control / "ready/app/app.py").exists()


@pytest.mark.parametrize("checking", [False, True])
def test_command_failure_shows_short_cause_and_preserves_attempt(failed, monkeypatch, checking):
    from runtime_install import RuntimeCommandError

    target, catalog, media = failed
    details = ("Processing tiny.whl\n" * 100 +
               "ERROR: Could not install packages due to an OSError: [Errno 22] Invalid argument: 'Scripts/pygrun'\n")

    def broken(*args):
        raise RuntimeCommandError(not checking, 1, details)

    monkeypatch.setattr(setup, "unpack_component", broken)
    with pytest.raises(RuntimeCommandError) as failure:
        setup.install_full(target, catalog, media)
    assert "Windows отклонила путь" in str(failure.value)
    assert "tiny.whl" not in str(failure.value)
    control = target / setup.STATE
    assert (control / "progress.json").exists() and list((control / "downloads").iterdir())
    log = (control / "install.log").read_text(encoding="utf-8")
    assert "код выхода 1" in log
    assert "Processing tiny.whl" in log
    assert "[Errno 22] Invalid argument: 'Scripts/pygrun'" in log


def test_failed_auto_rollback_finishes_on_continuation(failed, monkeypatch):
    target, catalog, media = failed
    control = target / setup.STATE
    with monkeypatch.context() as m:
        def broken(*args):
            raise setup.IntegrityError("invalid archive")
        def locked(*args):
            raise PermissionError("locked file")
        m.setattr(setup, "unpack_component", broken)
        m.setattr(setup.shutil, "rmtree", locked)
        with pytest.raises(setup.FatalInstallError, match="автоматическую очистку") as error:
            setup.install_full(target, catalog, media)
    assert "invalid archive" in str(error.value)
    assert (control / "discarding.json").is_file()
    with pytest.raises(setup.CancellationPending):
        setup.full_space(target, catalog, media)
    assert setup.discard_failed_install(target, catalog)


def test_new_setup_reuses_identical_prepared_components(failed, monkeypatch):
    from tests.test_setup_windows import bundle

    target, catalog, media = failed
    control = target / setup.STATE
    # This release changes a later component. The earlier prepared app stays valid.
    catalog["components"]["align"] = bundle(media, "new-align", {"models-cache/en": "new"})
    unpack = setup.unpack_component
    installed = []

    def record(stage, key, *args):
        installed.append(key)
        return unpack(stage, key, *args)

    monkeypatch.setattr(setup, "unpack_component", record)
    setup.install_full(target, catalog, media)
    assert "app" not in installed and "align" in installed
    assert (target / "models-cache/en").read_text() == "new"
    assert (control / "installed.json").is_file()


@pytest.mark.parametrize("when", ["ready", "stage", "publication"])
def test_repairs_only_damaged_component_before_success(tmp_path, kit, monkeypatch, when):
    catalog, media = kit
    catalog["profiles"]["cuda"] = "cpu"
    target = setup.windows_long_path(tmp_path / "repair")
    control = target / setup.STATE
    point = "component:align:done" if when == "ready" else "Завершаем подготовку файлов…"

    def interrupt(label, _value):
        if label == point:
            raise setup.SetupError("pause for repair")

    if when == "publication":
        def stop_after_model(target, control, plan, identity, **options):
            (control / "stage/models-cache").rename(target / "models-cache")
            raise OSError("pause for repair")
        with monkeypatch.context() as during:
            during.setattr(setup, "finish_install", stop_after_model)
            with pytest.raises(OSError, match="pause for repair"):
                setup.install_full(target, catalog, media)
        root = target
    else:
        with pytest.raises(setup.SetupError, match="pause for repair"):
            setup.install_full(target, catalog, media, interrupt)
        root = control / ("ready/align" if when == "ready" else "stage")
    (root / "models-cache/language/file").write_bytes(b"")
    restored = []
    unpack = setup.unpack_component
    def record(stage, key, *args):
        restored.append(key)
        return unpack(stage, key, *args)
    monkeypatch.setattr(setup, "unpack_component", record)
    setup.install_full(target, catalog, media)
    assert restored == ["align"]
    assert (target / "models-cache/language/file").read_text() == "align"
    assert (control / "installed.json").is_file()


@pytest.mark.parametrize("finish", ["succeed", "cancel", "locked_cache"])
def test_previous_revision_cache_and_locked_owned_file(failed, monkeypatch, finish):
    from pathlib import Path
    from tests.test_setup_windows import bundle

    target, catalog, media = failed
    control = target / setup.STATE
    old_part = control / "downloads" / (catalog["components"]["asr"]["sha256"] + ".part")
    unknown = control / "downloads" / ("9" * 64)
    unknown.write_bytes(b"keep")
    catalog["components"]["asr"] = bundle(media, "new-asr", {"models-cache/whisper/model.bin": "v2"})
    assert old_part.exists()
    if finish == "cancel":
        def pause(label, _n):
            if label == "component:cpu:start":
                raise setup.SetupError("pause")
        with pytest.raises(setup.SetupError, match="pause"):
            setup.install_full(target, catalog, media, pause)
        assert setup.discard_failed_install(target, catalog)
    else:
        with monkeypatch.context() as during:
            if finish == "locked_cache":
                unlink = Path.unlink
                def locked(path, *args, **kwargs):
                    if path == old_part:
                        raise PermissionError("scanner")
                    return unlink(path, *args, **kwargs)
                during.setattr(Path, "unlink", locked)
            setup.install_full(target, catalog, media)
        if finish == "locked_cache":
            assert old_part.is_file()
            assert (control / "pending-cleanup.json").is_file()
            assert "Осталось файлов кэша" in (control / "install.log").read_text(encoding="utf-8")
            setup.install_full(target, catalog, media)
            assert not (control / "pending-cleanup.json").exists()
    assert not old_part.exists()
    assert unknown.read_bytes() == b"keep"


def test_legacy_checkpoint_restores_missing_alignment_from_verified_cache(tmp_path, kit, monkeypatch):
    import hashlib
    import io
    catalog, media = kit
    catalog["profiles"]["cuda"] = "cpu"
    payload = b"small alignment"
    digest = hashlib.sha256(payload).hexdigest()
    rel = "models-cache/alignment.bin"
    catalog["components"]["align"] = {"kind": "alignment-files", "files": [
        {"filename": "alignment.bin", "size": len(payload), "sha256": digest,
         "destination": rel, "url": "https://example.test/align"}]}
    monkeypatch.setattr("urllib.request.OpenerDirector.open", lambda *_a, **_kw: io.BytesIO(payload))
    target = setup.windows_long_path(tmp_path / "legacy")
    control = target / setup.STATE
    def pause(label, _value):
        if label == "component:align:done":
            raise setup.SetupError("pause")
    with pytest.raises(setup.SetupError, match="pause"):
        setup.install_full(target, catalog, media, pause)
    checkpoint = control / "progress.json"
    progress = json.loads(checkpoint.read_text(encoding="utf-8"))
    del progress["cache_digests"]
    setup.atomic_json(checkpoint, progress)
    setup.shutil.rmtree(control / "inventory")
    (control / "ready/align" / rel).unlink()
    assert (control / "downloads" / digest).read_bytes() == payload
    monkeypatch.setattr("urllib.request.OpenerDirector.open", lambda *_a, **_kw: pytest.fail("downloaded again"))
    setup.install_full(target, catalog, media)
    assert (target / rel).read_bytes() == payload


def test_published_install_remains_usable_with_locked_temporary_directory(failed, monkeypatch):
    target, catalog, media = failed
    control = target / setup.STATE
    with monkeypatch.context() as during:
        rmtree = setup.shutil.rmtree
        def locked(path, *args, **kwargs):
            if path == control / "ready" and (control / "installed.json").is_file():
                raise PermissionError("scanner")
            return rmtree(path, *args, **kwargs)
        during.setattr(setup.shutil, "rmtree", locked)
        setup.install_full(target, catalog, media)
    assert (control / "ready").exists()
    assert (control / "installed.json").exists()
    assert "Отложена очистка" in (control / "install.log").read_text(encoding="utf-8")
    setup.install_full(target, catalog, media)
    assert not (control / "ready").exists()


def test_interrupted_cleanup_can_be_repeated_without_resuming_half_erased_files(failed, monkeypatch):
    target, catalog, media = failed
    control = target / setup.STATE
    with monkeypatch.context() as patch:
        def partial_failure(_path):
            (control / "ready/app/app.py").unlink()
            raise PermissionError("locked")
        patch.setattr(setup.shutil, "rmtree", partial_failure)
        with pytest.raises(PermissionError, match="locked"):
            setup.discard_failed_install(target, catalog)
    assert (control / "discarding.json").is_file()
    with pytest.raises(setup.SetupError, match="очистка прервалась"):
        setup.full_space(target, catalog, media)
    with pytest.raises(setup.SetupError, match="очистка прервалась"):
        setup.install_full(target, catalog, media)
    assert setup.cleanup_candidate(target, catalog)
    assert setup.discard_failed_install(target, catalog)
    setup.install_full(target, catalog, media)
    assert (target / setup.START).is_file()


def test_cleanup_refuses_nested_link(failed):
    target, catalog, _media = failed
    control = target / setup.STATE
    outside = target.parent / "personal"
    outside.mkdir()
    (outside / "recording.wav").write_bytes(b"keep")
    link = control / "ready/app/ffmpeg/link"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        import os
        import subprocess
        if os.name != "nt":
            raise
        # Windows directory junctions can be created without elevation.
        completed = subprocess.run(["cmd", "/d", "/c", "mklink", "/J", str(link), str(outside)],
                                   check=False, capture_output=True)
        if completed.returncode:
            pytest.skip("This filesystem cannot create a test link or junction")
    with pytest.raises(setup.SetupError, match="ссылка"):
        setup.discard_failed_install(target, catalog)
    assert (outside / "recording.wav").read_bytes() == b"keep"
    assert (control / "progress.json").is_file()
