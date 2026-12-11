import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from ui import queue_state, recording_metadata as cards
from ui.app_logging import log_ui_action


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setattr(queue_state, "_STATE_PATH", tmp_path / "queue.json")
    file = tmp_path / "meeting.wav"
    file.write_bytes(b"audio")
    return file


def test_note_and_settings_survive_independent_updates_and_clear(source):
    assert cards.load_recording(source).overrides == {}
    assert not cards.recordings_dir().exists()
    with ThreadPoolExecutor(max_workers=2) as pool:
        note = pool.submit(cards.save_recording, source, user_note="Контекст")
        settings = pool.submit(cards.save_recording, source, overrides={"device": "cpu", "batch_size": 2})
        note.result()
        settings.result()
    queue_state.save_queue([])
    record = cards.load_recording(source)
    assert record.user_note == "Контекст"
    assert record.overrides["batch_size"] == 2
    with pytest.raises(ValueError):
        cards.save_recording(source, overrides={"hf_token": "do-not-store"})
    assert cards.save_recording(source, overrides={}).user_note == "Контекст"
    payload = (cards.recordings_dir() / f"{record.recording_id}.json").read_text(encoding="utf-8")
    assert "do-not-store" not in payload
    assert "Контекст" in payload


def test_same_name_new_version_and_explicit_relocation(source):
    original = cards.save_recording(source, user_note="Оригинал")
    moved = source.rename(source.with_name("new-name.wav"))
    assert not cards.load_recording(moved).user_note
    assert cards.relink_recording(source, moved) == original
    cards.save_recording(moved, user_note="Архив")
    assert cards.relink_recording(source, moved).user_note == "Архив"
    moved.write_bytes(b"another recording")
    assert cards.load_recording(moved).user_note == ""


def test_broken_card_cannot_be_overwritten(source):
    rec = cards.save_recording(source, user_note="Контекст")
    path = cards.recordings_dir() / f"{rec.recording_id}.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError):
        cards.save_recording(source, overrides={})
    assert path.read_text(encoding="utf-8") == "{"


def test_note_export_is_opt_in_and_separate(source, tmp_output):
    from docx import Document
    from ui.exporters import export_all

    sample_result = SimpleNamespace(segments=[SimpleNamespace(start=0., end=1., speaker="A", text="Да")],
                                    speakers=["A"], language="ru", duration_audio=1., duration_processing=1.,
                                    no_speech=False, diarization_pending=False)
    note = "Для портфолио"
    files = export_all(sample_result, tmp_output, "example", source_path=source, user_note=note)
    payload = json.loads(files["json"].read_text(encoding="utf-8"))
    assert payload["source_file"] == source.name and payload["user_note"] == note
    assert all(note not in seg["text"] for seg in payload["segments"])
    assert note in files["txt"].read_text(encoding="utf-8").split("Расшифровка:")[0]
    assert note in [p.text for p in Document(files["docx"]).paragraphs]
    assert note not in files["srt"].read_text(encoding="utf-8")
    plain = export_all(sample_result, tmp_output, "without-note", source_path=source)
    assert "user_note" not in json.loads(plain["json"].read_text(encoding="utf-8"))


def test_diagnostics_drop_free_text(caplog):
    with caplog.at_level(logging.INFO):
        log_ui_action("queue.start", device="cpu", count=3, user_note="private note",
                      hf_token="hf_this_is_a_secret", reason="confidential transcript", scope="secret.mp4")
    assert '"count":3' in caplog.text and '"device":"cpu"' in caplog.text
    for private in ("private note", "hf_this_is_a_secret", "confidential transcript", "secret.mp4"):
        assert private not in caplog.text


def test_actual_button_activation_and_legacy_settings_alias(tmp_path, monkeypatch, caplog):
    from PySide6.QtWidgets import QApplication, QPushButton
    from ui import settings_dialog
    from ui.app_logging import install_action_logging

    app = QApplication.instance() or QApplication(["local-ui-test", "-platform", "offscreen"])
    install_action_logging(app)
    button = QPushButton("hf_secret_and_personal_recording")
    button.show()
    app.processEvents()
    with caplog.at_level(logging.INFO):
        button.click()
    button.close()
    assert '"action":"click.button"' in caplog.text
    assert "secret_and_personal" not in caplog.text
    config = tmp_path / "config.json"
    monkeypatch.setattr(settings_dialog, "CONFIG_PATH", config)
    config.write_text('{"retry_smaller_batch": true, "unrelated": 41}', encoding="utf-8")
    dialog = settings_dialog.SettingsDialog()
    assert dialog._retry_smaller_batch.isChecked()
    dialog._retry_smaller_batch.setChecked(False)
    dialog.save_config()
    saved = json.loads(config.read_text(encoding="utf-8"))
    assert saved["retry_smaller_batch"] is False and saved["auto_batch"] is False
    assert saved["unrelated"] == 41
    dialog.close()


def test_paths_override_external_model_cache_and_temp(tmp_path, monkeypatch):
    import paths
    import tempfile

    with monkeypatch.context() as m:
        m.setattr(paths, "ROOT", tmp_path)
        m.setattr(paths, "MODELS_CACHE", tmp_path / "models-cache")
        m.setattr(tempfile, "tempdir", tempfile.tempdir)
        keys = ("HF_HOME", "HF_HUB_CACHE", "HF_ASSETS_CACHE", "HF_XET_CACHE", "HF_MODULES_CACHE",
                "HF_TOKEN_PATH", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "TORCH_HOME",
                "TORCHINDUCTOR_CACHE_DIR", "MPLCONFIGDIR", "NUMBA_CACHE_DIR", "CUDA_CACHE_PATH",
                "XDG_CACHE_HOME", "NLTK_DATA", "TMP", "TEMP", "TMPDIR")
        for key in keys:
            m.setenv(key, str(tmp_path.parent / "outside"))
        paths.setup_cache_dirs()
        assert all(Path(os.environ[key]).is_relative_to(tmp_path) for key in keys)
        assert os.environ["PYANNOTE_METRICS_ENABLED"] == "false"
        assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"
        assert Path(tempfile.gettempdir()).is_relative_to(tmp_path)


def test_installer_cleans_only_its_own_scratch_directory(tmp_path, monkeypatch):
    from contextlib import nullcontext
    import launcher

    scratch = tmp_path / "tmp"
    prior = scratch / "edited-results" / "old.json"
    prior.parent.mkdir(parents=True)
    prior.write_text("editor", encoding="utf-8")
    monkeypatch.setattr(launcher, "TMP_DIR", scratch)
    monkeypatch.setattr(launcher, "CACHE_DIR", tmp_path / "pip-cache")
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(launcher, "_stream_process", lambda *args: None)
    captured = []

    def fake_pip(cmd, *, env, **kwargs):
        work = Path(env["TMP"])
        assert work.parent == scratch / "installer" and work == Path(env["TEMP"]) == Path(env["TMPDIR"])
        assert Path(env["PIP_BUILD"]).parent == work
        assert f"--cache-dir={tmp_path / 'pip-cache'}" in cmd
        (work / "payload.whl").touch()
        captured.append(work)
        return nullcontext(SimpleNamespace(returncode=0))

    monkeypatch.setattr(launcher.subprocess, "Popen", fake_pip)
    assert launcher.run_pip(["install", "test-package"], "Тест") == 0
    assert not captured[0].exists() and prior.read_text(encoding="utf-8") == "editor"


def test_packager_uses_project_cache_and_temp(tmp_path, monkeypatch):
    import build_exe

    monkeypatch.setattr(build_exe, "ROOT", tmp_path)
    def fake_build(command, *, cwd, env):
        assert "--onefile" in command
        assert all(Path(env[key]).is_relative_to(tmp_path)
                   for key in ("TMP", "TEMP", "TMPDIR", "PYINSTALLER_CONFIG_DIR"))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(build_exe.subprocess, "run", fake_build)
    build_exe.main()
