"""Persistence of split recognition jobs, without loading local models."""

import logging
from dataclasses import replace

import pytest

import transcribe
from tests.test_queue_workspace import media, window
from ui import main_window, queue_state
from ui.file_queue import FileStatus


@pytest.fixture
def armed(window, tmp_path, monkeypatch):
    monkeypatch.setattr(transcribe, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    path = media(tmp_path, "запись.wav")
    other = media(tmp_path, "другая.wav")
    window._file_queue.add_paths([path, other])
    window._active_path = path
    window._active_index = 0
    window._active_source = queue_state.file_fingerprint(path)
    window._active_config = window._build_config(path)
    window._run_paths = {path}
    assert window._arm_alignment_checkpoint(path, window._active_config)
    checkpoint, _ = transcribe.TranscribeEngine._checkpoint_location(path, window._active_config)
    assert not window._awaits_alignment(path)
    queue_state.atomic_write_json(checkpoint, {"segments": [{"text": "Расшифровка"}]})
    return path, checkpoint


def test_restart_after_atomic_checkpoint_before_worker_signal(window, armed):
    path, _ = armed
    resumed = main_window.MainWindow()
    try:
        assert resumed._awaits_alignment(path)
        assert resumed._worker is None
        assert resumed._pages.currentWidget() is resumed._intake
        assert resumed._file_queue.statuses == [FileStatus.PENDING, FileStatus.PENDING]
        assert "ждёт выравнивания" in resumed._file_queue._rows[0].accessibleDescription()
        assert not resumed._ready_export_paths()
    finally:
        logging.getLogger().removeHandler(resumed._log_panel.log_handler)
        resumed.close()
        resumed.deleteLater()


def test_checkpoint_bound_to_source_and_recognition_settings(window, armed):
    path, checkpoint = armed
    config = window._active_config
    assert window._awaits_alignment(path, replace(config, batch_size=1, diarize=False, cpu_threads=1))
    for changed in ({"language": "en"}, {"model_name": "tiny"}, {"recognition_attempt": "a" * 32}):
        assert not window._awaits_alignment(path, replace(config, **changed))
    window._on_checkpoint_ready(0, checkpoint.name, window._active_source)
    window._record_issue(0, "Ожидаем память для выравнивания", window._active_source, deferred=True)
    assert window._save_queue()
    entry, other = queue_state.load_queue()
    assert entry.align_checkpoint == checkpoint.name and entry.issue.deferred
    assert not other.align_checkpoint and other.path not in window._run_paths
    path.write_bytes(b"new source")
    assert not window._awaits_alignment(path)


def test_invalid_checkpoint_replans_only_once_per_pass(window, armed):
    path, _ = armed
    reason = "Контрольная точка недоступна"
    window._on_checkpoint_unavailable(0, reason, window._active_source)
    assert not window._awaits_alignment(path)
    assert window._run_paths == {path}
    assert window._file_queue.statuses[0] == FileStatus.PENDING
    assert not queue_state.load_queue()[0].align_checkpoint
    # A recurrent media/storage fault must not loop over the same file.
    assert window._arm_alignment_checkpoint(path, window._active_config)
    window._on_checkpoint_unavailable(0, reason, window._active_source)
    assert path not in window._run_paths
    assert window._file_queue.statuses[0] == FileStatus.ERROR
