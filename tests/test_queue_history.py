"""Finished rows may leave the visible queue without losing their recognition result."""

import json
from dataclasses import replace

import pytest
from PySide6.QtWidgets import QApplication

from ui import main_window, queue_state
from ui.exporters import export_json, load_json_result
from ui.file_queue import FileQueuePanel, FileStatus


@pytest.fixture
def windows(monkeypatch, tmp_path):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    root = tmp_path / "output"
    root.mkdir()
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"device": "cpu", "output_dir": str(root)}), encoding="utf-8")
    monkeypatch.setattr(main_window, "CONFIG_PATH", config)
    monkeypatch.setattr(queue_state, "_STATE_PATH", tmp_path / "queue.json")
    monkeypatch.setattr(FileQueuePanel, "_find_ffprobe", staticmethod(lambda: None))
    opened = []

    def create():
        w = main_window.MainWindow()
        w._run_output_dir = root
        w._show_workspace()
        opened.append(w)
        return w

    yield create
    for w in opened:
        w._dirty_paths.clear()
        w.close()
        w.deleteLater()
    app.processEvents()


def test_clear_finished_preserves_requested_speakers_and_unsaved_edits(windows, tmp_path, sample_result):
    w = windows()
    paths = [tmp_path / f"clip{i}.wav" for i in range(5)]
    for path in paths:
        path.touch()
    w._file_queue.add_paths(paths)
    for i in range(4):
        result = replace(sample_result, diarization_pending=i == 2)
        stamp = queue_state.file_fingerprint(paths[i])
        target = queue_state.saved_result_path(paths[i], stamp)
        export_json(result, target, source_path=paths[i])
        receipt = queue_state.record_completion(paths[i], stamp, {"json": target}, no_speech=False)
        w._record_saved_result(i, paths[i], receipt, auto_speakers=i == 2)
    w._file_queue.select_file(3)
    w._result_editor._table.item(0, 2).setText("Несохранённая правка")
    w._file_queue.set_checked_paths([paths[1], paths[2]])
    w._file_queue._prune_marked.trigger()
    assert w._file_queue.files == [paths[i] for i in (0, 2, 3, 4)]
    w._file_queue._prune_btn.click()
    assert w._file_queue.files == paths[2:]
    assert paths[3] in w._dirty_paths
    assert queue_state.load_queue()[0].auto_speakers

    reopened = windows()
    assert reopened._file_queue.files == paths[2:]
    assert reopened._file_queue.statuses[0] == FileStatus.TEXT_READY
    row = reopened._file_queue._rows[0]
    assert "спикеры в очереди" in row.accessibleDescription()
    for stage, text in (("waiting", "спикеры ждут памяти"), ("running", "идёт разметка спикеров")):
        reopened._set_speaker_stage(paths[2], stage)
        assert text in row.accessibleDescription()
        assert reopened._file_queue.statuses[0] == FileStatus.TEXT_READY
    reopened._file_queue.add_paths(paths[:2])
    assert reopened._file_queue.statuses[-2:] == [FileStatus.DONE, FileStatus.DONE]
    reopened._file_queue.select_file(3)
    assert reopened._rediarize_btn.isEnabled() and "заново" in reopened._rediarize_btn.text()
    assert reopened._result_editor.get_edited_result().segments == sample_result.segments
    assert reopened._waiting_indices() == [2, 0]  # remaining text, then the separate speaker job


def test_clear_migrates_legacy_receipt_and_distinguishes_replaced_media(windows, tmp_path, sample_result):
    w = windows()
    source = tmp_path / "existing.wav"
    source.touch()
    w._file_queue.add_paths([source])
    stamp = queue_state.file_fingerprint(source)
    legacy = w._run_output_dir / "existing.json"
    export_json(sample_result, legacy, source_path=source)
    receipt = queue_state.record_completion(source, stamp, {"json": legacy}, no_speech=False)
    w._record_saved_result(0, source, receipt)
    canonical = queue_state.saved_result_path(source, stamp)
    assert not canonical.exists()
    w._file_queue._prune_btn.click()
    assert not w._file_queue.files
    assert load_json_result(canonical).segments == sample_result.segments
    legacy.unlink()
    w._file_queue.add_paths([source])
    assert w._file_queue.statuses == [FileStatus.DONE]
    w._file_queue._prune_btn.click()
    source.write_bytes(b"different media")
    w._file_queue.add_paths([source])
    assert w._file_queue.statuses == [FileStatus.PENDING]
    assert w._queue_entries[source].completion is None
