import json
from dataclasses import replace

import pytest
from PySide6.QtWidgets import QProgressDialog

from ui import main_window, queue_state
from ui.exporters import load_json_result
from tests.test_queue_workspace import media, wait_for, window


def select_formats(w, *formats):
    for extension, check in w._format_checks.items():
        check.setChecked(extension in formats)


def test_export_ready_includes_edited_and_offline_transcripts_and_keeps_selection(
    window, tmp_path, sample_result, monkeypatch,
):
    w = window
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first = media(tmp_path / "a", "talk.wav")
    second = media(tmp_path / "b", "talk.wav")
    pending = media(tmp_path, "next.wav")
    w._file_queue.add_paths([first, second, pending])
    w._on_file_finished(0, sample_result, queue_state.file_fingerprint(first))
    w._active_text_first = True
    w._on_file_finished(1, replace(sample_result, diarization_pending=True), queue_state.file_fingerprint(second))
    w._active_text_first = False
    w._file_queue.select_file(0)
    w._result_editor._table.item(0, 2).setText("Правка первого")
    w._save_note(first, "Первая заметка")
    w._save_note(second, "Вторая заметка")
    second.rename(tmp_path / "moved.wav")
    w._file_queue.select_file(2)
    w._include_note.setChecked(True)
    dest = tmp_path / "exported"
    monkeypatch.setattr(main_window, "_load_config", lambda: {"output_dir": str(dest)})
    select_formats(w, "json", "txt")
    assert w._export_all_btn.isEnabled() and not w._export_current_action.isEnabled()
    assert "(2)" in w._export_ready_action.text()
    w._export_ready_action.trigger()
    wait_for(lambda: w._batch_export is None)
    results = [json.loads(p.read_text(encoding="utf-8")) for p in dest.glob("*.json")]
    assert len(results) == 2 and len(list(dest.glob("*.txt"))) == 2
    assert not list(dest.glob("*.docx")) and not list(dest.glob("*.srt"))
    assert {(r["source_path"], r["segments"][0]["text"], r["user_note"]) for r in results} == {
        (str(first), "Правка первого", "Первая заметка"), (str(second), sample_result.segments[0].text, "Вторая заметка")
    }
    assert w._open_path == pending and first in w._dirty_paths
    assert load_json_result(w._queue_entries[first].completion.json_path).segments[0].text == sample_result.segments[0].text
    assert w._queue_entries[second].auto_speakers and w._queue_entries[pending].completion is None


def test_batch_continues_after_corrupt_result_and_uses_ready_set_from_click(window, tmp_path, sample_result, monkeypatch):
    w = window
    paths = [media(tmp_path, f"{i}.wav") for i in range(3)]
    w._file_queue.add_paths(paths)
    for index in range(2):
        w._on_file_finished(index, sample_result, queue_state.file_fingerprint(paths[index]))
    dest = tmp_path / "batch"
    monkeypatch.setattr(main_window, "_load_config", lambda: {"output_dir": str(dest)})
    select_formats(w, "json")
    w._queue_entries[paths[0]].completion.json_path.write_bytes(b"damaged")
    w._on_export_ready()
    w._on_file_finished(2, sample_result, queue_state.file_fingerprint(paths[2]))
    wait_for(lambda: w._batch_export is None)
    assert [p.name for p in dest.iterdir()] == ["1.json"]
    assert "1 из 2" in w._export_status.text() and "ошибок: 1" in w._export_status.text()


def test_default_action_exports_only_open_result_and_respects_formats(window, tmp_path, sample_result, monkeypatch):
    w = window
    paths = [media(tmp_path, f"{i}.wav") for i in range(2)]
    w._file_queue.add_paths(paths)
    for index, path in enumerate(paths):
        w._on_file_finished(index, sample_result, queue_state.file_fingerprint(path))
    w._file_queue.select_file(1)
    dest = tmp_path / "single"
    monkeypatch.setattr(main_window, "_load_config", lambda: {"output_dir": str(dest)})
    select_formats(w)
    w._on_export_ready()
    assert w._batch_export is None and not dest.exists()
    select_formats(w, "txt")
    assert w._export_current_action.isEnabled()
    w._export_all_btn.click()
    assert [p.name for p in dest.iterdir()] == ["1.txt"]


@pytest.mark.parametrize("close_app", [False, True])
def test_cancel_or_close_stops_batch_between_files(window, tmp_path, sample_result, monkeypatch, close_app):
    w = window
    sources = [media(tmp_path, f"clip{i}.wav") for i in range(3)]
    w._file_queue.add_paths(sources)
    for i, source in enumerate(sources):
        w._on_file_finished(i, sample_result, queue_state.file_fingerprint(source))
    dest = tmp_path / "partial"
    monkeypatch.setattr(main_window, "_load_config", lambda: {"output_dir": str(dest)})
    select_formats(w, "txt")
    w._on_export_ready()
    w._advance_batch_export()
    progress = w.findChild(QProgressDialog)
    assert progress is not None
    if close_app:
        w.close()
    else:
        progress.cancel()
        wait_for(lambda: w._batch_export is None)
        assert "экспорт остановлен" in w._export_status.text()
    assert w._batch_export is None and not w._batch_timer.isActive()
    assert [p.name for p in dest.iterdir()] == ["clip0.txt"]
    assert all(w._queue_entries[p].completion.has_current_transcript(p) for p in sources)
