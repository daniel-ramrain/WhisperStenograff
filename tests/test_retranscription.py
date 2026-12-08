"""Re-running ASR through the desktop UI, without downloading or loading a model."""

import logging
import threading
from dataclasses import replace

import pytest
from PySide6.QtWidgets import QMessageBox

import transcribe
from tests.test_queue_workspace import media, wait_for, window
from ui import main_window, queue_state, result_versions
from ui.exporters import load_json_result
from ui.file_queue import FileStatus


@pytest.fixture
def ready(window, tmp_path, sample_result):
    source = media(tmp_path, "meeting.wav")
    other = media(tmp_path, "next.wav")
    window._file_queue.add_paths([source, other])
    window._file_queue.select_file(0)
    window._change_settings(None, {"device": "cpu", "diarize": False})
    stamp = queue_state.file_fingerprint(source)
    window._on_file_finished(0, sample_result, stamp)
    # The current editor has changes that have never been saved or exported.
    table = window._result_editor._table
    table.item(0, 1).setText("Ирина")
    table.item(0, 2).setText("Моя правка до нового запуска")
    return source, stamp


def open_rerun(window, monkeypatch, response=QMessageBox.StandardButton.Yes):
    monkeypatch.setattr(QMessageBox, "question", lambda *args: response)
    if not window._params_btn.isChecked():
        window._params_btn.click()
    button = window._quick_options._retranscribe
    assert button.isVisible() and button.isEnabled()
    button.click()


@pytest.mark.parametrize("edit_during_recognition", [False, True])
def test_new_checkpoint_result_and_edit_history(
    window, tmp_path, ready, sample_result, monkeypatch, edit_during_recognition,
):
    source, stamp = ready
    started = threading.Event()
    finish = threading.Event()
    calls = []
    new = replace(sample_result, segments=[replace(sample_result.segments[0], text="Новая расшифровка")])
    monkeypatch.setattr(transcribe, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    original_config = window._build_config(source)
    original_checkpoint, _ = transcribe.TranscribeEngine._checkpoint_location(source, original_config)
    original_checkpoint.parent.mkdir()
    original_checkpoint.write_text("Предыдущий проход", encoding="utf-8")

    class Engine:
        def run(self, path, config, **kwargs):
            calls.append((path, config))
            started.set()
            assert finish.wait(5)
            return new

    monkeypatch.setattr(window, "_ensure_engine", Engine)
    open_rerun(window, monkeypatch)
    try:
        wait_for(started.is_set)
        attempt = queue_state.load_queue()[0].recognition_attempt
        assert attempt and calls[0][1].recognition_attempt == attempt
        fresh_checkpoint, _ = transcribe.TranscribeEngine._checkpoint_location(source, calls[0][1])
        assert fresh_checkpoint != original_checkpoint and not fresh_checkpoint.exists()
        assert original_checkpoint.read_text(encoding="utf-8") == "Предыдущий проход"
        previous, = result_versions.list_versions(source, stamp)
        old = load_json_result(previous).segments[0]
        assert (old.speaker, old.text) == ("Ирина", "Моя правка до нового запуска")
        if edit_during_recognition:
            window._result_editor._table.item(0, 2).setText("Моя правка во время запуска")
    finally:
        finish.set()
    wait_for(lambda: window._worker is None)
    completed, untouched = queue_state.load_queue()
    assert not completed.recognition_attempt and untouched.completion is None
    assert calls[0][0] == source and len(calls) == 1
    assert completed.completion.has_current_transcript(source)
    assert load_json_result(completed.completion.json_path).segments == new.segments
    assert window._result_editor._table.item(0, 2).text() == "Новая расшифровка"
    history = result_versions.list_versions(source, stamp)
    assert [load_json_result(file).segments[0].text for file in history] == (
        ["Моя правка во время запуска", "Моя правка до нового запуска"]
        if edit_during_recognition else ["Моя правка до нового запуска"]
    )


def test_refusing_rerun_leaves_dirty_editor_and_all_rows_untouched(window, ready, monkeypatch):
    source, stamp = ready
    monkeypatch.setattr(window, "_ensure_engine", lambda: pytest.fail("Engine started after cancellation"))
    open_rerun(window, monkeypatch, QMessageBox.StandardButton.No)
    assert not result_versions.list_versions(source, stamp)
    assert source in window._dirty_paths and not window._queue_entries[source].recognition_attempt
    assert window._file_queue.statuses == [FileStatus.DONE, FileStatus.PENDING]


def test_failed_rerun_keeps_saved_receipt_and_opens_old_editor(window, ready, monkeypatch):
    source, stamp = ready

    class Engine:
        def run(self, path, config, **kwargs):
            raise RuntimeError("Искусственная ошибка распознавания")

    monkeypatch.setattr(window, "_ensure_engine", Engine)
    open_rerun(window, monkeypatch)
    wait_for(lambda: window._worker is None)
    saved = queue_state.load_queue()[0]
    assert not saved.recognition_attempt and saved.completion.has_current_transcript(source)
    assert window._file_queue.statuses == [FileStatus.DONE, FileStatus.PENDING]
    stored = load_json_result(saved.completion.json_path).segments[0]
    assert (stored.speaker, stored.text) == ("Ирина", "Моя правка до нового запуска")
    assert len(result_versions.list_versions(source, stamp)) == 1


def test_version_write_failure_stops_before_new_recognition(window, ready, monkeypatch):
    source, _ = ready
    notices = []

    def full_disk(*_):
        raise OSError("Недостаточно места")

    monkeypatch.setattr(result_versions, "save_version", full_disk)
    monkeypatch.setattr(QMessageBox, "warning", lambda parent, title, text: notices.append(text))
    monkeypatch.setattr(window, "_ensure_engine", lambda: pytest.fail("Started without a saved version"))
    open_rerun(window, monkeypatch)
    entry = queue_state.load_queue()[0]
    assert notices and not entry.recognition_attempt and entry.completion.has_current_transcript(source)
    assert load_json_result(entry.completion.json_path).segments[0].text == "Моя правка до нового запуска"


def test_rerun_joins_existing_memory_wait_without_resetting_other_files(window, ready, monkeypatch):
    source, _ = ready
    _, other = window._file_queue.files
    window._run_paths = {other}
    window._queue_paused = True
    window._memory_deferrals[other] = 1
    window._begin_memory_resume("Ожидаю запас памяти")
    monkeypatch.setattr(window, "_ensure_engine", lambda: pytest.fail("Started without memory check"))
    open_rerun(window, monkeypatch)
    assert queue_state.load_queue()[0].recognition_attempt
    assert window._run_paths == {source, other} and window._memory_deferrals[other] == 1
    assert window._memory_resume_timer.isActive()
    window._on_stop()


@pytest.mark.parametrize("restart_app", [False, True])
def test_stop_resumes_same_attempt_and_keeps_old_text_until_success(
    window, ready, sample_result, monkeypatch, restart_app,
):
    source, stamp = ready
    attempts = []
    started = threading.Event()
    finish = threading.Event()

    class Engine:
        def run(self, path, config, **kwargs):
            attempts.append(config.recognition_attempt)
            started.set()
            assert finish.wait(5)
            if kwargs["should_stop"]():
                raise transcribe.TranscriptionCancelled()
            return sample_result

    monkeypatch.setattr(window, "_ensure_engine", Engine)
    open_rerun(window, monkeypatch)
    try:
        wait_for(started.is_set)
        window._on_stop()
    finally:
        finish.set()
    wait_for(lambda: window._worker is None)
    interrupted = queue_state.load_queue()[0]
    assert interrupted.recognition_attempt == attempts[0]
    assert interrupted.completion.has_current_transcript(source)
    assert window._file_queue.statuses == [FileStatus.PENDING, FileStatus.PENDING]
    assert load_json_result(interrupted.completion.json_path).segments[0].text == "Моя правка до нового запуска"
    if restart_app:
        window.close()
        resumed = main_window.MainWindow()
    else:
        resumed = window
    try:
        assert resumed._file_queue.statuses == [FileStatus.PENDING, FileStatus.PENDING]
        assert resumed._queue_entries[source].recognition_attempt == interrupted.recognition_attempt
        resumed._open_intake(source)
        assert resumed._intake._start_one.text() == "Продолжить распознавание"
        resumed._show_workspace()
        resumed._file_queue.select_file(0)
        assert resumed._result_editor._table.item(0, 2).text() == "Моя правка до нового запуска"
        resumed._params_btn.setChecked(True)
        resumed._update_record_actions()
        assert not resumed._quick_options._retranscribe.isEnabled()
        monkeypatch.setattr(resumed, "_ensure_engine", Engine)
        monkeypatch.setattr(resumed, "_memory_candidate", lambda indices, **opts: (indices[0], []))
        resumed._open_intake(source)
        resumed._intake._start_one.click()
        wait_for(lambda: resumed._worker is None)
    finally:
        if restart_app:
            logging.getLogger().removeHandler(resumed._log_panel.log_handler)
            resumed.close()
            resumed.deleteLater()
    assert attempts == [interrupted.recognition_attempt] * 2
    assert not queue_state.load_queue()[0].recognition_attempt
    assert len(result_versions.list_versions(source, stamp)) == 1
