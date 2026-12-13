"""Interaction between queue updates, the open transcript and session drafts."""

import json
import logging
import threading
import time
from dataclasses import replace

import pytest
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from transcribe import Step, TranscriptionCancelled, TranscribeResult
from ui import main_window, queue_state
from ui.file_queue import FileQueuePanel, FileStatus


@pytest.fixture
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    output = tmp_path / "output"
    output.mkdir()
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"device": "cpu", "output_dir": str(output)}), encoding="utf-8")
    monkeypatch.setattr(main_window, "CONFIG_PATH", config)
    monkeypatch.setattr(queue_state, "_STATE_PATH", tmp_path / "queue.json")
    monkeypatch.setattr(FileQueuePanel, "_find_ffprobe", staticmethod(lambda: None))
    w = main_window.MainWindow()
    w._show_workspace()
    monkeypatch.setattr(w, "_memory_candidate", lambda indices, **options: (indices[0], []))
    w._run_output_dir = output
    w.show()
    app.processEvents()
    yield w
    if w._worker is not None:
        w._worker.request_stop()
        w._worker.wait(3000)
        app.processEvents()
    w._dirty_paths.clear()
    logging.getLogger().removeHandler(w._log_panel.log_handler)
    w.close()
    w.deleteLater()
    app.processEvents()


def media(tmp_path, name):
    path = tmp_path / name
    path.touch()
    return path


@pytest.mark.parametrize(("speaker_goals", "first_silent", "initial", "final"), [
    ((True, True), False, "Текст 0/2  ·  Спикеры 0/2", "Текст 2/2  ·  Спикеры 2/2"),
    ((True, False), False, "Текст 0/2  ·  Спикеры 0/1", "Текст 2/2  ·  Спикеры 1/1"),
    ((False, False), False, "Текст 0/2", "Текст 2/2"),
    ((True, True), True, "Текст 0/2  ·  Спикеры 0/2", "Текст 2/2  ·  Спикеры 1/1  ·  Без речи: 1"),
], ids=["both", "mixed", "text-only", "silence"])
def test_batch_summary_counts_only_requested_stages_and_keeps_final_result(
    window, tmp_path, sample_result, monkeypatch, speaker_goals, first_silent, initial, final,
):
    a, b, old = (media(tmp_path, name) for name in ("a.wav", "b.wav", "old.wav"))
    window._file_queue.add_paths([a, b, old], animate=False)
    window._on_file_finished(2, sample_result, queue_state.file_fingerprint(old))
    window._change_settings(None, {"diarize": speaker_goals[0], "archive_mode": False})
    window._change_settings(b, {"diarize": speaker_goals[1]})
    entered, finish = threading.Event(), threading.Event()

    class Engine:
        def run(self, path, config, **kwargs):
            if path == a:
                entered.set()
                assert finish.wait(5)
                if first_silent:
                    return TranscribeResult()
            return sample_result

    monkeypatch.setattr(window, "_ensure_engine", Engine)
    window._start_pass([0, 1], include_new=False)
    try:
        wait_for(entered.is_set)
        assert window._progress_card._queue_summary.text() == initial
    finally:
        finish.set()
    wait_for(lambda: window._worker is None)
    assert window._run_paths is None
    assert window._progress_card._queue_summary.text() == final


def test_restored_queue_summary_shows_both_ready_files(window, tmp_path, sample_result):
    files = [media(tmp_path, name) for name in ("first.wav", "second.wav")]
    window._file_queue.add_paths(files, animate=False)
    for index, path in enumerate(files):
        window._on_file_finished(index, sample_result, queue_state.file_fingerprint(path))

    reopened = main_window.MainWindow()
    try:
        assert reopened._progress_card._queue_summary.text() == "Готово 2 из 2"
    finally:
        logging.getLogger().removeHandler(reopened._log_panel.log_handler)
        reopened.close()
        reopened.deleteLater()


def test_unavailable_cuda_persists_all_failed_rows_in_one_write(window, tmp_path, monkeypatch):
    from ui.hardware import MemoryInfo
    files = [media(tmp_path, f"clip-{i}.wav") for i in range(8)]
    window._file_queue.add_paths(files, animate=False)
    window._change_settings(None, {"device": "cuda"})
    monkeypatch.setattr(main_window, "get_memory_info", lambda **options: MemoryInfo(False))
    writes = []
    monkeypatch.setattr(queue_state, "save_queue", lambda entries: writes.append(list(entries)) or True)
    actual = main_window.MainWindow._memory_candidate(window, list(range(len(files))))
    assert actual == (None, [])
    assert len(writes) == 1
    assert all(entry.issue and "CUDA" in entry.issue.reason for entry in writes[0])
    assert window._file_queue.statuses == [FileStatus.ERROR] * len(files)


@pytest.mark.parametrize("background", [False, True])
def test_finishing_another_file_preserves_live_edit_and_manual_export(
    window, tmp_path, sample_result, background,
):
    w = window
    w._change_settings(None, {"background_cpu": background})
    a, b = media(tmp_path, "A.wav"), media(tmp_path, "B.wav")
    queue = w._file_queue
    queue.add_paths([a, b])
    queue.select_file(0)
    assert w._result_editor._empty_hint.text() == FileStatus.PENDING
    w._on_file_started(0, a.name)
    assert w._result_editor._empty_hint.text() == FileStatus.PROCESSING
    w._on_file_finished(0, sample_result, queue_state.file_fingerprint(a))
    table = w._result_editor._table
    table.item(0, 1).setText("Анна")
    item = table.item(1, 2)
    table.setCurrentItem(item)
    table.editItem(item)
    field = table.indexWidget(table.currentIndex())
    field.setText("Исправление без Enter")

    w._on_file_started(1, b.name)
    w._on_file_finished(1, TranscribeResult(), queue_state.file_fingerprint(b))
    assert w._open_path == a
    assert table.indexWidget(table.currentIndex()) is field
    assert field.text() == "Исправление без Enter"
    queue.select_file(1)
    assert "Речь не обнаружена" in w._result_editor._header.text()
    assert not w._copy_btn.isEnabled()
    queue.select_file(0)
    assert w._result_editor.current_cell() == (1, 2)
    assert table.currentItem().text() == "Исправление без Enter"
    assert table.item(0, 1).text() == "Анна"
    assert a.name in w._result_editor._header.text()
    assert "Есть правки" in w._result_editor._header.text()

    archive = w._queue_entries[a].completion.json_path
    original = archive.read_bytes()
    for extension, check in w._format_checks.items():
        check.setChecked(extension == "txt")
    w._on_export_all()
    assert "Исправление без Enter" in (w._run_output_dir / "A.txt").read_text(encoding="utf-8")
    assert archive.read_bytes() == original
    assert w._queue_entries[a].completion.is_current(a)
    queue.select_file(1)
    queue.select_file(0)
    assert table.currentItem().text() == "Исправление без Enter"
    assert "Есть правки" in w._result_editor._header.text()
    w._on_save_result()
    assert "Есть правки" not in w._result_editor._header.text()
    reopened = main_window.MainWindow()
    reopened._show_workspace()
    try:
        reopened._file_queue.select_file(0)
        assert reopened._result_editor._table.item(1, 2).text() == "Исправление без Enter"
        assert reopened._result_editor._table.item(0, 1).text() == "Анна"
    finally:
        logging.getLogger().removeHandler(reopened._log_panel.log_handler)
        reopened.close()
        reopened.deleteLater()


def test_discard_dialog_guards_queue_removal_and_close(window, tmp_path, sample_result):
    w = window
    a = media(tmp_path, "Исправленная запись.wav")
    w._file_queue.add_paths([a])
    w._on_file_finished(0, sample_result, queue_state.file_fingerprint(a))
    w._result_editor._table.item(0, 2).setText("Черновик")

    prompts = []

    def answer(role):
        def click():
            dialog = QApplication.activeModalWidget()
            prompts.append(dialog.informativeText())
            next(button for button in dialog.buttons() if dialog.buttonRole(button) == role).click()
        QTimer.singleShot(0, click)

    answer(QMessageBox.ButtonRole.RejectRole)
    w._file_queue._on_clear()
    assert w._file_queue.files == [a]
    answer(QMessageBox.ButtonRole.RejectRole)
    event = QCloseEvent()
    w.closeEvent(event)
    assert not event.isAccepted()
    assert w._open_path == a
    answer(QMessageBox.ButtonRole.DestructiveRole)
    w._file_queue._on_remove_selected()
    assert w._file_queue.files == []
    assert w._open_path is None
    assert not w._dirty_paths
    assert prompts == [str(a)] * 3


def test_restored_queue_opens_archived_silence_on_click(window, tmp_path):
    a = media(tmp_path, "Тишина.wav")
    pending = media(tmp_path, "В очереди.wav")
    window._file_queue.add_paths([a, pending])
    window._on_file_finished(0, TranscribeResult(), queue_state.file_fingerprint(a))

    reopened = main_window.MainWindow()
    reopened._show_workspace()
    try:
        assert reopened._file_queue.statuses == [FileStatus.NO_SPEECH, FileStatus.PENDING]
        assert reopened._progress_card._queue_summary.text() == "Готово 1 из 2"
        assert reopened._open_path is None
        reopened._file_queue.select_file(0)
        assert reopened._open_path == a
        assert reopened._current_results[a].no_speech
        assert not reopened._copy_btn.isEnabled()
        reopened._file_queue.select_file(1)
        assert reopened._result_editor._empty_hint.text() == FileStatus.PENDING
    finally:
        logging.getLogger().removeHandler(reopened._log_panel.log_handler)
        reopened.close()
        reopened.deleteLater()


@pytest.mark.parametrize("save_during_job", [False, True])
def test_speaker_recalculation_preserves_edits_and_uses_saved_timestamps(
    window, tmp_path, sample_result, monkeypatch, save_during_job,
):
    w = window
    path = media(tmp_path, "Беседа.wav")
    w._file_queue.add_paths([path])
    stamp = queue_state.file_fingerprint(path)
    original = list(sample_result.segments)
    original[0] = replace(original[0], start=0.123456)
    sample_result = replace(sample_result, segments=original)
    w._on_file_finished(0, sample_result, stamp)
    table = w._result_editor._table
    table.item(0, 2).setText("Сохранённая правка")
    w._on_save_result()
    table.item(0, 2).setText("Новый черновик")
    release = threading.Event()
    received = []

    class Engine:
        def diarize_result(self, path, result, config, *, on_progress, should_stop):
            received.append(result)
            on_progress(Step.DIARIZE, 0.45, "Извлечение признаков голосов…")
            on_progress(Step.DIARIZE, 0.51, "")
            assert release.wait(4)
            segments = [replace(segment, speaker="SPEAKER_05") for segment in result.segments]
            return replace(result, segments=segments)

    monkeypatch.setattr(w, "_ensure_engine", Engine)
    w._change_settings(None, {"diarize": False})
    archive = w._run_output_dir / f"{path.stem}.json"
    before = archive.read_bytes()
    assert w._rediarize_btn.isEnabled()
    w._on_rediarize()
    try:
        wait_for(lambda: w._progress_card._percent.text() == "51%")
        assert w._progress_card._status.text() == "Извлечение признаков голосов…"
        table.item(0, 2).setText("Правка во время разметки")
        if save_during_job:
            w._on_save_result()
    finally:
        release.set()
    wait_for(lambda: w._worker is None)

    assert received[0].segments[0].text == "Сохранённая правка"
    assert (path in w._dirty_paths) == (not save_during_job)
    assert table.item(0, 2).text() == "Правка во время разметки"
    assert table.item(0, 1).text() == "SPEAKER_05"
    assert archive.read_bytes() == before
    reopened = main_window.MainWindow()
    reopened._show_workspace()
    try:
        reopened._file_queue.select_file(0)
        result = reopened._current_results[path]
        assert result.segments[0].text == ("Правка во время разметки" if save_during_job else "Сохранённая правка")
        assert result.segments[0].speaker == "SPEAKER_05"
        assert [(segment.start, segment.end) for segment in result.segments] == [
            (round(segment.start, 3), round(segment.end, 3)) for segment in sample_result.segments
        ]
    finally:
        logging.getLogger().removeHandler(reopened._log_panel.log_handler)
        reopened.close()
        reopened.deleteLater()


def test_archive_text_recovers_after_queue_write_failure_then_resumes(
    window, tmp_path, sample_result, monkeypatch,
):
    w = window
    w._change_settings(None, {"archive_mode": True})
    first, second = [media(tmp_path, name) for name in ("speech.wav", "silence.wav")]
    w._file_queue.add_paths([first, second])
    calls = []

    class Engine:
        def run(self, path, config, **kwargs):
            calls.append(path)
            assert not config.diarize
            return sample_result if path == first else TranscribeResult()

    monkeypatch.setattr(w, "_ensure_engine", Engine)
    save_queue = queue_state.save_queue
    monkeypatch.setattr(queue_state, "save_queue", lambda entries: False)
    w._on_start()
    wait_for(lambda: w._worker is None)
    assert w._file_queue.statuses == [FileStatus.UNSAVED, FileStatus.PENDING]
    assert queue_state.load_queue()[0].completion is None
    portable = w._run_output_dir / "speech.json"
    assert json.loads(portable.read_text(encoding="utf-8"))["diarization_pending"] is True

    monkeypatch.setattr(queue_state, "save_queue", save_queue)
    reopened = main_window.MainWindow()
    reopened._show_workspace()
    try:
        assert reopened._effective_settings()["archive_mode"]
        assert reopened._file_queue.statuses == [FileStatus.TEXT_READY, FileStatus.PENDING]
        monkeypatch.setattr(reopened, "_memory_candidate", lambda indices: (indices[0], []))
        monkeypatch.setattr(reopened, "_ensure_engine", Engine)
        reopened._on_start()
        wait_for(lambda: reopened._worker is None)
        assert calls == [first, second]
        assert reopened._file_queue.statuses == [FileStatus.TEXT_READY, FileStatus.NO_SPEECH]
        assert [entry.completion.diarization_pending for entry in queue_state.load_queue()] == [True, False]
    finally:
        logging.getLogger().removeHandler(reopened._log_panel.log_handler)
        reopened.close()
        reopened.deleteLater()


def test_archive_retry_keeps_text_saved_while_recognition_was_pending(window, tmp_path, sample_result):
    w = window
    path = media(tmp_path, "retry.wav")
    w._change_settings(None, {"archive_mode": True})
    w._file_queue.add_paths([path])
    stamp = queue_state.file_fingerprint(path)
    edited = list(sample_result.segments)
    edited[0] = replace(edited[0], text="Сохранённая правка при повторе")
    saved = replace(sample_result, segments=edited, diarization_pending=True)
    canonical = queue_state.saved_result_path(path, stamp)
    main_window.export_json(saved, canonical, source_path=path)

    w._on_file_finished(0, sample_result, stamp)

    receipt = w._queue_entries[path].completion
    assert receipt.diarization_pending and receipt.json_path == canonical
    assert main_window.load_json_result(canonical).segments == edited
    assert main_window.load_json_result(w._run_output_dir / "retry.json").segments == edited


def test_refresh_preserves_legacy_editor_text_outside_launcher_temp(window, tmp_path, sample_result):
    from ui.exporters import export_all

    w = window
    path = media(tmp_path, "legacy.wav")
    w._file_queue.add_paths([path])
    stamp = queue_state.file_fingerprint(path)
    outputs = export_all(sample_result, w._run_output_dir, path.stem, source_path=path)
    receipt = queue_state.record_completion(path, stamp, outputs, no_speech=False)
    w._queue_entries[path] = queue_state.QueueEntry(path, receipt)
    canonical = queue_state.saved_result_path(path, stamp)
    legacy = queue_state._STATE_PATH.parent / "edited-results" / canonical.name
    segments = [replace(sample_result.segments[0], text="Старые сохранённые правки"), *sample_result.segments[1:]]
    main_window.export_json(replace(sample_result, segments=segments), legacy, source_path=path)
    assert not canonical.exists()

    w._refresh_completed()

    assert main_window.load_json_result(canonical).segments == segments
    assert main_window.load_json_result(legacy).segments == segments
    assert canonical.parent.name == "result-state"


def test_assign_one_speaker_to_selected_text_without_running_models(window, tmp_path, sample_result, monkeypatch):
    w = window
    paths = [media(tmp_path, name) for name in ("first.wav", "second.wav", "third.wav", "pending.wav")]
    w._change_settings(None, {"archive_mode": True})
    w._file_queue.add_paths(paths)
    text = replace(sample_result, diarization_pending=True)
    for index in range(3):
        w._on_file_finished(index, text, queue_state.file_fingerprint(paths[index]))
    monkeypatch.setattr(w, "_ensure_engine", object)
    w._file_queue.select_file(0)
    w._file_queue.set_checked_paths([paths[0], paths[2]])
    w._commands.one_speaker.trigger()
    wait_for(lambda: w._worker is None)
    assert w._file_queue.statuses == [FileStatus.DONE, FileStatus.TEXT_READY, FileStatus.DONE, FileStatus.PENDING]
    for index, entry in enumerate(queue_state.load_queue()[:3]):
        result = main_window.load_json_result(entry.completion.json_path)
        assert result.speakers == (sample_result.speakers if index == 1 else ["SPEAKER_00"])


@pytest.mark.parametrize("failure", ["cancel", "error"])
def test_speaker_pass_failure_or_stop_keeps_finished_text(window, tmp_path, sample_result, monkeypatch, failure):
    w = window
    path = media(tmp_path, "speaker.wav")
    w._change_settings(None, {"archive_mode": True})
    w._file_queue.add_paths([path])
    text = replace(sample_result, diarization_pending=True)
    w._on_file_finished(0, text, queue_state.file_fingerprint(path))
    before = w._queue_entries[path].completion
    started = threading.Event()

    class Engine:
        def diarize_result(self, path, result, config, *, on_progress, should_stop):
            started.set()
            if failure == "error":
                raise RuntimeError("could not diarize")
            deadline = time.monotonic() + 4
            while not should_stop() and time.monotonic() < deadline:
                time.sleep(0.005)
            raise TranscriptionCancelled()

    monkeypatch.setattr(w, "_ensure_engine", Engine)
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: None)
    w._rediarize_btn.click()
    wait_for(started.is_set)
    if failure == "cancel":
        w._on_stop()
    wait_for(lambda: w._worker is None)
    assert w._file_queue.statuses == [FileStatus.TEXT_READY]
    assert queue_state.load_queue()[0].completion == before
    assert before.is_current(path)


@pytest.mark.parametrize("source_replaced", [False, True])
def test_failed_queue_write_pauses_and_retries_receipt_without_asr(
    window, tmp_path, sample_result, monkeypatch, source_replaced,
):
    w = window
    first, second = [media(tmp_path, name) for name in ("first.wav", "second.wav")]
    w._file_queue.add_paths([first, second])
    calls = []

    class Engine:
        def run(self, path, config, **kwargs):
            calls.append(path)
            return sample_result

    monkeypatch.setattr(w, "_ensure_engine", Engine)
    save_queue = queue_state.save_queue
    monkeypatch.setattr(queue_state, "save_queue", lambda entries: False)
    w._on_start()
    wait_for(lambda: w._worker is None)
    assert calls == [first]
    assert w._file_queue.statuses == [FileStatus.UNSAVED, FileStatus.PENDING]
    assert (w._run_output_dir / "first.json").is_file()
    assert queue_state.load_queue()[0].completion is None
    assert not w._start_btn.isEnabled()

    if source_replaced:
        first.write_bytes(b"replacement source")
    monkeypatch.setattr(queue_state, "save_queue", save_queue)
    w._retry_queue_save_btn.click()
    assert calls == [first]
    receipt = queue_state.load_queue()[0].completion
    if source_replaced:
        assert receipt is None
        assert w._file_queue.statuses == [FileStatus.PENDING, FileStatus.PENDING]
    else:
        assert receipt.is_current(first)
        assert w._file_queue.statuses == [FileStatus.DONE, FileStatus.PENDING]


@pytest.mark.parametrize("by_closing", [False, True])
def test_stop_after_current_waits_for_receipt_and_does_not_start_next(
    window, tmp_path, sample_result, monkeypatch, by_closing,
):
    w = window
    first, second = [media(tmp_path, name) for name in ("first.wav", "second.wav")]
    calls = []
    release = threading.Event()
    started = threading.Event()

    class Engine:
        def run(self, path, config, *, on_progress, should_stop, on_partial=None):
            calls.append(path)
            started.set()
            while not release.wait(0.01):
                assert not should_stop()
            return sample_result

    monkeypatch.setattr(w, "_ensure_engine", Engine)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    w._file_queue.add_paths([first, second])
    w._on_start()
    try:
        wait_for(started.is_set)
        if by_closing:
            event = QCloseEvent()
            w.closeEvent(event)
            assert not event.isAccepted()
            assert w.isVisible()
        else:
            w._progress_card._after_file_btn.click()
        assert w._worker is not None
        assert w._worker.stop_requested
        assert not w._worker._cancel_requested
    finally:
        release.set()
    wait_for(lambda: w._worker is None)
    if by_closing:
        wait_for(lambda: not w.isVisible())
    assert calls == [first]
    assert w._file_queue.statuses == [FileStatus.DONE, FileStatus.PENDING]
    assert queue_state.load_queue()[0].completion.is_current(first)


def test_inline_recommendation_is_explicit_scoped_and_rechecked(window, tmp_path, monkeypatch):
    from ui.hardware import MemoryInfo

    w = window
    ready, pending = (media(tmp_path, name) for name in ("ready.wav", "pending.wav"))
    w._file_queue.add_paths([ready, pending])
    w._change_settings(None, {"device": "cpu", "compute_type": "int8", "model": "large-v3",
                              "batch_size": 1, "diarize": False})
    w._open_intake(pending)
    w._intake.set_durations({ready: 700.0, pending: 600.0})
    # Enough for a smaller model, but not the selected large-v3.
    free = MemoryInfo(False, ram_total_gb=16, ram_free_gb=3.9)
    w._intake._memory_ready(free, False)
    assert w._intake._suggest.isVisible()
    assert w._effective_settings(pending)["model"] == "large-v3"
    w._intake._suggest.click()
    assert w._effective_settings(pending)["model"] != "large-v3"
    assert w._effective_settings(ready)["model"] == "large-v3"
    # Admission takes a fresh reading; a fit at setup time is not a reservation.
    monkeypatch.setattr(w, "_memory_candidate", main_window.MainWindow._memory_candidate.__get__(w))
    monkeypatch.setattr(main_window, "get_memory_info",
                        lambda **opts: MemoryInfo(False, ram_total_gb=16, ram_free_gb=1.0))
    monkeypatch.setattr(w._file_queue, "duration_stats", lambda indices: (600.0, 0))
    assert w._admit_next([1]) is None
    assert w._file_queue.statuses == [FileStatus.PENDING, FileStatus.DEFERRED]


def wait_for(predicate):
    deadline = time.monotonic() + 8
    while not predicate() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.005)
    assert predicate()


@pytest.mark.parametrize("stop_first", [False, True])
def test_append_during_real_worker_pass(window, tmp_path, sample_result, monkeypatch, stop_first):
    w = window
    files = [media(tmp_path, name) for name in ("first.wav", "second.wav", "third.wav")]
    calls = []
    release = threading.Event()

    class Engine:
        def run(self, path, config, *, on_progress, should_stop, on_partial=None):
            calls.append(path)
            on_progress(Step.TRANSCRIBE, 0.5, "")
            while not release.wait(0.01):
                if should_stop():
                    raise TranscriptionCancelled()
            return sample_result

    engine = Engine()
    monkeypatch.setattr(w, "_ensure_engine", lambda: engine)
    w._file_queue.add_paths(files[:2])
    w._file_queue.select_file(0)
    w._on_start()
    card = w._progress_card
    try:
        wait_for(lambda: card._percent.text() != "")
        status = (card._status.text(), card._percent.text(), card._eta_label.text())
        w._file_queue.add_paths([files[2], files[0]])
        assert card._file_label.text() == "Файл 1 из 3 · first.wav"
        assert (card._status.text(), card._percent.text(), card._eta_label.text()) == status
        assert w._file_queue.selected_path == files[0]
        assert w._file_queue.statuses == [FileStatus.PROCESSING, FileStatus.PENDING, FileStatus.PENDING]
        if stop_first:
            w._on_stop()
            wait_for(lambda: w._worker is None)
            assert calls == files[:1]
            assert w._file_queue.statuses == [FileStatus.PENDING] * 3
            assert w._resume_btn.isVisible()
            w._on_start()
    finally:
        release.set()
    wait_for(lambda: w._worker is None)
    assert calls == (files[:1] if stop_first else []) + files
    assert w._file_queue.statuses == [FileStatus.DONE] * 3
    assert w._open_path == files[0]
    assert all(entry.completion.is_current(entry.path) for entry in queue_state.load_queue())


@pytest.fixture
def gated_engine(window, sample_result, monkeypatch):
    """Keep the first file active while the real queue receives user commands."""
    from dataclasses import replace

    class Engine:
        def __init__(self):
            self.release = threading.Event()
            self.calls = []
            self.events = []

        def memory_candidate(self, indices):
            files = window._file_queue.files
            self.events.append(("preflight", [files[indices[0]]]))
            return indices[0], []

        def run(self, path, config, *, on_progress, should_stop, on_partial=None):
            self.calls.append(path)
            self.events.append(("start", path))
            on_progress(Step.TRANSCRIBE, 0.25, "")
            if len(self.calls) == 1:
                while not self.release.wait(0.01):
                    if should_stop():
                        raise TranscriptionCancelled()
            if should_stop():
                raise TranscriptionCancelled()
            segment = replace(sample_result.segments[0], text=path.name)
            return replace(sample_result, segments=[segment])

    engine = Engine()
    monkeypatch.setattr(window, "_ensure_engine", lambda: engine)
    monkeypatch.setattr(window, "_memory_candidate", engine.memory_candidate)
    yield engine
    engine.release.set()
    wait_for(lambda: window._worker is None)


@pytest.mark.parametrize("choose_again", [False, True])
def test_prioritize_appended_file_uses_its_own_receipt_and_preflight(
    window, gated_engine, tmp_path, choose_again,
):
    w, engine = window, gated_engine
    queue = w._file_queue
    a, b, c, d = [media(tmp_path, x + ".wav") for x in "ABCD"]
    queue.add_paths([a, b, c])
    queue.select_file(1)
    w._on_start()
    wait_for(lambda: FileStatus.PROCESSING in queue.statuses)
    queue.add_paths([d])
    queue.priority_requested.emit(d)
    if choose_again:
        queue.priority_requested.emit(c)
    assert engine.calls == [a]
    assert queue.selected_path == w._open_path == b
    assert queue.statuses[queue.files.index(a)] == FileStatus.PROCESSING
    engine.release.set()
    wait_for(lambda: w._worker is None)

    expected_order = [a, c, d, b] if choose_again else [a, d, b, c]
    assert engine.calls == expected_order
    before_d = engine.events[:engine.events.index(("start", d))]
    assert any(step == "preflight" and d in batch for step, batch in before_d)
    assert queue.selected_path == w._open_path == b
    assert w._result_editor._table.item(0, 2).text() == b.name
    entries = queue_state.load_queue()
    assert [entry.path for entry in entries] == expected_order
    for entry in entries:
        assert entry.completion.is_current(entry.path)
        archived = json.loads(entry.completion.json_path.read_text(encoding="utf-8"))
        assert archived["source_path"] == str(entry.path)
        assert archived["segments"][0]["text"] == entry.path.name


@pytest.mark.parametrize("undo_pause", [False, True])
def test_soft_pause_preserves_priority_and_can_be_reversed(window, gated_engine, tmp_path, undo_pause):
    w, engine = window, gated_engine
    a, b, c = [media(tmp_path, x + ".wav") for x in "ABC"]
    w._file_queue.add_paths([a, b, c])
    w._on_start()
    wait_for(lambda: FileStatus.PROCESSING in w._file_queue.statuses)
    w._file_queue.priority_requested.emit(c)
    pause = w._progress_card._after_file_btn
    pause.click()
    if undo_pause:
        assert pause.isEnabled()
        pause.click()
    engine.release.set()
    wait_for(lambda: w._worker is None)

    if not undo_pause:
        assert engine.calls == [a]
        receipts = {entry.path: entry.completion for entry in queue_state.load_queue()}
        assert receipts[a].is_current(a)
        assert receipts[b] is None and receipts[c] is None
        assert w._resume_btn.isEnabled() and w._resume_btn.isVisible()
        w._on_start()
        wait_for(lambda: w._worker is None)
    assert engine.calls == [a, c, b]
    assert w._file_queue.statuses == [FileStatus.DONE] * 3


def test_pause_after_only_file_reports_completion(window, gated_engine, tmp_path):
    w, engine = window, gated_engine
    a = media(tmp_path, "only.wav")
    w._file_queue.add_paths([a])
    w._on_start()
    wait_for(lambda: FileStatus.PROCESSING in w._file_queue.statuses)
    w._progress_card._after_file_btn.click()
    engine.release.set()
    wait_for(lambda: w._worker is None)
    assert engine.calls == [a]
    assert queue_state.load_queue()[0].completion.is_current(a)
    assert not w._queue_paused
    assert "готов" in w._progress_card._status.text().casefold()


def test_immediate_cancel_still_interrupts_after_scheduling_pause(window, gated_engine, tmp_path):
    w, engine = window, gated_engine
    a, b = [media(tmp_path, x + ".wav") for x in "AB"]
    w._file_queue.add_paths([a, b])
    w._on_start()
    wait_for(lambda: FileStatus.PROCESSING in w._file_queue.statuses)
    w._progress_card._after_file_btn.click()
    w._on_stop()
    wait_for(lambda: w._worker is None)
    assert engine.calls == [a]
    assert w._file_queue.statuses == [FileStatus.PENDING, FileStatus.PENDING]
    assert all(entry.completion is None for entry in queue_state.load_queue())


def test_retry_errors_leaves_an_existing_pending_file_in_queue(window, gated_engine, tmp_path):
    w, engine = window, gated_engine
    a, b = [media(tmp_path, x + ".wav") for x in "AB"]
    w._file_queue.add_paths([a, b])
    w._file_queue.set_status(0, FileStatus.ERROR)
    engine.release.set()
    w._on_retry_failed()
    wait_for(lambda: w._worker is None)
    assert engine.calls == [a]
    assert w._file_queue.statuses == [FileStatus.DONE, FileStatus.PENDING]


def configure_memory_admission(window, monkeypatch, durations, free_ram):
    from ui.hardware import MemoryInfo

    window._change_settings(None, {"model": "tiny", "batch_size": 1, "archive_mode": True})
    monkeypatch.setattr(window, "_memory_candidate", main_window.MainWindow._memory_candidate.__get__(window))
    monkeypatch.setattr(window._file_queue, "duration_stats", lambda indices: (max(durations[i] for i in indices), 0))
    monkeypatch.setattr(main_window, "get_memory_info", lambda **kwargs: MemoryInfo(
        False, ram_total_gb=16, ram_free_gb=free_ram[0],
    ))


def test_memory_budget_defers_long_file_and_processes_later_short_files(window, tmp_path, sample_result, monkeypatch):
    w = window
    paths = [media(tmp_path, name) for name in ("long.wav", "short1.wav", "short2.wav")]
    w._file_queue.add_paths(paths)
    configure_memory_admission(w, monkeypatch, [21_600.0, 7.0, 10.0], [4.3])
    calls = []

    class Engine:
        def run(self, path, config, **kwargs):
            calls.append(path)
            return sample_result

    monkeypatch.setattr(w, "_ensure_engine", Engine)
    w._on_start()
    wait_for(lambda: w._worker is None)
    assert calls == paths[1:]
    assert w._file_queue.statuses == [FileStatus.DEFERRED, FileStatus.TEXT_READY, FileStatus.TEXT_READY]
    issue = queue_state.load_queue()[0].issue
    assert issue.deferred and "Оперативная память" in issue.reason
    reopened = main_window.MainWindow()
    reopened._show_workspace()
    try:
        assert reopened._file_queue.statuses == w._file_queue.statuses
        assert "Оперативная память" in reopened._file_queue._list.item(0).toolTip()
    finally:
        logging.getLogger().removeHandler(reopened._log_panel.log_handler)
        reopened.close()
        reopened.deleteLater()


@pytest.mark.parametrize("ram_after_failure", [4.5, 1.0])
def test_worker_oom_defers_one_file_or_pauses_then_resumes_that_file(
    window, tmp_path, sample_result, monkeypatch, ram_after_failure,
):
    w = window
    first, second = [media(tmp_path, name) for name in ("first.wav", "second.wav")]
    w._file_queue.add_paths([first, second])
    free = [4.5]
    configure_memory_admission(w, monkeypatch, [10.0, 7.0], free)
    calls = []

    class Engine:
        def run(self, path, config, **kwargs):
            calls.append(path)
            if len(calls) == 1:
                free[0] = ram_after_failure
                raise MemoryError("test allocation failure")
            assert config.batch_size == 1
            return sample_result

        def unload(self):
            pass

    monkeypatch.setattr(w, "_ensure_engine", Engine)
    w._on_start()
    wait_for(lambda: w._worker is None)
    assert queue_state.load_queue()[0].issue.deferred
    if ram_after_failure == 1.0:
        assert calls == [first]
        assert w._file_queue.statuses == [FileStatus.DEFERRED] * 2
        assert all(entry.issue.deferred for entry in queue_state.load_queue())
        assert w._queue_paused and w._memory_resume_timer.isActive()
        free[0] = 4.5
        for expected in (first, second):
            for _ in range(main_window._MEMORY_RESUME_SAMPLES):
                w._check_memory_resume()
            wait_for(lambda: w._worker is None)
            assert calls[-1] == expected
        assert calls == [first, first, second]
        assert w._file_queue.statuses == [FileStatus.TEXT_READY] * 2
    else:
        assert calls == [first, second]
        assert w._file_queue.statuses == [FileStatus.DEFERRED, FileStatus.TEXT_READY]


def test_retry_marked_keeps_unmarked_and_new_files_for_later(window, gated_engine, tmp_path):
    w = window
    a, b, appended = [media(tmp_path, name) for name in ("a.wav", "b.wav", "new.wav")]
    w._file_queue.add_paths([a, b])
    for i, path in enumerate([a, b]):
        w._record_issue(i, "Мало ОЗУ", queue_state.file_fingerprint(path), deferred=True)
    w._save_queue()
    w._file_queue.set_checked_paths([b])
    w._start_btn.click()
    wait_for(lambda: gated_engine.calls == [b])
    w._file_queue.add_paths([appended])
    gated_engine.release.set()
    wait_for(lambda: w._worker is None)
    assert w._file_queue.statuses == [FileStatus.DEFERRED, FileStatus.DONE, FileStatus.PENDING]
    assert gated_engine.calls == [b]
    w._on_retry_failed()
    wait_for(lambda: w._worker is None)
    assert gated_engine.calls == [b, a]
    assert w._file_queue.statuses == [FileStatus.DONE, FileStatus.DONE, FileStatus.PENDING]


def test_cancelled_preflight_keeps_persisted_retry_reason(window, tmp_path, monkeypatch):
    w = window
    path = media(tmp_path, "deferred.wav")
    w._file_queue.add_paths([path])
    w._record_issue(0, "Мало ОЗУ", queue_state.file_fingerprint(path), deferred=True)
    w._save_queue()
    saved = queue_state.load_queue()[0]
    w._file_queue.set_checked_paths([path])
    monkeypatch.setattr(w, "_memory_candidate", lambda indices: (None, []))

    w._start_btn.click()

    assert w._worker is None
    assert w._file_queue.statuses == [FileStatus.DEFERRED]
    assert queue_state.load_queue()[0] == saved


def test_speaker_oom_checks_memory_before_next_speaker_file(window, tmp_path, sample_result, monkeypatch):
    w = window
    first, second = [media(tmp_path, name) for name in ("first.wav", "second.wav")]
    w._file_queue.add_paths([first, second])
    for i, path in enumerate([first, second]):
        w._on_file_finished(i, sample_result, queue_state.file_fingerprint(path))
    receipts = queue_state.load_queue()
    w._file_queue.select_file(0)
    w._file_queue._list.item(1).setSelected(True)
    calls = []

    class Engine:
        def diarize_result(self, path, *args, **kwargs):
            calls.append(path)
            raise MemoryError("test allocation failure")

    def reject_next(indices, **options):
        assert all(w._needs_speaker_pass(w._file_queue.files[i]) for i in indices)
        if indices == [0, 1]:
            return 0, []
        assert indices == [1]
        return None, [(1, "Мало ОЗУ")]

    monkeypatch.setattr(w, "_ensure_engine", Engine)
    monkeypatch.setattr(w, "_memory_candidate", reject_next)
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: None)
    w._on_rediarize()
    wait_for(lambda: w._worker is None)

    assert calls == [first]
    assert w._memory_resume_timer.isActive()
    assert w._file_queue.statuses == [FileStatus.TEXT_READY, FileStatus.TEXT_READY]
    saved = queue_state.load_queue()
    assert all(e.requested_speakers for e in saved)
    assert [e.completion for e in saved] == [e.completion for e in receipts]


def test_speaker_admission_skips_missing_gpu_without_replacing_saved_text(
    window, tmp_path, sample_result, monkeypatch,
):
    w = window
    gpu, cpu = [media(tmp_path, name) for name in ("gpu.wav", "cpu.wav")]
    w._file_queue.add_paths([gpu, cpu])
    for i, path in enumerate([gpu, cpu]):
        w._on_file_finished(i, sample_result, queue_state.file_fingerprint(path))
    before = queue_state.load_queue()[0]
    original = before.completion.json_path.read_bytes()
    configure_memory_admission(w, monkeypatch, [5, 5], [8.0])
    w._change_settings(gpu, {"device": "cuda", "compute_type": "float16", "background_cpu": False})
    w._file_queue.select_file(0)
    w._file_queue._list.item(1).setSelected(True)
    calls = []

    class Engine:
        def diarize_result(self, path, result, *args, **kwargs):
            calls.append(path)
            return result

    monkeypatch.setattr(w, "_ensure_engine", Engine)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: None)
    w._on_rediarize()
    wait_for(lambda: w._worker is None)

    assert calls == [cpu]
    skipped = queue_state.load_queue()[0]
    assert skipped.completion == before.completion
    assert skipped.requested_speakers
    assert before.completion.json_path.read_bytes() == original
    assert w._file_queue.statuses[0] == FileStatus.TEXT_READY
    assert w._speaker_stages[gpu] == "retry"


def test_running_memory_check_cancels_only_after_repeated_pressure(window, gated_engine, tmp_path, monkeypatch):
    w = window
    a, b = [media(tmp_path, name) for name in ("first.wav", "second.wav")]
    w._file_queue.add_paths([a, b])
    w._on_start()
    w._memory_timer.stop()
    wait_for(lambda: w._file_queue.statuses[0] == FileStatus.PROCESSING)
    from ui.hardware import MemoryInfo
    readings = iter([1.0, 3.0, 1.0, 1.0])
    monkeypatch.setattr(main_window, "get_memory_info", lambda **options: MemoryInfo(
        False, ram_total_gb=16, ram_free_gb=next(readings),
    ))
    for _ in range(3):
        w._check_running_memory()
        assert not w._worker._cancel_requested
    w._check_running_memory()
    wait_for(lambda: w._worker is None)
    assert gated_engine.calls == [a, b]
    assert w._file_queue.statuses == [FileStatus.DEFERRED, FileStatus.DONE]
    assert queue_state.load_queue()[0].issue.deferred

@pytest.mark.parametrize("stop_waiting", [False, True])
def test_initial_memory_shortage_waits_inline_and_respects_manual_stop(
    window, tmp_path, sample_result, monkeypatch, stop_waiting,
):
    from ui.hardware import MemoryInfo
    monkeypatch.setattr("transcribe.cuda_device_available", lambda: True)

    w = window
    path = media(tmp_path, "only.wav")
    w._file_queue.add_paths([path])
    configure_memory_admission(w, monkeypatch, [7.0], [1.0])
    w._change_settings(None, {"device": "cuda", "compute_type": "float16"})
    free = [1.0]

    def snapshot(**_):
        return MemoryInfo(True, ram_total_gb=16, ram_free_gb=8.0,
                          vram_total_gb=8, vram_free_gb=free[0])

    monkeypatch.setattr(main_window, "get_memory_info", snapshot)
    calls = []

    class Engine:
        def run(self, media_path, config, **kwargs):
            calls.append((media_path, config.device, config.batch_size))
            return sample_result

    monkeypatch.setattr(w, "_ensure_engine", Engine)
    w._on_start()
    assert w._worker is None and w._memory_resume_timer.isActive()
    assert w._file_queue.statuses == [FileStatus.DEFERRED]
    if stop_waiting:
        w._on_stop()
        free[0] = 6.0
        for _ in range(main_window._MEMORY_RESUME_SAMPLES + 1):
            w._check_memory_resume()
        assert calls == [] and not w._memory_resume_timer.isActive()
        return
    free[0] = 6.0
    samples = [6.0] * main_window._MEMORY_RESUME_SAMPLES + [1.0]
    monkeypatch.setattr(main_window, "get_memory_info",
                        lambda **_: MemoryInfo(True, ram_total_gb=16, ram_free_gb=8,
                                               vram_total_gb=8, vram_free_gb=samples.pop(0)))
    for _ in range(main_window._MEMORY_RESUME_SAMPLES):
        w._check_memory_resume()
    assert calls == [] and w._memory_resume_timer.isActive()
    monkeypatch.setattr(main_window, "get_memory_info", snapshot)
    for _ in range(main_window._MEMORY_RESUME_SAMPLES):
        w._check_memory_resume()
    wait_for(lambda: w._worker is None)
    assert calls == [(path, "cuda", 1)]
    assert w._file_queue.statuses == [FileStatus.TEXT_READY]
    assert not w._memory_resume_timer.isActive()


def test_try_now_bypasses_budget_once_for_selected_file(window, tmp_path, sample_result, monkeypatch):
    w = window
    a, b = [media(tmp_path, n) for n in ("selected.wav", "other.wav")]
    w._file_queue.add_paths([a, b])
    configure_memory_admission(w, monkeypatch, [5, 5], [1.0])
    calls = []

    class Engine:
        def run(self, path, config, **kwargs):
            calls.append((path, config.model_name, config.batch_size))
            return sample_result

    monkeypatch.setattr(w, "_ensure_engine", Engine)
    w._start_from_intake(a, True)
    wait_for(lambda: w._worker is None)
    assert calls == [(a, "tiny", 1)]
    assert w._file_queue.statuses == [FileStatus.TEXT_READY, FileStatus.PENDING]
    w._on_start()
    assert w._worker is None and w._force_once is None
    assert w._file_queue.statuses == [FileStatus.TEXT_READY, FileStatus.DEFERRED]


@pytest.mark.parametrize("stop_waiting", [False, True])
def test_auto_resume_is_bounded_and_stays_within_selected_files(
    window, tmp_path, monkeypatch, stop_waiting,
):
    w = window
    failing, untouched = [media(tmp_path, name) for name in ("memory.wav", "outside.wav")]
    w._file_queue.add_paths([failing, untouched])
    free = [4.5]
    configure_memory_admission(w, monkeypatch, [7.0, 7.0], free)
    calls = []

    class Engine:
        def run(self, path, config, **kwargs):
            calls.append((path, config.batch_size))
            raise MemoryError("allocation failure")

    monkeypatch.setattr(w, "_ensure_engine", Engine)
    w._file_queue.set_checked_paths([failing])
    w._on_retry_selected()
    wait_for(lambda: w._worker is None)
    assert w._memory_resume_timer.isActive()
    assert [entry.issue is not None for entry in queue_state.load_queue()] == [True, False]
    if stop_waiting:
        w._progress_card._cancel_btn.click()
    else:
        for _ in range(main_window._MEMORY_RESUME_SAMPLES + 2):
            w._check_memory_resume()
        assert calls == [(failing, 1)]
        free[0] += 0.5
    for _ in range(main_window._MEMORY_RESUME_SAMPLES):
        w._check_memory_resume()
    wait_for(lambda: w._worker is None)
    w._check_memory_resume()
    assert calls == [(failing, 1)] * (1 if stop_waiting else 2)
    assert w._file_queue.statuses == [FileStatus.DEFERRED, FileStatus.PENDING]
    assert not w._memory_resume_timer.isActive()


@pytest.mark.parametrize("hard_stop", [False, True])
def test_manual_pause_or_stop_leaves_no_automatic_wait(window, gated_engine, tmp_path, hard_stop):
    w = window
    a, b = [media(tmp_path, name) for name in ("first.wav", "second.wav")]
    w._file_queue.add_paths([a, b])
    w._on_start()
    wait_for(lambda: gated_engine.calls == [a])
    if hard_stop:
        w._on_stop()
    else:
        w._on_pause_after_current(True)
    gated_engine.release.set()
    wait_for(lambda: w._worker is None)
    assert not w._memory_resume_timer.isActive()
    w._check_memory_resume()
    assert gated_engine.calls == [a]
    assert w._file_queue.statuses[-1] == FileStatus.PENDING


@pytest.mark.parametrize("with_transcript", [False, True])
def test_locating_moved_file_keeps_queue_slot_mark_and_edited_result(
    window, tmp_path, sample_result, monkeypatch, with_transcript,
):
    from ui.recording_metadata import load_recording, save_recording

    w = window
    before, old, after = [media(tmp_path, name) for name in ("before.wav", "old.wav", "after.wav")]
    w._file_queue.add_paths([before, old, after])
    w._file_queue.select_file(1)
    if with_transcript:
        save_recording(old, user_note="Контекст записи")
        w._on_file_finished(1, sample_result, queue_state.file_fingerprint(old))
        w._result_editor._table.item(0, 2).setText("Сохранённая реплика")
        w._on_save_result()
    moved = old.rename(tmp_path / "moved.wav")
    reopened = main_window.MainWindow()
    reopened._show_workspace()
    try:
        reopened._file_queue.select_file(1)
        reopened._file_queue.set_checked_paths([old])
        if with_transcript:
            assert reopened._result_editor._table.item(0, 2).text() == "Сохранённая реплика"
            reopened._result_editor._table.item(0, 2).setText("Последняя правка")
        monkeypatch.setattr(main_window.QFileDialog, "getOpenFileName", lambda *args: (str(moved), ""))
        reopened._locate_recording()
        assert reopened._file_queue.files == [before, moved, after]
        assert reopened._file_queue.checked_paths() == [moved]
        assert reopened._open_path == moved
        entry = queue_state.load_queue()[1]
        assert entry.path == moved
        if with_transcript:
            assert entry.completion.is_current(moved)
            assert load_recording(moved).user_note == "Контекст записи"
            saved = json.loads(entry.completion.json_path.read_text(encoding="utf-8"))
            assert saved["source_path"] == str(moved)
            assert saved["segments"][0]["text"] == "Последняя правка"
        else:
            assert entry.completion is None and entry.issue is None
    finally:
        reopened._dirty_paths.clear()
        logging.getLogger().removeHandler(reopened._log_panel.log_handler)
        reopened.close()
        reopened.deleteLater()


def test_queue_rename_with_f2_keeps_draft_and_exports_under_new_name(window, tmp_path, sample_result, monkeypatch):
    w = window
    old, other = (media(tmp_path, name) for name in ("Старое.wav", "Вторая.wav"))
    old.write_bytes(b"first recording")
    w._file_queue.add_paths([old, other], animate=False)
    w._queue_toggle.setChecked(True)
    w._file_queue.select_file(0)
    w._file_queue.set_checked_paths([old])
    w._on_file_finished(0, sample_result, queue_state.file_fingerprint(old))
    w._save_note(old, "Примечание к записи")
    w._result_editor._table.item(0, 2).setText("Правка перед переименованием")
    old_text = w._run_output_dir / f"{old.stem}.txt"
    previous_export = old_text.read_bytes()
    new = old.with_name("Интервью.wav")
    opened = []

    def enter_name(*args):
        opened.append(args[2])
        return new.stem, True

    monkeypatch.setattr(main_window.QInputDialog, "getText", enter_name)
    monkeypatch.setattr(QMessageBox, "warning", lambda _, title, message: pytest.fail(f"{title}: {message}"))
    w._file_queue._list.setFocus()
    QApplication.processEvents()
    QTest.keyClick(w._file_queue._list, Qt.Key.Key_F2)

    assert opened == ["Новое имя файла без расширения .wav"]
    assert not old.exists() and new.read_bytes() == b"first recording"
    assert w._file_queue.files == [new, other]
    assert w._file_queue.checked_paths() == [new]
    assert w._file_queue.statuses == [FileStatus.DONE, FileStatus.PENDING]
    assert w._open_path == new
    assert "Интервью.wav" in w._result_editor._header.text()
    assert "Есть правки" not in w._result_editor._header.text()
    assert queue_state.load_queue()[0].completion.is_current(new)
    for extension, check in w._format_checks.items():
        check.setChecked(extension == "txt")
    w._on_export_all()
    assert old_text.read_bytes() == previous_export
    assert "Правка перед переименованием" in (w._run_output_dir / "Интервью.txt").read_text(encoding="utf-8")

    reopened = main_window.MainWindow()
    try:
        reopened._show_workspace()
        reopened._file_queue.select_file(0)
        assert reopened._open_path == new
        assert reopened._result_editor._table.item(0, 2).text() == "Правка перед переименованием"
        assert reopened._metadata_for(new).user_note == "Примечание к записи"
    finally:
        logging.getLogger().removeHandler(reopened._log_panel.log_handler)
        reopened.close()
        reopened.deleteLater()


def test_paused_speaker_queue_resumes_using_renamed_source(window, tmp_path, sample_result, monkeypatch):
    w = window
    old = media(tmp_path, "Беседа.wav")
    new = old.with_name("Встреча.wav")
    w._file_queue.add_paths([old], animate=False)
    w._file_queue.select_file(0)
    result = replace(sample_result, diarization_pending=True)
    w._active_text_first = True
    w._on_file_finished(0, result, queue_state.file_fingerprint(old))
    w._active_text_first = False
    w._run_paths = {old}
    w._batch_text = {old}
    w._batch_speakers = {old}
    w._resume_first_path = old
    w._queue_paused = True
    w._result_editor._table.item(0, 2).setText("Уточнённая реплика")
    monkeypatch.setattr(main_window.QInputDialog, "getText", lambda *args: (new.stem, True))
    monkeypatch.setattr(QMessageBox, "warning", lambda _, title, message: pytest.fail(f"{title}: {message}"))
    w._rename_queue_recording(old)
    assert w._queue_paused and w._run_paths == {new}
    assert w._resume_first_path == new
    assert w._file_queue.statuses == [FileStatus.TEXT_READY]
    assert w._needs_speaker_pass(new)
    assert queue_state.load_queue()[0].auto_speakers
    called = []

    class Engine:
        def diarize_result(self, path, text, config, **kwargs):
            called.append((path, text.segments[0].text))
            segments = [replace(segment, speaker="SPEAKER_05") for segment in text.segments]
            return replace(text, segments=segments, diarization_pending=False)

    monkeypatch.setattr(w, "_ensure_engine", Engine)
    w._resume_btn.click()
    wait_for(lambda: w._worker is None)
    assert called == [(new, "Уточнённая реплика")]
    assert w._file_queue.statuses == [FileStatus.DONE]
    saved = queue_state.load_queue()[0].completion
    assert saved.is_current(new)
    segment = main_window.load_json_result(saved.json_path).segments[0]
    assert (segment.text, segment.speaker) == ("Уточнённая реплика", "SPEAKER_05")


def test_recording_menu_renames_the_clicked_row_without_changing_selection(window, tmp_path, monkeypatch):
    w = window
    first, second = (media(tmp_path, name) for name in ("first.wav", "second.wav"))
    panel = w._file_queue
    panel.add_paths([first, second], animate=False)
    w._queue_toggle.setChecked(True)
    panel.select_file(0)
    QApplication.processEvents()
    second_row = panel._list.visualItemRect(panel._list.item(1)).center()

    def open_rename_menu(enabled):
        panel._list.customContextMenuRequested.emit(second_row)
        menu = QApplication.activePopupWidget()
        assert isinstance(menu, main_window.QMenu)
        action, = menu.actions()
        assert action.text() == "Переименовать файл…"
        assert action.isEnabled() == enabled
        menu.hide()
        if enabled:
            action.trigger()

    monkeypatch.setattr(main_window.QInputDialog, "getText", lambda *args: ("meeting", True))
    monkeypatch.setattr(QMessageBox, "warning", lambda _, title, message: pytest.fail(f"{title}: {message}"))
    w._batch_export = object()
    try:
        open_rename_menu(enabled=False)
        assert second.is_file()
    finally:
        w._batch_export = None
    open_rename_menu(enabled=True)
    new = second.with_name("meeting.wav")
    assert new.is_file() and not second.exists()
    assert panel.files == [first, new]
    assert panel.selected_path == w._open_path == first


@pytest.mark.parametrize("legacy", [False, True])
def test_locked_docx_keeps_saved_transcript_through_export_and_restart(window, tmp_path, sample_result,
                                                                        monkeypatch, legacy):
    from ui.exporters import export_all

    w = window
    other, path = [media(tmp_path, name) for name in ("open.wav", "interview.wav")]
    w._file_queue.add_paths([other, path])
    w._file_queue.select_file(0)
    stamp = queue_state.file_fingerprint(path)
    def locked(*args, **kwargs):
        raise PermissionError("Тест: документ открыт в Word")
    monkeypatch.setitem(main_window._EXPORT_FUNCS, "docx", locked)
    if legacy:
        outputs = export_all(sample_result, w._run_output_dir, path.stem, source_path=path)
        receipt = queue_state.record_completion(path, stamp, outputs, no_speech=False)
        w._queue_entries[path] = queue_state.QueueEntry(path, receipt)
        outputs["srt"].unlink()
        w._refresh_completed()
    else:
        w._on_file_finished(1, sample_result, stamp)
        receipt = queue_state.load_queue()[1].completion
        assert receipt.is_current(path) and set(receipt.outputs) == {"json"}
        assert any("interview.docx" in warning and str(receipt.json_path) in warning
                   for warning in w._queue_warnings)
    assert w._file_queue.statuses[1] == FileStatus.DONE
    w._file_queue.select_file(1)
    w._result_editor._table.item(0, 2).setText("Несохранённая правка")
    w._save_note(path, "Контекст пользователя")
    w._include_note.setChecked(True)
    for check in w._format_checks.values():
        check.setChecked(True)
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda _, title, message: errors.append(message))
    w._on_export_all()
    assert errors and "interview.docx" in errors[-1]
    latest = queue_state.load_queue()[1].completion
    assert latest.is_current(path)
    portable = json.loads((w._run_output_dir / "interview.json").read_text(encoding="utf-8"))
    assert portable["segments"][0]["text"] == "Несохранённая правка"
    assert portable["user_note"] == "Контекст пользователя"
    saved = json.loads(latest.json_path.read_text(encoding="utf-8"))
    assert saved["segments"][0]["text"] == sample_result.segments[0].text
    assert "user_note" not in saved
    reopened = main_window.MainWindow()
    try:
        assert reopened._file_queue.statuses[1] == FileStatus.DONE
        reopened._file_queue.select_file(1)
        assert reopened._result_editor._table.item(0, 2).text() == sample_result.segments[0].text
        assert reopened._rediarize_btn.isEnabled()
    finally:
        reopened.close()
        reopened.deleteLater()


def test_preview_exports_cannot_replace_content_named_like_a_preview(window, tmp_path, sample_result):
    w = window
    active, other = (media(tmp_path, name) for name in ("talk.wav", "talk.text.wav"))
    w._file_queue.add_paths([active, other])
    w._on_file_finished(1, sample_result, queue_state.file_fingerprint(other))
    out = w._run_output_dir
    originals = {p: p.read_bytes() for p in out.glob("talk.text.*")}
    assert {p.suffix for p in originals} == {".txt", ".srt", ".docx", ".json"}
    # Also protect an unrelated standalone file occupying the first fallback name.
    fallback = w._output_stem(active, out, partial=True)
    personal = out / f"{fallback}.txt"
    personal.write_text("Мои заметки", encoding="utf-8")
    w._file_queue.select_file(0)
    w._active_path = active
    w._on_partial_result(0, sample_result, queue_state.file_fingerprint(active))
    for check in w._format_checks.values():
        check.setChecked(True)
    w._on_export_all()
    assert all(p.read_bytes() == contents for p, contents in originals.items())
    assert personal.read_text(encoding="utf-8") == "Мои заметки"
    files = set(out.glob("talk.text.*")) - set(originals) - {personal}
    assert {p.suffix for p in files} == {".txt", ".srt", ".docx", ".json"}
    assert len({p.stem for p in files}) == 1
    assert w._queue_entries[active].completion is None
