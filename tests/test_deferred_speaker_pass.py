import json
import logging
from dataclasses import replace

import pytest

from ui import main_window, queue_state
from ui.exporters import load_json_result
from ui.file_queue import FileStatus
from ui.hardware import MemoryInfo, plan_recording
from tests.test_queue_workspace import media, wait_for, window


def memory(free):
    return MemoryInfo(False, ram_total_gb=16, ram_free_gb=free)


def scheduler(w, monkeypatch, tmp_path, free, count=2):
    files = [media(tmp_path, f"clip{i}.wav") for i in range(count)]
    w._file_queue.add_paths(files)
    w._change_settings(None, {"device": "cpu", "model": "tiny", "compute_type": "int8",
                              "batch_size": 4, "auto_batch": True, "diarize": True})
    monkeypatch.setattr(w, "_memory_candidate", main_window.MainWindow._memory_candidate.__get__(w))
    monkeypatch.setattr(w._file_queue, "duration_stats", lambda indices: (1, 0))
    monkeypatch.setattr(main_window, "get_memory_info", lambda **kwargs: memory(free[0]))
    return files


def test_admission_reports_cheapest_permitted_stage():
    cfg = dict(device="cuda", model="large-v3-turbo", compute_type="float16", batch_size=4,
               auto_batch=True, diarize=True)
    snapshot = MemoryInfo(True, vram_total_gb=8.6, vram_free_gb=3.71, ram_total_gb=16.4, ram_free_gb=6)
    plan = plan_recording(cfg, snapshot)
    assert plan.batch == 2 and plan.settings["resource_phase"] == "recognize"
    assert plan.settings["speakers_deferred"] and not plan.settings["diarize"]
    assert plan.estimate.vram.shortfall_gb == 0
    selected = plan_recording({**cfg, "auto_batch": False}, snapshot)
    assert selected.batch is None and selected.settings["batch_size"] == 4
    assert selected.estimate.vram.shortfall_gb == pytest.approx(.27)
    fixed = plan_recording({**cfg, "defer_speakers_on_memory": False}, snapshot)
    assert fixed.settings["diarize"] and not fixed.settings.get("speakers_deferred")
    assert fixed.batch == 2 and fixed.settings["resource_phase"] == "recognize"


def test_texts_finish_first_then_only_their_speakers_run(window, tmp_path, monkeypatch, sample_result):
    w = window
    files = scheduler(w, monkeypatch, tmp_path, [4.5], count=3)
    calls = []

    class Engine:
        def run(self, path, config, **kwargs):
            assert not config.diarize
            calls.append(("text", path))
            return sample_result

        def diarize_result(self, path, result, config, **kwargs):
            calls.append(("speakers", path))
            assert result.diarization_pending and result.segments == sample_result.segments
            return replace(result, diarization_pending=False)

    monkeypatch.setattr(w, "_ensure_engine", Engine)
    w._start_pass([0, 1], include_new=False)
    wait_for(lambda: w._worker is None)
    assert calls == [(stage, path) for stage in ("text", "speakers") for path in files[:2]]
    assert w._file_queue.statuses == [FileStatus.DONE, FileStatus.DONE, FileStatus.PENDING]
    assert not any(entry.auto_speakers for entry in queue_state.load_queue())


def test_diarization_oom_commits_text_then_resumes_just_speakers(window, tmp_path, monkeypatch, sample_result):
    w = window
    free = [8.0]
    path, = scheduler(w, monkeypatch, tmp_path, free, count=1)
    calls = []

    class Engine:
        def run(self, source, config, **callbacks):
            assert config.diarize
            calls.append("text")
            callbacks["on_partial"](replace(sample_result, diarization_pending=True))
            raise MemoryError("native allocator failed")

        def diarize_result(self, source, result, config, **kwargs):
            calls.append("speakers")
            assert result.diarization_pending
            return replace(result, diarization_pending=False)

    monkeypatch.setattr(w, "_ensure_engine", Engine)
    w._on_start()
    wait_for(lambda: w._worker is None)
    saved, = queue_state.load_queue()
    assert saved.auto_speakers and saved.completion.has_current_transcript(path)
    assert load_json_result(saved.completion.json_path).segments == sample_result.segments
    assert w._file_queue.statuses == [FileStatus.TEXT_READY]
    for _ in range(main_window._MEMORY_RESUME_SAMPLES + 1):
        w._check_memory_resume()
    assert calls == ["text"] and w._memory_resume_timer.isActive()
    free[0] += .5
    for _ in range(main_window._MEMORY_RESUME_SAMPLES):
        w._check_memory_resume()
    wait_for(lambda: w._worker is None)
    assert calls == ["text", "speakers"]
    assert w._file_queue.statuses == [FileStatus.DONE]


def test_manual_archive_never_schedules_speaker_pass(window, tmp_path, monkeypatch, sample_result):
    w = window
    scheduler(w, monkeypatch, tmp_path, [8.0], count=1)
    w._change_settings(None, {"archive_mode": True})

    class Engine:
        def run(self, path, config, **kwargs):
            assert not config.diarize
            return sample_result

    monkeypatch.setattr(w, "_ensure_engine", Engine)
    w._on_start()
    wait_for(lambda: w._worker is None)
    entry, = queue_state.load_queue()
    assert entry.completion.diarization_pending and not entry.auto_speakers
    assert not w._memory_resume_timer.isActive()


@pytest.mark.parametrize("auto", [True, False])
def test_restore_speaker_intent_when_queue_receipt_was_not_saved(window, tmp_path, monkeypatch, sample_result, auto):
    w = window
    path, = scheduler(w, monkeypatch, tmp_path, [4.5], count=1)
    w._active_text_first = auto
    with monkeypatch.context() as broken:
        broken.setattr(queue_state, "save_queue", lambda entries: False)
        w._on_file_finished(0, replace(sample_result, diarization_pending=True), queue_state.file_fingerprint(path))
    assert w._queue_unsaved and queue_state.load_queue()[0].completion is None
    canonical = w._queue_entries[path].completion.json_path
    assert json.loads(canonical.read_text(encoding="utf-8"))["auto_speakers"] is auto
    exported = tmp_path / "shared.json"
    main_window.export_json(load_json_result(canonical), exported, source_path=path)
    assert "auto_speakers" not in json.loads(exported.read_text(encoding="utf-8"))
    restored = main_window.MainWindow()
    try:
        assert restored._file_queue.statuses == [FileStatus.TEXT_READY]
        assert restored._needs_speaker_pass(path) is auto
        assert queue_state.load_queue()[0].auto_speakers is auto
    finally:
        logging.getLogger().removeHandler(restored._log_panel.log_handler)
        restored.close()
        restored.deleteLater()
        w._save_queue()


def test_restart_resumes_only_saved_speaker_job(window, tmp_path, monkeypatch, sample_result):
    free = [4.5]
    path, = scheduler(window, monkeypatch, tmp_path, free, count=1)

    class Text:
        def run(self, source, config, **kwargs):
            free[0] = 2.0
            return sample_result

    monkeypatch.setattr(window, "_ensure_engine", Text)
    window._on_start()
    wait_for(lambda: window._worker is None)
    assert window._memory_resume_timer.isActive()
    window._on_stop()
    window.close()
    restored = main_window.MainWindow()
    try:
        assert restored._file_queue.statuses == [FileStatus.TEXT_READY]
        assert restored._speaker_stages[path] == "queued"
        free[0] = 8.0
        assert not (tmp_path / "output" / "clip0.txt").exists()
        monkeypatch.setattr(restored._file_queue, "duration_stats", lambda indices: (1, 0))
        calls = []

        class Speakers:
            def diarize_result(self, source, result, config, **kwargs):
                calls.append(source)
                return replace(result, diarization_pending=False)

        monkeypatch.setattr(restored, "_ensure_engine", Speakers)
        restored._start_from_intake(path, False)
        wait_for(lambda: restored._worker is None)
        assert calls == [path]
        assert restored._file_queue.statuses == [FileStatus.DONE]
        assert not queue_state.load_queue()[0].auto_speakers
        exported = tmp_path / "output" / "clip0.json"
        assert not load_json_result(exported).diarization_pending
        assert {file.suffix for file in exported.parent.glob("clip0.*")} == {".txt", ".json", ".docx", ".srt"}
    finally:
        logging.getLogger().removeHandler(restored._log_panel.log_handler)
        restored.close()
        restored.deleteLater()


def test_explicit_rediarization_with_existing_labels_survives_wait_and_restart(
        window, tmp_path, monkeypatch, sample_result):
    free = [2.0]
    path, = scheduler(window, monkeypatch, tmp_path, free, count=1)
    window._on_file_finished(0, sample_result, queue_state.file_fingerprint(path))
    window._result_editor._table.item(0, 2).setText("Сохранённая правка")
    window._on_save_result()
    before = window._queue_entries[path].completion
    assert before.has_speaker_labels
    window._start_speaker_pass(paths=[path])
    assert window._worker is None and window._memory_resume_timer.isActive()
    assert queue_state.load_queue()[0].requested_speakers
    assert load_json_result(before.json_path).segments[0].text == "Сохранённая правка"
    window._on_stop()
    window.close()

    calls = []

    class Speakers:
        def diarize_result(self, source, result, config, **kwargs):
            calls.append(source)
            labelled = [replace(s, speaker="Новый голос") for s in result.segments]
            return replace(result, segments=labelled)

    restored = main_window.MainWindow()
    try:
        assert restored._needs_speaker_pass(path)
        monkeypatch.setattr(restored._file_queue, "duration_stats", lambda indices: (1, 0))
        monkeypatch.setattr(restored, "_ensure_engine", Speakers)
        restored._start_from_intake(path, False)
        assert restored._worker is None and restored._memory_resume_timer.isActive()
        free[0] = 8.0
        for _ in range(main_window._MEMORY_RESUME_SAMPLES):
            restored._check_memory_resume()
        wait_for(lambda: restored._worker is None)
        assert calls == [path]
        updated, = queue_state.load_queue()
        assert not updated.requested_speakers and updated.completion.has_speaker_labels
        saved = load_json_result(updated.completion.json_path)
        assert saved.segments[0].text == "Сохранённая правка"
        assert saved.segments[0].speaker == "Новый голос"
    finally:
        logging.getLogger().removeHandler(restored._log_panel.log_handler)
        restored.close()
        restored.deleteLater()


def test_speaker_failure_keeps_text_and_explains_incomplete_queue(window, tmp_path, monkeypatch, sample_result):
    w = window
    path, = scheduler(w, monkeypatch, tmp_path, [4.5], count=1)
    calls = []

    class Engine:
        def run(self, source, config, **kwargs):
            calls.append("text")
            return sample_result

        def diarize_result(self, source, result, config, **kwargs):
            calls.append("speakers")
            raise RuntimeError("Доступ к модели спикеров отклонён")

    monkeypatch.setattr(w, "_ensure_engine", Engine)
    summaries = []
    monkeypatch.setattr(w, "_toast", summaries.append)
    w._on_start()
    wait_for(lambda: w._worker is None)
    assert calls == ["text", "speakers"]
    assert not w._memory_resume_timer.isActive()
    assert w._file_queue.statuses == [FileStatus.TEXT_READY]
    assert "разметку можно повторить" in w._file_queue._rows[0].accessibleDescription()
    assert w._progress_card._status.text() == "Текст готов · разметку спикеров можно повторить"
    assert w._progress_card._queue_summary.text() == "Текст 1/1  ·  Спикеры 0/1  ·  Повторить разметку: 1"
    assert "полностью обработано 0 из 1, текст готов: 1, повторить разметку: 1" in summaries[-1]
    assert w._queue_entries[path].completion.has_current_transcript(path)


def test_repeated_speaker_oom_ends_pass_and_allows_manual_retry(window, tmp_path, monkeypatch, sample_result):
    w = window
    free = [4.5]
    path, = scheduler(w, monkeypatch, tmp_path, free, count=1)
    attempts = []

    class Engine:
        def run(self, source, config, **kwargs):
            attempts.append("text")
            return sample_result

        def diarize_result(self, source, result, config, **kwargs):
            attempts.append("speakers")
            if attempts.count("speakers") < 3:
                raise MemoryError("allocation failed")
            return replace(result, diarization_pending=False)

    monkeypatch.setattr(w, "_ensure_engine", Engine)
    w._on_start()
    wait_for(lambda: w._worker is None)
    assert w._memory_resume_timer.isActive()
    free[0] += .5
    for _ in range(main_window._MEMORY_RESUME_SAMPLES):
        w._check_memory_resume()
    wait_for(lambda: w._worker is None)
    assert w._file_queue.statuses == [FileStatus.TEXT_READY]
    assert not w._memory_resume_timer.isActive()
    assert not w._start_btn.isHidden()
    assert w._speaker_stages[path] == "retry"
    assert w._progress_card._status.text() == "Текст готов · разметку спикеров можно повторить"
    assert "Повторить разметку: 1" in w._progress_card._queue_summary.text()
    assert w._needs_speaker_pass(path)
    w._on_start()
    wait_for(lambda: w._worker is None)
    assert attempts == ["text", "speakers", "speakers", "speakers"]
    assert w._file_queue.statuses == [FileStatus.DONE]


def test_preflight_deferred_text_is_rechecked_before_extra_speakers(window, tmp_path, monkeypatch, sample_result):
    free = [4.5]
    longer, short = scheduler(window, monkeypatch, tmp_path, free)
    monkeypatch.setattr(window._file_queue, "duration_stats", lambda indices: (36000 if indices == [0] else 1, 0))
    calls = []

    class Engine:
        def run(self, source, config, **kwargs):
            calls.append(("text", source))
            free[0] = 12.0
            return sample_result

        def diarize_result(self, source, result, config, **kwargs):
            calls.append(("speakers", source))
            return replace(result, diarization_pending=False)

    monkeypatch.setattr(window, "_ensure_engine", Engine)
    window._on_start()
    wait_for(lambda: window._worker is None)
    assert calls == [("text", short), ("text", longer), ("speakers", short)]


def test_pending_speakers_can_be_assigned_to_one_without_model_budget(window, tmp_path, monkeypatch, sample_result):
    free = [4.5]
    path, = scheduler(window, monkeypatch, tmp_path, free, count=1)

    class Engine:
        def run(self, source, config, **kwargs):
            free[0] = 1.0
            return sample_result

    monkeypatch.setattr(window, "_ensure_engine", Engine)
    window._on_start()
    wait_for(lambda: window._worker is None)
    assert window._memory_resume_timer.isActive()
    window._change_settings(path, {"speakers": 1})
    for _ in range(main_window._MEMORY_RESUME_SAMPLES):
        window._check_memory_resume()
    wait_for(lambda: window._worker is None)
    assert window._file_queue.statuses == [FileStatus.DONE]
    result = load_json_result(window._queue_entries[path].completion.json_path)
    assert all(segment.speaker == "SPEAKER_00" for segment in result.segments)
