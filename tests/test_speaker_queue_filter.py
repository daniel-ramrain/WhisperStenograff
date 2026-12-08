"""Selecting finished transcripts for speaker-only work from the queue."""

import json
import logging
import threading
from dataclasses import replace

from tests.test_queue_workspace import media, wait_for, window
from transcribe import TranscribeResult
from ui import main_window, queue_state


def unlabelled(result):
    return replace(result, segments=[replace(s, speaker="UNKNOWN") for s in result.segments])


def test_adjacent_commands_apply_only_to_their_eligible_marked_records(window, tmp_path, sample_result, monkeypatch):
    a, b, done, other = (media(tmp_path, name) for name in ("a.wav","b.wav","ready.wav","other.wav"))
    queue = window._file_queue
    queue.add_paths([a,b,done,other], animate=False)
    window._on_file_finished(2, unlabelled(sample_result), queue_state.file_fingerprint(done))
    window._on_file_finished(3, unlabelled(sample_result), queue_state.file_fingerprint(other))
    queue.set_checked_paths([a,b,done])
    assert window._start_btn.text() == "Транскрибировать 2 записи"
    assert window._rediarize_btn.isEnabled()
    window._commands.text_only.trigger()
    assert all(not window._effective_settings(path)["diarize"] for path in (a,b))
    assert "diarize" not in window._metadata_for(done).overrides
    window._commands.with_speakers.trigger()
    assert all(window._effective_settings(path)["diarize"] for path in (a,b))
    desired = {"speakers": 0, "min_speakers": 2, "max_speakers": 3}
    monkeypatch.setattr(main_window, "choose_speaker_settings", lambda parent, count, initial: desired)
    window._commands.edit_speakers.trigger()
    assert window._metadata_for(done).overrides == desired
    assert "min_speakers" not in window._metadata_for(a).overrides
    assert "min_speakers" not in window._metadata_for(other).overrides
    assert window._defaults.get("min_speakers") is None


def test_assign_one_speaker_during_memory_wait_preserves_other_job(window, tmp_path, sample_result, monkeypatch):
    a,b = (media(tmp_path, name) for name in ("a.wav","b.wav"))
    queue = window._file_queue
    queue.add_paths([a,b], animate=False)
    for i, path in enumerate([a,b]):
        window._on_file_finished(i, unlabelled(sample_result), queue_state.file_fingerprint(path))
    monkeypatch.setattr(window, "_memory_candidate", lambda indices, **opts:
                        (None, [(i, "Нехватка видеопамяти") for i in indices]))
    window._start_visible_speakers([a,b])
    assert window._memory_resume_timer.isActive()
    window._commands.scope.setCurrentIndex(window._commands.scope.findData("open"))
    queue.select_file(0)
    assert not window._rediarize_btn.isEnabled()
    assert window._commands.one_speaker.isEnabled()
    monkeypatch.setattr(window, "_ensure_engine", object)
    window._commands.one_speaker.trigger()
    wait_for(lambda: window._worker is None)
    assert window._queue_entries[a].completion.has_speaker_labels
    assert window._needs_speaker_pass(b) and window._memory_resume_timer.isActive()
    window._on_stop()


def test_speaker_filter_batch_obeys_checked_visible_files(window, tmp_path, sample_result, monkeypatch):
    paths = [media(tmp_path, name) for name in ("callA.wav", "callB.wav", "other.wav", "labelled.wav",
                                               "pending.wav", "silent.wav")]
    queue = window._file_queue
    queue.add_paths(paths)
    window._change_settings(None, {"diarize": False})
    for i, path in enumerate(paths[:4]):
        text = sample_result if i == 3 else unlabelled(sample_result)
        window._on_file_finished(i, text, queue_state.file_fingerprint(path))
    window._on_file_finished(5, TranscribeResult(), queue_state.file_fingerprint(paths[5]))

    calls = []

    class Speakers:
        def diarize_result(self, path, result, config, **kwargs):
            calls.append(path)
            return replace(result, segments=[replace(s, speaker="Спикер") for s in result.segments])

    monkeypatch.setattr(window, "_ensure_engine", Speakers)
    queue._filter.setCurrentText(queue.WITHOUT_SPEAKERS)
    assert [not queue._list.item(i).isHidden() for i in range(6)] == [True, True, True, False, False, False]
    queue.set_checked_paths([paths[1], paths[2]])
    queue._search.setText("call")
    assert window._commands.scope.currentData() == "marked"
    assert window._rediarize_btn.isEnabled()
    window._rediarize_btn.click()
    wait_for(lambda: window._worker is None)
    assert calls == [paths[1]]
    assert queue._list.item(1).isHidden()
    assert not window._rediarize_btn.isEnabled()
    window._commands.scope.setCurrentIndex(window._commands.scope.findData("visible"))
    assert window._rediarize_btn.isEnabled()
    window._rediarize_btn.click()
    wait_for(lambda: window._worker is None)
    assert calls == [paths[1], paths[0]]
    assert not window._rediarize_btn.isEnabled()
    assert window._queue_entries[paths[2]].completion.has_speaker_labels is False


def test_filter_recovers_unmarked_legacy_done_after_restart(window, tmp_path, sample_result):
    paths = [media(tmp_path, name) for name in ("with.wav", "without.wav")]
    window._file_queue.add_paths(paths)
    for index, result in enumerate([sample_result, unlabelled(sample_result)]):
        window._on_file_finished(index, result, queue_state.file_fingerprint(paths[index]))
    state = queue_state._STATE_PATH
    old = json.loads(state.read_text("utf-8"))
    for item in old["files"]:
        item["completion"].pop("has_speaker_labels")
    queue_state.atomic_write_json(state, old)
    restored = main_window.MainWindow()
    try:
        wait_for(lambda: not restored._speaker_index_timer.isActive())
        queue = restored._file_queue
        queue._filter.setCurrentText(queue.WITHOUT_SPEAKERS)
        assert queue._list.item(0).isHidden() and not queue._list.item(1).isHidden()
        assert [e.completion.has_speaker_labels for e in queue_state.load_queue()] == [True, False]
        assert restored._worker is None
    finally:
        logging.getLogger().removeHandler(restored._log_panel.log_handler)
        restored.close()
        restored.deleteLater()


def test_speaker_selection_can_join_a_running_restricted_pass(window, tmp_path, sample_result, monkeypatch):
    a, b, other = [media(tmp_path, f"{i}.wav") for i in range(3)]
    queue = window._file_queue
    queue.add_paths([a, b, other])
    window._on_file_finished(1, unlabelled(sample_result), queue_state.file_fingerprint(b))
    running, finish = threading.Event(), threading.Event()
    calls = []

    class Engine:
        def run(self, path, config, **kwargs):
            calls.append(("text", path))
            running.set()
            assert finish.wait(5)
            return sample_result

        def diarize_result(self, path, result, config, **kwargs):
            calls.append(("speakers", path))
            return sample_result

    monkeypatch.setattr(window, "_ensure_engine", Engine)
    window._start_pass([0], include_new=False)
    try:
        wait_for(running.is_set)
        worker = window._worker
        queue._filter.setCurrentText(queue.WITHOUT_SPEAKERS)
        assert window._rediarize_btn.isEnabled()
        window._rediarize_btn.click()
        assert window._worker is worker and window._run_paths == {a, b}
        assert queue_state.load_queue()[1].requested_speakers
        assert not window._rediarize_btn.isEnabled()
    finally:
        finish.set()
    wait_for(lambda: window._worker is None)
    assert calls == [("text", a), ("speakers", b)]
    assert not queue_state.load_queue()[1].requested_speakers
    assert not window._queue_entries[other].completion


def test_partially_admitted_speaker_batch_keeps_other_requests_across_restart(
    window, tmp_path, sample_result, monkeypatch,
):
    a, b = [media(tmp_path, f"{i}.wav") for i in range(2)]
    window._file_queue.add_paths([a, b])
    for i, path in enumerate([a, b]):
        window._on_file_finished(i, unlabelled(sample_result), queue_state.file_fingerprint(path))
    monkeypatch.setattr(window, "_memory_candidate", lambda indices, **opts:
                        (1 if 1 in indices else None, [(0, "Мало ОЗУ")] if 0 in indices else []))
    calls = []

    class Speakers:
        def diarize_result(self, path, result, config, **kwargs):
            calls.append(path)
            return sample_result

    monkeypatch.setattr(window, "_ensure_engine", Speakers)
    window._file_queue._filter.setCurrentText(window._file_queue.WITHOUT_SPEAKERS)
    window._rediarize_btn.click()
    wait_for(lambda: window._worker is None)
    assert calls == [b] and window._memory_resume_timer.isActive()
    assert "спикеры ждут памяти" in window._file_queue._rows[0].accessibleDescription()
    assert [entry.requested_speakers for entry in queue_state.load_queue()] == [True, False]
    window._on_stop()
    restored = main_window.MainWindow()
    try:
        assert restored._worker is None and restored._needs_speaker_pass(a)
        monkeypatch.setattr(restored, "_ensure_engine", Speakers)
        monkeypatch.setattr(restored, "_memory_candidate", lambda indices, **opts: (indices[0], []))
        restored._start_from_intake(a, False)
        wait_for(lambda: restored._worker is None)
        assert calls == [b, a]
        assert all(not e.requested_speakers and e.completion.has_speaker_labels for e in queue_state.load_queue())
    finally:
        logging.getLogger().removeHandler(restored._log_panel.log_handler)
        restored.close()
        restored.deleteLater()
