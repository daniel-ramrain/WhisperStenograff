"""Queue issue recovery when processing was deferred or failed."""

import pytest

from ui import queue_state


@pytest.mark.parametrize("deferred", [False, True])
def test_queue_issue_round_trips_and_tracks_source_version(tmp_path, monkeypatch, deferred):
    monkeypatch.setattr(queue_state, "_STATE_PATH", tmp_path / "queue.json")
    source = tmp_path / "recording.wav"
    source.write_bytes(b"synthetic")
    issue = queue_state.QueueIssue(
        queue_state.file_fingerprint(source), "Причина обработки", deferred=deferred,
    )
    entry = queue_state.QueueEntry(source, issue=issue)

    assert queue_state.save_queue([entry])
    assert queue_state.load_queue() == [entry]
    restored = queue_state.load_queue()[0].issue
    assert restored.is_current(source)
    source.write_bytes(b"replacement with different size")
    assert not restored.is_current(source)


def test_queue_issue_for_unavailable_source_clears_on_reappearance(tmp_path, monkeypatch):
    monkeypatch.setattr(queue_state, "_STATE_PATH", tmp_path / "queue.json")
    source = tmp_path / "unavailable.wav"
    issue = queue_state.QueueIssue(None, "Исходный файл недоступен")

    assert queue_state.save_queue([queue_state.QueueEntry(source, issue=issue)])
    restored = queue_state.load_queue()[0].issue
    assert restored == issue
    assert restored.is_current(source)
    source.touch()
    assert not restored.is_current(source)


def test_invalid_issue_keeps_valid_completion_and_legacy_entries(tmp_path, monkeypatch):
    state = tmp_path / "queue.json"
    monkeypatch.setattr(queue_state, "_STATE_PATH", state)
    source = tmp_path / "recording.wav"
    output = tmp_path / "recording.json"
    legacy = tmp_path / "legacy.wav"
    source.touch()
    output.touch()
    completion = queue_state.QueueCompletion(
        queue_state.file_fingerprint(source),
        {"json": (output, queue_state.file_fingerprint(output))},
        no_speech=False,
    )
    done = queue_state.QueueEntry(source, completion)
    queue_state.atomic_write_json(state, {"files": [
        str(legacy),
        {**queue_state._entry_to_json(done), "issue": {"source": [True, 1], "reason": "Ошибка"}},
    ]})

    assert queue_state.load_queue() == [queue_state.QueueEntry(legacy), done]
