import json
from dataclasses import replace

import pytest

import transcribe
from ui import queue_state, result_versions
from ui.exporters import export_json, load_json_result, save_editor_json
from ui.recording_metadata import load_recording, recordings_dir, save_recording
from ui.recording_rename import RecordingRenameError, rename_recording


@pytest.fixture
def recording(tmp_path, monkeypatch):
    monkeypatch.setattr(queue_state, "_STATE_PATH", tmp_path / "queue.json")
    monkeypatch.setattr(transcribe, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    source = tmp_path / "media" / "Разговор.wav"
    source.parent.mkdir()
    source.write_bytes(b"audio")
    return source


def test_rename_saves_edits_and_carries_identity_and_pending_speakers(recording, sample_result):
    stamp = queue_state.file_fingerprint(recording)
    card = save_recording(recording, user_note="С первой встречи", overrides={"language": "ru"})
    version = result_versions.save_version(recording, stamp, sample_result)
    attempt = "a" * 32
    result = replace(sample_result, diarization_pending=True)
    previous = queue_state.saved_result_path(recording, stamp)
    save_editor_json(result, previous, source_path=recording, auto_speakers=True)
    completion = queue_state.record_completion(recording, stamp, {"json": previous}, no_speech=False)
    entry = queue_state.QueueEntry(recording, completion, auto_speakers=True, recognition_attempt=attempt,
                                   requested_speakers=True)
    next_entry = queue_state.QueueEntry(recording.with_name("other.mp3"))
    edited = replace(result, segments=[replace(result.segments[0], text="Исправленный текст")])

    renamed = rename_recording(entry, "Материалы встречи", [entry, next_entry], edited=edited, known_source=stamp)

    assert renamed.path == recording.with_name("Материалы встречи.wav")
    assert renamed.path.read_bytes() == b"audio" and not recording.exists()
    assert queue_state.load_queue() == [renamed, next_entry]
    assert load_recording(renamed.path) == card
    assert result_versions.list_versions(renamed.path, stamp) == [version]
    assert renamed.completion.is_current(renamed.path) and not previous.exists()
    assert renamed.completion.diarization_pending and renamed.auto_speakers and renamed.requested_speakers
    assert renamed.recognition_attempt == attempt
    saved = renamed.completion.json_path
    payload = json.loads(saved.read_text(encoding="utf-8"))
    assert payload["source_file"] == renamed.path.name and payload["auto_speakers"]
    assert load_json_result(saved).segments[0].text == "Исправленный текст"


def test_rename_uses_legacy_json_without_changing_existing_exports(recording, sample_result):
    stamp = queue_state.file_fingerprint(recording)
    original_metadata = load_recording(recording)
    prior_json = recording.with_suffix(".json")
    prior_txt = recording.with_suffix(".txt")
    export_json(sample_result, prior_json, source_path=recording, user_note="Внешняя копия")
    prior_txt.write_text("previous export", encoding="utf-8")
    before = prior_json.read_bytes(), prior_txt.read_bytes()
    receipt = queue_state.record_completion(recording, stamp, {"json": prior_json, "txt": prior_txt}, no_speech=False)
    entry = queue_state.QueueEntry(recording, receipt)

    renamed = rename_recording(entry, "История", [entry])

    assert load_recording(renamed.path) == original_metadata
    assert renamed.completion.json_path != prior_json and renamed.completion.is_current(renamed.path)
    assert load_json_result(renamed.completion.json_path) == sample_result
    assert renamed.completion.outputs["txt"] == receipt.outputs["txt"]
    assert (prior_json.read_bytes(), prior_txt.read_bytes()) == before


@pytest.mark.parametrize("name", [" ", "CON", "LPT1.backup", "bad.", "../escape", "встреча:1"])
def test_invalid_windows_names_are_rejected(recording, name):
    entry = queue_state.QueueEntry(recording)
    with pytest.raises(RecordingRenameError, match="допустимое имя"):
        rename_recording(entry, name, [entry])
    assert list(recording.parent.iterdir()) == [recording]
    assert queue_state.load_queue() == []


def test_destination_may_not_overwrite_another_file(recording):
    entry = queue_state.QueueEntry(recording)
    existing = recording.with_name("taken.wav")
    existing.write_bytes(b"untouched")
    with pytest.raises(RecordingRenameError, match="уже существует"):
        rename_recording(entry, existing.stem, [entry])
    assert recording.read_bytes() == b"audio" and existing.read_bytes() == b"untouched"
    with pytest.raises(RecordingRenameError, match="уже есть в очереди"):
        rename_recording(entry, existing.stem, [entry, queue_state.QueueEntry(existing)])


def test_destination_may_not_take_over_a_saved_result(recording, sample_result):
    destination = recording.with_name("История.wav")
    stamp = queue_state.file_fingerprint(recording)
    archived = queue_state.saved_result_path(destination, stamp)
    save_editor_json(sample_result, archived, source_path=destination, auto_speakers=False)
    entry = queue_state.QueueEntry(recording)
    before = archived.read_bytes()

    with pytest.raises(RecordingRenameError, match="сохранённая расшифровка"):
        rename_recording(entry, "История", [entry])

    assert archived.read_bytes() == before
    assert recording.is_file() and not destination.exists()


def test_case_only_rename_and_reverse_keep_result_and_card(recording, sample_result):
    card = save_recording(recording, user_note="Сохранить")
    stamp = queue_state.file_fingerprint(recording)
    original_result = queue_state.saved_result_path(recording, stamp)
    save_editor_json(sample_result, original_result, source_path=recording, auto_speakers=False)
    entry = queue_state.QueueEntry(recording, queue_state.record_completion(
        recording, stamp, {"json": original_result}, no_speech=False,
    ))
    renamed = rename_recording(entry, recording.stem.upper(), [entry])
    assert [path.name for path in recording.parent.iterdir()] == [renamed.path.name]
    assert renamed.path.name == "РАЗГОВОР.wav"
    assert queue_state.load_queue()[0].path.name == renamed.path.name
    assert load_recording(renamed.path) == card
    assert renamed.completion.is_current(renamed.path)

    restored = rename_recording(renamed, recording.stem, [renamed])
    assert [path.name for path in recording.parent.iterdir()] == [recording.name]
    assert restored.path.name == recording.name and restored.completion.json_path == original_result
    assert restored.completion.is_current(restored.path) and load_recording(restored.path) == card
    assert not renamed.completion.json_path.exists()


def test_failed_rollback_preserves_a_file_created_at_the_old_path(recording, monkeypatch):
    entry = queue_state.QueueEntry(recording)

    def failed_save(_entries):
        recording.write_bytes(b"new bystander")
        return False

    monkeypatch.setattr(queue_state, "save_queue", failed_save)
    with pytest.raises(RecordingRenameError, match="Не удалось вернуть исходное имя"):
        rename_recording(entry, "Новое имя", [entry])

    assert recording.read_bytes() == b"new bystander"
    assert recording.with_name("Новое имя.wav").read_bytes() == b"audio"


@pytest.mark.parametrize("queue_save_fails", [False, True])
def test_alignment_checkpoint_follows_queue_transaction(recording, sample_result, sample_config,
                                                        monkeypatch, queue_save_fails):
    stamp = queue_state.file_fingerprint(recording)
    checkpoint, mtime_ns = transcribe.TranscribeEngine._checkpoint_location(recording, sample_config)
    payload = {"stage": "transcribed", "source_mtime_ns": mtime_ns, "segments": []}
    queue_state.atomic_write_json(checkpoint, payload)
    issue = queue_state.QueueIssue(stamp, "Не хватает памяти", deferred=True)
    entry = queue_state.QueueEntry(recording, issue=issue, align_checkpoint=checkpoint.name, align_source=stamp)
    assert queue_state.save_queue([entry])

    if queue_save_fails:
        monkeypatch.setattr(queue_state, "save_queue", lambda entries: False)
        with pytest.raises(RecordingRenameError, match="Имя файла восстановлено"):
            rename_recording(entry, "Новое имя", [entry], edited=sample_result, checkpoint_config=sample_config)
        assert recording.read_bytes() == b"audio"
        assert not recording.with_name("Новое имя.wav").exists()
        assert queue_state.load_queue() == [entry]
        assert list(checkpoint.parent.iterdir()) == [checkpoint]
        assert not list(queue_state.result_state_dir().rglob("*.json"))
        assert not list(recordings_dir().rglob("*.json"))
    else:
        renamed = rename_recording(entry, "Новое имя", [entry], checkpoint_config=sample_config)
        target, _ = transcribe.TranscribeEngine._checkpoint_location(renamed.path, sample_config)
        assert json.loads(target.read_text(encoding="utf-8")) == payload
        assert renamed.align_checkpoint == target.name and renamed.align_source == stamp
        assert renamed.issue == issue and queue_state.load_queue() == [renamed]
        assert not checkpoint.exists()


def test_incompatible_checkpoint_is_kept_and_stale_marker_does_not_block_rename(recording, sample_config):
    checkpoint, _ = transcribe.TranscribeEngine._checkpoint_location(recording, sample_config)
    queue_state.atomic_write_json(checkpoint, {"segments": []})
    entry = queue_state.QueueEntry(recording, align_checkpoint=checkpoint.name,
                                   align_source=queue_state.file_fingerprint(recording))
    with pytest.raises(RecordingRenameError, match="сохранён прогресс"):
        rename_recording(entry, "Новое имя", [entry], checkpoint_config=replace(sample_config, language="en"))
    assert checkpoint.is_file() and recording.is_file()

    absent = replace(entry, align_checkpoint="missing.json")
    renamed = rename_recording(absent, "Новое имя", [absent])
    assert renamed.align_checkpoint is None and renamed.align_source is None
    assert checkpoint.is_file()
