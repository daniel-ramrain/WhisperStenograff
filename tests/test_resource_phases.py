"""The split pipeline must retain a recoverable transcript between model loads."""

import json
from dataclasses import replace
from unittest.mock import Mock

import pytest

import transcribe
from transcribe import (
    AlignmentCheckpointUnavailable, RecognitionCheckpoint, TranscribeConfig,
    TranscribeEngine, TranscribeResult, WhisperBatchMemoryError,
)
from ui.queue_state import file_fingerprint
from ui.worker import TranscribeWorker


@pytest.fixture
def phase_run(tmp_path, monkeypatch):
    source = tmp_path / "short.wav"
    source.write_bytes(b"synthetic")
    monkeypatch.setattr(transcribe, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    config = TranscribeConfig(device="cpu", compute_type="int8", diarize=False, resource_phase="recognize")
    engine = TranscribeEngine()
    engine._load_audio = Mock(return_value=range(16_000))
    engine._transcribe = Mock(return_value={"segments": [{"text": "речь", "start": 0, "end": 1}]})
    engine._align = Mock(return_value={"segments": [{"text": "речь", "start": .1, "end": .9}]})
    return engine, source, config


def test_speech_handoff_and_recovery_only_decode_when_needed(phase_run):
    engine, source, config = phase_run
    expected, _ = engine._checkpoint_location(source, config)
    checkpoint = engine.run(source, config)
    assert checkpoint == RecognitionCheckpoint(expected.name)
    assert json.loads(expected.read_text(encoding="utf-8"))["stage"] == "transcribed"
    engine._align.assert_not_called()
    assert engine.run(source, config) == checkpoint
    engine._load_audio.assert_called_once()

    align = replace(config, resource_phase="align")
    result = engine.run(source, align)
    assert isinstance(result, TranscribeResult)
    assert result.duration_audio == 1
    assert result.segments[0].start == .1
    assert result.segments[0].end == .9
    assert engine.run(source, align).segments == result.segments
    assert engine._load_audio.call_count == 2
    engine._transcribe.assert_called_once()
    engine._align.assert_called_once()


def test_silence_finishes_immediately(phase_run):
    engine, source, config = phase_run
    engine._transcribe.return_value = {"segments": []}
    for _ in range(2):
        result = engine.run(source, config)
        assert result.no_speech
        assert result.duration_audio == 1
    engine._load_audio.assert_called_once()
    engine._align.assert_not_called()


def test_failed_save_does_not_issue_handoff(phase_run, monkeypatch):
    engine, source, config = phase_run
    monkeypatch.setattr(transcribe, "atomic_write_json", Mock(side_effect=OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        engine.run(source, config)
    engine._align.assert_not_called()


def test_alignment_oom_preserves_the_raw_transcript_for_retry(phase_run):
    engine, source, config = phase_run
    checkpoint = engine.run(source, config)
    align = replace(config, resource_phase="align")
    engine._align.side_effect = MemoryError("allocation")
    with pytest.raises(MemoryError):
        engine.run(source, align)
    cache = transcribe.CHECKPOINT_DIR / checkpoint.name
    assert json.loads(cache.read_text(encoding="utf-8"))["stage"] == "transcribed"
    engine._align.side_effect = None
    assert engine.run(source, align).segments[0].text == "речь"
    engine._transcribe.assert_called_once()


@pytest.mark.parametrize("damage", ["missing", "broken", "timestamps", "model", "attempt", "source"])
def test_missing_or_mismatched_checkpoint_does_not_run_whisper(phase_run, damage):
    engine, source, config = phase_run
    checkpoint = engine.run(source, config)
    cache = transcribe.CHECKPOINT_DIR / checkpoint.name
    if damage == "missing":
        cache.unlink()
    elif damage == "broken":
        cache.write_bytes(b"{")
    elif damage == "timestamps":
        raw = json.loads(cache.read_text(encoding="utf-8"))
        raw["segments"][0]["end"] = None
        cache.write_text(json.dumps(raw), encoding="utf-8")
    elif damage == "model":
        config.model_name = "small"
    elif damage == "attempt":
        config.recognition_attempt = "new"
    elif damage == "source":
        source.write_bytes(b"replacement")
    with pytest.raises(AlignmentCheckpointUnavailable):
        engine.run(source, replace(config, resource_phase="align"))
    engine._load_audio.assert_called_once()
    engine._transcribe.assert_called_once()
    engine._align.assert_not_called()


def test_legacy_aligned_checkpoint_without_duration_uses_exact_pcm_duration(phase_run):
    engine, source, config = phase_run
    cache, mtime = engine._checkpoint_location(source, config)
    transcribe.atomic_write_json(cache, {"stage": "aligned", "source_mtime_ns": mtime,
                                        "segments": [{"start": .1, "end": .3, "text": "речь"}]})
    result = engine.run(source, replace(config, resource_phase="align"))
    assert result.duration_audio == 1
    engine._load_audio.assert_called_once()
    engine._transcribe.assert_not_called()
    engine._align.assert_not_called()


def test_one_model_family_is_kept_warm_between_files(phase_run):
    engine, _, _ = phase_run
    backend = Mock()
    engine._whisper = backend
    engine._align_cache = object()
    engine._diarizer = object()
    engine._free_vram = Mock()
    assert engine.prepare_phase("recognize")
    assert engine._whisper is backend
    assert engine._align_cache is None and engine._diarizer is None
    assert not engine.prepare_phase("recognize")
    engine._free_vram.assert_called_once()
    assert engine.prepare_phase("align")
    backend.model.model.unload_model.assert_called_once_with(to_cpu=False)
    assert engine._whisper is None
    engine._align_cache = object()
    assert engine.prepare_phase("speakers")
    assert engine._align_cache is None
    assert engine._free_vram.call_count == 3


def test_two_file_passes_never_hold_asr_and_alignment_at_once(phase_run, monkeypatch):
    import sys
    from types import SimpleNamespace

    engine, source, config = phase_run
    second = source.with_name("second.wav")
    second.touch()
    files = [source, second]
    del engine._transcribe, engine._align
    asr = Mock()
    asr.transcribe.return_value = {"segments": [{"start": 0, "end": 1, "text": "речь"}]}

    def load_align(**_):
        asr.model.model.unload_model.assert_called_once_with(to_cpu=False)
        assert engine._whisper is None
        return object(), {}

    whisperx = SimpleNamespace(
        load_model=Mock(return_value=asr), load_align_model=Mock(side_effect=load_align),
        align=Mock(return_value={"segments": [{"start": .1, "end": .9, "text": "речь"}]}),
    )
    monkeypatch.setitem(sys.modules, "whisperx", whisperx)
    assert all(isinstance(engine.run(path, config), RecognitionCheckpoint) for path in files)
    whisperx.load_align_model.assert_not_called()
    assert all(engine.run(path, replace(config, resource_phase="align")).segments for path in files)
    whisperx.load_model.assert_called_once()
    whisperx.load_align_model.assert_called_once()
    assert asr.transcribe.call_count == whisperx.align.call_count == 2


def test_worker_acks_checkpoints_separately_and_preserves_phase_on_retry(phase_run):
    engine, source, config = phase_run
    worker = TranscribeWorker()
    seen = []

    def receive(kind, *details):
        seen.append((kind, details))
        worker.acknowledge_result()

    worker.checkpoint_ready.connect(lambda *args: receive("ready", *args))
    worker.checkpoint_unavailable.connect(lambda *args: receive("missing", *args))
    worker.file_finished.connect(lambda *args: receive("final", *args))
    worker.file_error.connect(lambda *args: receive("error", *args))
    worker.file_memory_error.connect(lambda *args: receive("oom", *args))
    worker.partial_result.connect(lambda *args: receive("partial", *args))
    batches = []
    worker.batch_changed.connect(lambda index, before, after: batches.append((before, after)))
    raw = engine._transcribe.return_value
    engine._transcribe.side_effect = [WhisperBatchMemoryError("CUDA out of memory"), raw]
    worker.setup([source], config, engine=engine, defer_speakers=True, retry_smaller_batch=True,
                 wait_for_save=True, preview_results=True)
    worker.run()
    path, _ = engine._checkpoint_location(source, config)
    assert batches == [(4, 3)]
    assert seen == [("ready", (0, path.name, file_fingerprint(source)))]
    path.unlink()
    worker.setup([source], replace(config, resource_phase="align"), engine=engine, wait_for_save=True)
    worker.run()
    assert [(kind, details[0], details[2]) for kind, details in seen] == [
        ("ready", 0, file_fingerprint(source)), ("missing", 0, file_fingerprint(source))]
    assert engine._transcribe.call_count == 2
