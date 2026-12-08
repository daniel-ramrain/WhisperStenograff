import logging
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

import transcribe
from transcribe import Segment, Step, TranscribeConfig, TranscribeEngine, TranscribeResult, TranscriptionCancelled


def _native_timeline(*turns):
    timeline = SimpleNamespace(itertracks=lambda *, yield_label: iter(
        (SimpleNamespace(start=start, end=end), None, speaker) for start, end, speaker in turns
    ))
    return SimpleNamespace(speaker_diarization=timeline)


def test_standalone_diarization_keeps_edits_and_reports_native_stages(monkeypatch, caplog):
    engine = TranscribeEngine()
    decode = Mock(return_value=np.zeros(16000, dtype=np.float32))
    monkeypatch.setattr(engine, "_load_audio", decode)
    forbidden = Mock(side_effect=AssertionError("ASR or alignment ran"))
    monkeypatch.setattr(engine, "_transcribe", forbidden)
    monkeypatch.setattr(engine, "_align", forbidden)
    monkeypatch.setattr(transcribe.torch, "get_num_threads", lambda: 10)
    set_threads = Mock()
    monkeypatch.setattr(transcribe.torch, "set_num_threads", set_threads)

    def native(audio, *, num_speakers, min_speakers, max_speakers, hook):
        assert audio["waveform"].shape == (1, 16000)
        assert audio["sample_rate"] == 16000
        assert (num_speakers, min_speakers, max_speakers) == (None, 2, 4)
        hook("segmentation", None, file=audio, total=2, completed=1)
        hook("segmentation", None, file=audio, total=2, completed=2)
        hook("speaker_counting", object(), file=audio)
        hook("embeddings", None, file=audio, total=2, completed=0)
        hook("embeddings", object(), file=audio, total=2, completed=1)
        hook("embeddings", object(), file=audio, total=2, completed=2)
        hook("embeddings", object(), file=audio)
        hook("discrete_diarization", object(), file=audio)
        return _native_timeline((0.2, 0.9, "SPEAKER_00"), (1.0, 1.8, "SPEAKER_01"))

    load = Mock(return_value=SimpleNamespace(model=native))
    monkeypatch.setattr(transcribe, "DiarizationPipeline", load)
    original = TranscribeResult(
        [Segment(0.1, 0.9, "  Правка с пробелами  ", "OLD"), Segment(1.0, 1.9, "Вторая реплика")],
        "ru", 2.0, 13.0, ["В журнале была ошибка"], diarization_pending=True,
    )
    config = TranscribeConfig(device="cpu", compute_type="int8", cpu_threads=2,
                              min_speakers=2, max_speakers=4, hf_token="hf_testing", diarize=False)
    progress = []
    with caplog.at_level(logging.INFO, logger="transcribe"):
        updated = engine.diarize_result(Path("source.wav"), original, config,
                                         on_progress=lambda *event: progress.append(event))
        engine.diarize_result(Path("source.wav"), updated, config)

    forbidden.assert_not_called()
    load.assert_called_once_with(token="hf_testing", device="cpu")
    assert decode.call_args_list == [call(Path("source.wav"), 2, None)] * 2
    assert set_threads.call_args_list == [call(2), call(10)] * 2
    assert [(s.start, s.end, s.text) for s in updated.segments] == [
        (s.start, s.end, s.text) for s in original.segments
    ]
    assert [s.speaker for s in updated.segments] == ["SPEAKER_00", "SPEAKER_01"]
    assert original.segments[0].speaker == "OLD"
    assert original.diarization_pending and not updated.diarization_pending
    assert (updated.language, updated.duration_audio, updated.duration_processing, updated.warnings) == (
        original.language, original.duration_audio, original.duration_processing, original.warnings,
    )
    assert all(step is Step.DIARIZE for step, _, _ in progress)
    fractions = [fraction for _, fraction, _ in progress]
    assert fractions == sorted(fractions)
    assert fractions[0] == 0.0 and fractions[-1] == 1.0
    assert any(not message and 0.45 < fraction < 0.90 for _, fraction, message in progress)
    for stage in ("загрузка модели", "анализ участков речи", "извлечение признаков голосов",
                  "кластеризация и сборка разметки", "повторное использование загруженной модели"):
        assert f"Диаризация · {stage}" in caplog.text


def test_stop_at_native_embedding_batch_leaves_saved_text_unchanged(monkeypatch):
    engine = TranscribeEngine()
    stop = Event()
    monkeypatch.setattr(engine, "_load_audio", Mock(return_value=np.zeros(16000, dtype=np.float32)))
    assign = Mock(side_effect=AssertionError("cancelled job assigned speakers"))
    monkeypatch.setattr(transcribe, "assign_word_speakers", assign)

    def native(audio, *, hook, **kwargs):
        hook("speaker_counting", object())
        hook("embeddings", None, total=3, completed=0)
        stop.set()
        hook("embeddings", object(), total=3, completed=1)
        pytest.fail("processing continued after the cancellation hook")

    monkeypatch.setattr(engine, "_load_diarizer", Mock(return_value=SimpleNamespace(model=native)))
    original = TranscribeResult([Segment(0, 1, "Ручная правка", "SPEAKER_01")], diarization_pending=True)
    config = TranscribeConfig(device="cpu", compute_type="int8", hf_token="hf_testing")
    with pytest.raises(TranscriptionCancelled):
        engine.diarize_result(Path("source.wav"), original, config, should_stop=stop.is_set)
    assert original.diarization_pending and original.segments[0].speaker == "SPEAKER_01"
    assign.assert_not_called()


def test_unmatched_timeline_keeps_previous_labels(monkeypatch):
    engine = TranscribeEngine()
    monkeypatch.setattr(engine, "_load_audio", Mock(return_value=np.zeros(16000, dtype=np.float32)))
    model = Mock(return_value=_native_timeline((3.0, 4.0, "SPEAKER_00")))
    monkeypatch.setattr(engine, "_load_diarizer", Mock(return_value=SimpleNamespace(model=model)))
    original = TranscribeResult([Segment(0, 1, "Существующий текст", "SPEAKER_01")])
    config = TranscribeConfig(device="cpu", compute_type="int8", hf_token="hf_testing")
    with pytest.raises(RuntimeError, match="не нашла спикеров"):
        engine.diarize_result(Path("source.wav"), original, config)
    assert original.segments[0].speaker == "SPEAKER_01"
