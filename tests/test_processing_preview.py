from unittest.mock import Mock

import numpy as np
import pytest

import transcribe
from transcribe import Segment, TranscribeConfig, TranscribeEngine, TranscribeResult
from ui.hardware import MemoryBudget, MemoryInfo, fit_batch_size, whisper_size_gb
from ui.worker import TranscribeWorker


def test_admission_uses_highest_fitting_batch_for_each_recording():
    config = {"device": "cuda", "compute_type": "float16", "model": "large-v3-turbo",
              "diarize": True, "batch_size": 3, "auto_batch": True}
    memory = MemoryInfo(True, 10.0, 6.7, 16, 8)
    assert fit_batch_size(config, memory, longest_seconds=60) == 2
    assert fit_batch_size({**config, "auto_batch": False}, memory) is None
    memory.vram_free_gb = 9.0
    assert fit_batch_size(config, memory) == 3
    assert fit_batch_size(config, memory, unknown_files=1) is None
    assert config["batch_size"] == 3
    assert whisper_size_gb("large-v3-turbo", "int8") == pytest.approx(.935)


def test_shortfall_includes_the_missing_system_reserve():
    budget = MemoryBudget(needed_gb=2.19, free_gb=.89, reserve_gb=1.64)
    assert budget.usable_gb == 0
    assert budget.shortfall_gb == pytest.approx(2.94)
    assert MemoryBudget(2.19, 6, 1.64).shortfall_gb == 0
    assert MemoryBudget(2.19, None, 1.64).shortfall_gb is None


def test_retry_preserves_config_and_resets_the_batch_for_the_next_file(tmp_path):
    files = [tmp_path / name for name in ("first.wav", "second.wav")]
    for path in files:
        path.touch()
    attempts = []
    def run(path, cfg, **kwargs):
        attempts.append((path, cfg.batch_size, cfg.compute_type, cfg.model_name))
        if path == files[0] and cfg.batch_size > 1:
            # First allocation fails before WhisperX's first progress callback.
            raise transcribe.WhisperBatchMemoryError("allocation")
        return TranscribeResult()
    worker = TranscribeWorker()
    reductions = []
    worker.batch_changed.connect(lambda *args: reductions.append(args))
    config = TranscribeConfig(model_name="small", device="cpu", compute_type="int8", batch_size=3)
    worker.setup(files, config, engine=Mock(run=run), retry_smaller_batch=True)
    worker.run()
    assert [(path, batch) for path,batch,_,_ in attempts] == [
        (files[0],3), (files[0],2), (files[0],1), (files[1],3)]
    assert all(precision == "int8" and model == "small" for _,_,precision,model in attempts)
    assert reductions == [(0,3,2),(0,2,1)]


def _stub_inference(tmp_path, monkeypatch):
    source = tmp_path / "meeting.wav"
    source.touch()
    monkeypatch.setattr(transcribe, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    engine = TranscribeEngine()
    engine._load_audio = Mock(return_value=np.zeros(16000))
    engine._transcribe = Mock(return_value={"segments":[{"text":"пример","start":0,"end":1}]})
    engine._align = Mock(return_value={"segments":[{"text":"пример","start":.1,"end":.9}]})
    return source, engine


def test_aligned_preview_and_checkpoint_survive_diarization_oom(tmp_path, monkeypatch):
    source, engine = _stub_inference(tmp_path, monkeypatch)
    engine._diarize = Mock(side_effect=MemoryError())
    config = TranscribeConfig(device="cpu", compute_type="int8", hf_token="hf_test")
    previews = []
    with pytest.raises(MemoryError):
        engine.run(source, config, on_partial=previews.append)
    assert len(previews) == 1 and previews[0].diarization_pending
    assert previews[0].segments == [Segment(.1,.9,"пример")]
    def annotate(audio, aligned, *_):
        aligned["segments"][0]["speaker"] = "SPEAKER_01"
        return aligned
    engine._diarize = annotate
    result = engine.run(source, config, on_partial=previews.append)
    assert result.segments == [Segment(.1,.9,"пример","SPEAKER_01")]
    assert not result.diarization_pending and previews[-1].segments[0].speaker == "UNKNOWN"
    engine._transcribe.assert_called_once()
    engine._align.assert_called_once()
    assert len(previews) == 2


def test_single_speaker_avoids_token_and_diarizer_and_precision_change_repeats_asr(tmp_path, monkeypatch):
    source, engine = _stub_inference(tmp_path, monkeypatch)
    engine._diarize = Mock(side_effect=AssertionError("unexpected pyannote load"))
    engine._resolve_hf_token = Mock(side_effect=AssertionError("unexpected token access"))
    config = TranscribeConfig(device="cpu", compute_type="int8", num_speakers=1)
    result = engine.run(source, config)
    assert result.segments[0].speaker == "SPEAKER_00"
    assert not result.diarization_pending
    config.compute_type = "float32"
    engine.run(source, config)
    assert engine._transcribe.call_count == 2


@pytest.mark.parametrize(("key", "changed"), [("model_name", "medium"), ("language", "en")])
def test_changing_recognition_settings_does_not_restore_another_transcript(tmp_path, monkeypatch, key, changed):
    from dataclasses import replace

    source, engine = _stub_inference(tmp_path, monkeypatch)
    config = TranscribeConfig(model_name="tiny", language="ru", device="cpu", compute_type="int8", diarize=False)
    assert engine.run(source, config).segments[0].text == "пример"
    engine._align.return_value = {"segments": [{"text": "новый результат", "start": 0.1, "end": 0.9}]}
    another = engine.run(source, replace(config, **{key: changed}))
    assert another.segments[0].text == "новый результат"
    assert engine._transcribe.call_count == 2
    assert engine.run(source, replace(config, batch_size=1)).segments[0].text == "пример"
    assert engine._transcribe.call_count == 2
