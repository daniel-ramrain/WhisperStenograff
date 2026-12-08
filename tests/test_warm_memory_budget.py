"""A warm engine still needs headroom for the next file."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ui.hardware import MemoryInfo, assess_config, format_wait_budget, plan_recording, ram_reserve_gb


CPU = {"device": "cpu", "model": "large-v3", "compute_type": "int8",
       "batch_size": 1, "diarize": False}
WARM = frozenset({"whisper", "align"})


@pytest.mark.parametrize("unload_error", [None, RuntimeError("native backend unavailable")])
def test_unloading_releases_native_whisper_without_copy_to_cpu(monkeypatch, unload_error):
    from transcribe import TranscribeEngine

    native = Mock()
    native.unload_model.side_effect = unload_error
    engine = TranscribeEngine()
    engine._whisper = SimpleNamespace(model=SimpleNamespace(model=native))
    engine._align_cache = object()
    engine._diarizer = object()
    release_cache = Mock()
    monkeypatch.setattr(engine, "_free_vram", release_cache)

    engine.unload()

    native.unload_model.assert_called_once_with(to_cpu=False)
    release_cache.assert_called_once_with()
    assert engine._whisper is None and engine._align_cache is None and engine._diarizer is None


def test_cpu_warm_weights_leave_batch_audio_and_reserve():
    memory = MemoryInfo(False, ram_total_gb=32, ram_free_gb=3.9)
    cold = assess_config(CPU, memory, longest_seconds=5)
    warm = assess_config(CPU, memory, longest_seconds=5, resident_models=WARM)
    long = assess_config(CPU, memory, longest_seconds=7200, resident_models=WARM)

    assert not cold.fits
    assert warm.fits
    assert not long.fits
    assert 0 < warm.ram.needed_gb < cold.ram.needed_gb
    assert warm.ram.reserve_gb == ram_reserve_gb(32)
    assert long.ram.needed_gb - warm.ram.needed_gb == pytest.approx((7200 - 5) * 96_000 / 1e9)


@pytest.mark.parametrize("phase,required,unrelated", [
    ("recognize", "whisper", {"align", "diarize"}),
    ("align", "align", {"whisper", "diarize"}),
])
def test_staged_estimate_only_credits_required_models_actually_resident(phase, required, unrelated):
    profile = {**CPU, "resource_phase": phase}
    memory = MemoryInfo(False, ram_total_gb=16, ram_free_gb=2.3)
    cold = assess_config(profile, memory, longest_seconds=90, suggest=False)
    other = assess_config(profile, memory, longest_seconds=90, resident_models=unrelated, suggest=False)
    warm = assess_config(profile, memory, longest_seconds=90, resident_models={required}, suggest=False)
    assert not cold.fits and other == cold and warm.fits
    assert cold.ram.reserve_gb == warm.ram.reserve_gb == 1.6


@pytest.mark.parametrize("defer, count, mark_later, needed", [
    (True, None, True, 1.95), (False, None, False, 3.55), (True, 1, False, 1.95),
])
def test_resuming_alignment_preserves_speaker_policy_and_ignores_asr_batch(defer, count, mark_later, needed):
    profile = {**CPU, "resource_phase": "align", "diarize": True, "auto_batch": True,
               "batch_size": 32, "defer_speakers_on_memory": defer, "num_speakers": count}
    memory = MemoryInfo(False, ram_total_gb=16, ram_free_gb=4.0)
    plan = plan_recording(profile, memory)
    assert plan.estimate.ram.needed_gb == pytest.approx(needed)
    assert (plan.batch == 32) == (needed < 2.4)
    assert plan.settings["batch_size"] == 32 and plan.settings["diarize"] == (not mark_later)
    assert bool(plan.settings.get("speakers_deferred")) == mark_later
    message = format_wait_budget(plan.estimate, {**plan.settings, "_batch_one": plan.estimate})
    assert "Для выравнивания таймкодов" in message and "batch" not in message


def test_alignment_then_speakers_budgets_for_reloaded_diarizer():
    profile = {**CPU, "resource_phase": "align", "diarize": True, "defer_speakers_on_memory": False}
    memory = MemoryInfo(False, ram_total_gb=16, ram_free_gb=3.0)
    plan = plan_recording(profile, memory, resident_models={"whisper", "align", "diarize"})
    assert plan.batch is None and plan.estimate.ram.needed_gb == pytest.approx(2.3)


def test_cuda_warm_weights_only_reduce_vram_budget():
    profile = {**CPU, "device": "cuda"}
    memory = MemoryInfo(True, vram_total_gb=8, vram_free_gb=1.8,
                        ram_total_gb=32, ram_free_gb=10)
    cold = assess_config(profile, memory, longest_seconds=3600)
    warm = assess_config(profile, memory, longest_seconds=3600, resident_models=WARM)
    assert warm.fits and not cold.fits
    assert warm.ram == cold.ram
    assert 0 < warm.vram.needed_gb < cold.vram.needed_gb
    assert warm.vram.reserve_gb == cold.vram.reserve_gb


def test_suggest_warm_same_model_with_smaller_batch_and_allow_no_suggestion():
    profile = {**CPU, "batch_size": 4}
    memory = MemoryInfo(False, ram_total_gb=32, ram_free_gb=3.6)
    current = assess_config(profile, memory, resident_models=WARM)
    no_alternative = assess_config(profile, memory, resident_models=WARM, suggest=False)
    assert not current.fits
    assert current.suggestion == {"batch_size": 1}
    assert no_alternative.suggestion is None


def test_suggestion_does_not_credit_whisper_after_precision_change():
    profile = {**CPU, "device": "cuda", "compute_type": "float32",
               "batch_size": 4, "diarize": True}
    memory = MemoryInfo(True, vram_total_gb=8, vram_free_gb=1.7,
                        ram_total_gb=32, ram_free_gb=4.2)
    recommendation = assess_config(profile, memory, resident_models=WARM | {"diarize"})
    assert not recommendation.fits
    assert recommendation.suggestion is None


def test_standalone_diarizer_credit_never_transfers_to_cpu_fallback():
    profile = {**CPU, "device": "cuda", "diarize_only": True}
    memory = MemoryInfo(True, vram_total_gb=8, vram_free_gb=0.8,
                        ram_total_gb=32, ram_free_gb=4.2)
    warm = assess_config(profile, memory, resident_models=frozenset({"diarize"}))
    cold = assess_config(profile, memory)
    assert not warm.fits
    assert 0 < warm.vram.needed_gb < cold.vram.needed_gb
    assert warm.suggestion is None


def test_engine_reports_only_loaded_and_matching_models(monkeypatch):
    import transcribe

    engine = transcribe.TranscribeEngine()
    cfg = transcribe.TranscribeConfig(device="cpu", compute_type="int8",
                                     hf_token="hf_test", cpu_threads=2)
    monkeypatch.setattr(transcribe.whisperx, "load_model", lambda *args, **kwargs: object())
    monkeypatch.setattr(transcribe.whisperx, "load_align_model", lambda *args, **kwargs: (object(), {}))
    monkeypatch.setattr(transcribe, "DiarizationPipeline", lambda **kwargs: object())
    monkeypatch.setattr(engine, "_resolve_hf_token", lambda *_: pytest.fail("token resolution ran"))
    monkeypatch.setattr(engine, "_free_vram", lambda: None)

    assert engine.cached_models(cfg) == frozenset()
    engine._load_whisper(cfg)
    engine._load_align(cfg)
    engine._load_diarizer(cfg)
    assert engine.cached_models(cfg) == WARM | {"diarize"}
    assert engine.cached_models(replace(cfg, cpu_threads=1)) == {"align", "diarize"}
    assert engine.cached_models(replace(cfg, language="en")) == {"diarize"}
    assert engine.cached_models(replace(cfg, hf_token=None)) == WARM
    assert engine.cached_models(replace(cfg, hf_token=" hf_test ")) == WARM | {"diarize"}
    engine.unload()
    assert engine.cached_models(cfg) == frozenset()
