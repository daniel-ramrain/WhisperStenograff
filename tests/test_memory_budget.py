import pytest

from ui.hardware import MemoryInfo, assess_config, format_memory_summary


PROFILE = {
    "device": "cuda",
    "model": "large-v3-turbo",
    "compute_type": "float32",
    "batch_size": 1,
    "diarize": True,
}


def test_cuda_uses_free_vram_and_only_suggests_a_profile_that_fits():
    memory = MemoryInfo(True, vram_total_gb=8, vram_free_gb=4,
                        ram_total_gb=32, ram_free_gb=20)
    recommendation = assess_config(PROFILE, memory, longest_seconds=3600)
    assert not recommendation.fits
    assert recommendation.ram.fits
    assert not recommendation.vram.fits
    assert recommendation.budget_gb < 4
    assert recommendation.suggestion
    actual = assess_config({**PROFILE, **recommendation.suggestion}, memory, longest_seconds=3600)
    assert actual.fits


def test_cuda_also_needs_ram_for_decoded_audio():
    memory = MemoryInfo(True, vram_total_gb=24, vram_free_gb=20,
                        ram_total_gb=32, ram_free_gb=4.2)
    short = assess_config(PROFILE, memory, longest_seconds=10)
    long = assess_config(PROFILE, memory, longest_seconds=5400)
    assert short.fits
    assert long.vram.fits
    assert not long.ram.fits
    assert not long.fits
    assert long.suggestion is None
    assert long.ram.needed_gb - short.ram.needed_gb == pytest.approx((5400 - 10) * 96_000 / 1e9)


def test_cpu_uses_available_ram_instead_of_installed_ram():
    memory = MemoryInfo(False, ram_total_gb=64, ram_free_gb=1.5)
    recommendation = assess_config({**PROFILE, "device": "cpu"}, memory)
    assert not recommendation.fits
    assert recommendation.vram is None
    assert recommendation.ram.free_gb == 1.5
    assert recommendation.suggestion is None


@pytest.mark.parametrize("free, usable", [(None, None), (0.0, 0.0)])
def test_unavailable_ram_probe_is_distinct_from_zero_free(free, usable):
    memory = MemoryInfo(False, ram_total_gb=32, ram_free_gb=free)
    recommendation = assess_config({**PROFILE, "device": "cpu"}, memory)
    assert not recommendation.fits
    assert recommendation.ram.usable_gb == usable
    assert ("неизвестен" in format_memory_summary(memory)) == (free is None)


def test_missing_duration_is_not_reported_as_verified():
    memory = MemoryInfo(True, vram_total_gb=24, vram_free_gb=20,
                        ram_total_gb=32, ram_free_gb=24)
    recommendation = assess_config(PROFILE, memory, longest_seconds=10, unknown_files=2)
    assert recommendation.ram.fits and recommendation.vram.fits
    assert not recommendation.fits
    assert recommendation.suggestion is None
    assert any("Файлов без известной длительности: 2" in reason for reason in recommendation.reasons)


def test_cuda_probe_unavailable_suggests_cpu_only_if_ram_fits():
    enough = MemoryInfo(True, vram_total_gb=8, ram_total_gb=32, ram_free_gb=20)
    tight = MemoryInfo(True, vram_total_gb=8, ram_total_gb=32, ram_free_gb=1)
    recommendation = assess_config(PROFILE, enough)
    assert not recommendation.fits
    assert recommendation.vram.free_gb is None
    assert recommendation.suggestion["device"] == "cpu"
    assert assess_config({**PROFILE, **recommendation.suggestion}, enough).fits
    assert assess_config(PROFILE, tight).suggestion is None
