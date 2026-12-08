"""Integration test: run actual transcription on a small test file.

These tests require GPU with free VRAM and sufficient system memory.
They are marked xfail when resources are unavailable.
"""

import gc
import os
import pytest
from pathlib import Path

from transcribe import TranscribeEngine, TranscribeConfig, Step

TEST_MEDIA = Path(os.environ.get("WHISPERSTENOGRAFF_TEST_MEDIA", r"c:\Users\Danusha\Videos\Desktop\test.mp4"))

def _gpu_free_mb() -> float:
    import torch
    if not torch.cuda.is_available():
        return 0
    torch.cuda.empty_cache()
    gc.collect()
    free, total = torch.cuda.mem_get_info()
    return free / 1024 / 1024


@pytest.fixture(autouse=True)
def _clear_gpu(monkeypatch, tmp_path):
    """Free GPU memory before and after each test."""
    import torch
    import transcribe
    monkeypatch.setattr(transcribe, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    yield
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.mark.skipif(not TEST_MEDIA.exists(), reason="test.mp4 not found")
class TestTranscribeEngineReal:
    """Run real transcription with the tiny model (fast, low VRAM).

    These tests may fail if GPU is exhausted from prior runs.
    Reboot or close GPU-heavy apps before running.
    """

    @pytest.mark.xfail(reason="May fail if GPU memory exhausted", raises=RuntimeError)
    def test_transcribe_no_diarize(self):
        if _gpu_free_mb() < 500:
            pytest.skip("Not enough free GPU memory (need 500+ MB for tiny model)")

        config = TranscribeConfig(
            model_name="tiny",
            language="ru",
            device="cuda",
            compute_type="float16",
            batch_size=1,
            diarize=False,
        )
        progress_log = []

        def on_progress(step, progress, msg):
            progress_log.append((step, progress, msg))

        engine = TranscribeEngine()
        result = engine.run(TEST_MEDIA, config, on_progress=on_progress)

        assert len(result.segments) > 0
        assert result.duration_audio > 0
        assert result.duration_processing > 0
        assert result.language == "ru"

        for seg in result.segments:
            assert seg.start >= 0
            assert seg.end > seg.start
            assert len(seg.text.strip()) > 0

        steps_seen = {s.value for s, _, _ in progress_log}
        assert "load_audio" in steps_seen
        assert "transcribe" in steps_seen
        assert "align" in steps_seen

    @pytest.mark.xfail(reason="May fail if GPU memory exhausted", raises=(RuntimeError, OSError))
    def test_export_after_transcribe(self, tmp_path):
        if _gpu_free_mb() < 500:
            pytest.skip("Not enough free GPU memory")

        from ui.exporters import export_all

        config = TranscribeConfig(
            model_name="tiny",
            language="ru",
            device="cuda",
            compute_type="float16",
            batch_size=1,
            diarize=False,
        )
        engine = TranscribeEngine()
        result = engine.run(TEST_MEDIA, config)

        paths = export_all(result, tmp_path, "test_output")
        for fmt, p in paths.items():
            assert p.exists(), f"{fmt} file not created"
            assert p.stat().st_size > 0, f"{fmt} file is empty"
