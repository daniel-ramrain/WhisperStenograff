"""Shared fixtures for all tests."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TEST_MEDIA = Path(r"c:\Users\Danusha\Videos\Desktop\test.mp4")


@pytest.fixture
def tmp_output(tmp_path):
    return tmp_path / "output"


@pytest.fixture
def sample_result():
    from transcribe import TranscribeResult, Segment
    return TranscribeResult(
        segments=[
            Segment(start=0.0, end=3.5, text="Hello world", speaker="SPEAKER_00"),
            Segment(start=3.5, end=7.2, text="How are you", speaker="SPEAKER_01"),
            Segment(start=7.2, end=12.0, text="I am fine thanks", speaker="SPEAKER_00"),
        ],
        language="en",
        duration_audio=12.0,
        duration_processing=5.0,
    )


@pytest.fixture
def sample_config():
    from transcribe import TranscribeConfig
    return TranscribeConfig(
        model_name="tiny",
        language="ru",
        device="cuda",
        compute_type="float16",
        batch_size=1,
        diarize=False,
    )
