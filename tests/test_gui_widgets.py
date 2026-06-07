"""Tests for GUI widgets (headless, no display needed for logic tests)."""

import json
from pathlib import Path

import pytest

from transcribe import TranscribeResult, Segment


class TestResultEditorLogic:
    """Test the result editor data model without rendering."""

    def test_segment_dataclass(self):
        seg = Segment(start=1.0, end=2.5, text="hello", speaker="SP_0")
        assert seg.start == 1.0
        assert seg.text == "hello"

    def test_result_speakers_property(self, sample_result):
        assert sample_result.speakers == ["SPEAKER_00", "SPEAKER_01"]

    def test_result_empty_speakers(self):
        result = TranscribeResult()
        assert result.speakers == []


class TestFileQueueLogic:
    def test_supported_extensions(self):
        from transcribe import SUPPORTED_EXTENSIONS
        assert ".mp4" in SUPPORTED_EXTENSIONS
        assert ".mp3" in SUPPORTED_EXTENSIONS
        assert ".wav" in SUPPORTED_EXTENSIONS
        assert ".docx" not in SUPPORTED_EXTENSIONS


class TestSettingsDialogConfig:
    def test_defaults_dict(self):
        from ui.settings_dialog import DEFAULTS
        assert DEFAULTS["model"] == "large-v3"
        assert DEFAULTS["language"] == "ru"
        assert DEFAULTS["device"] == "cuda"
        assert DEFAULTS["batch_size"] == 4

    def test_config_roundtrip(self, tmp_path):
        from ui.settings_dialog import DEFAULTS
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(DEFAULTS, indent=2), encoding="utf-8")
        loaded = json.loads(config_path.read_text(encoding="utf-8"))
        assert loaded == DEFAULTS


class TestLauncherLogic:
    def test_paths_exist(self):
        from launcher import ROOT, APP_ENTRY
        assert ROOT.exists()
        assert APP_ENTRY.exists()

    def test_find_python(self):
        from launcher import find_system_python
        python = find_system_python()
        assert python is not None, "Python not found on system"
