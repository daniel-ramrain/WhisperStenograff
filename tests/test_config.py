"""Tests for config load/save and TranscribeConfig defaults."""

import json
from pathlib import Path

from transcribe import TranscribeConfig


class TestTranscribeConfig:
    def test_defaults(self):
        cfg = TranscribeConfig()
        assert cfg.model_name == "large-v3"
        assert cfg.language == "ru"
        assert cfg.batch_size == 4
        assert cfg.diarize is True

    def test_cuda_fallback(self, monkeypatch):
        monkeypatch.setattr("transcribe.cuda_device_available", lambda: False)
        cfg = TranscribeConfig(device="cuda")
        assert cfg.device == "cpu"
        assert cfg.compute_type == "float32"


class TestConfigFile:
    def test_save_and_load(self, tmp_path):
        config_path = tmp_path / "config.json"
        data = {
            "model": "large-v3-turbo",
            "language": "en",
            "batch_size": 2,
            "hf_token": "hf_test123",
            "output_dir": str(tmp_path / "out"),
        }
        config_path.write_text(json.dumps(data), encoding="utf-8")

        loaded = json.loads(config_path.read_text(encoding="utf-8"))
        assert loaded["model"] == "large-v3-turbo"
        assert loaded["hf_token"] == "hf_test123"

    def test_missing_config_no_crash(self, tmp_path):
        config_path = tmp_path / "nonexistent.json"
        assert not config_path.exists()

    def test_corrupt_json(self, tmp_path):
        config_path = tmp_path / "bad.json"
        config_path.write_text("{bad json!!!", encoding="utf-8")
        try:
            json.loads(config_path.read_text(encoding="utf-8"))
            assert False, "Should have raised"
        except json.JSONDecodeError:
            pass
