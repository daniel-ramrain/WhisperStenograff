"""Tests for all export formats."""

import json
from pathlib import Path

from ui.exporters import export_txt, export_srt, export_json, export_docx, export_all


class TestExportTxt:
    def test_creates_file(self, sample_result, tmp_output):
        tmp_output.mkdir()
        path = export_txt(sample_result, tmp_output / "test.txt")
        assert path.exists()

    def test_content_format(self, sample_result, tmp_output):
        tmp_output.mkdir()
        path = export_txt(sample_result, tmp_output / "test.txt")
        content = path.read_text(encoding="utf-8")
        assert "SPEAKER_00" in content
        assert "Hello world" in content
        assert "[00:00 - 00:03]" in content

    def test_all_segments_present(self, sample_result, tmp_output):
        tmp_output.mkdir()
        path = export_txt(sample_result, tmp_output / "test.txt")
        lines = path.read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 3


class TestExportSrt:
    def test_creates_file(self, sample_result, tmp_output):
        tmp_output.mkdir()
        path = export_srt(sample_result, tmp_output / "test.srt")
        assert path.exists()

    def test_srt_numbering(self, sample_result, tmp_output):
        tmp_output.mkdir()
        path = export_srt(sample_result, tmp_output / "test.srt")
        content = path.read_text(encoding="utf-8")
        assert content.startswith("1\n")
        assert "\n2\n" in content
        assert "\n3\n" in content

    def test_srt_timestamps(self, sample_result, tmp_output):
        tmp_output.mkdir()
        path = export_srt(sample_result, tmp_output / "test.srt")
        content = path.read_text(encoding="utf-8")
        assert "00:00:00,000 --> 00:00:03,500" in content


class TestExportJson:
    def test_creates_valid_json(self, sample_result, tmp_output):
        tmp_output.mkdir()
        path = export_json(sample_result, tmp_output / "test.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["language"] == "en"
        assert len(data["segments"]) == 3

    def test_json_speakers(self, sample_result, tmp_output):
        tmp_output.mkdir()
        path = export_json(sample_result, tmp_output / "test.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        assert "SPEAKER_00" in data["speakers"]
        assert "SPEAKER_01" in data["speakers"]

    def test_json_timestamps_rounded(self, sample_result, tmp_output):
        tmp_output.mkdir()
        path = export_json(sample_result, tmp_output / "test.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        seg = data["segments"][0]
        assert seg["start"] == 0.0
        assert seg["end"] == 3.5


class TestExportDocx:
    def test_creates_file(self, sample_result, tmp_output):
        tmp_output.mkdir()
        path = export_docx(sample_result, tmp_output / "test.docx")
        assert path.exists()
        assert path.stat().st_size > 0


class TestExportAll:
    def test_creates_all_formats(self, sample_result, tmp_output):
        paths = export_all(sample_result, tmp_output, "test")
        assert set(paths.keys()) == {"txt", "srt", "json", "docx"}
        for p in paths.values():
            assert p.exists()

    def test_creates_output_dir(self, sample_result, tmp_path):
        out = tmp_path / "new_dir" / "nested"
        paths = export_all(sample_result, out, "test")
        assert out.exists()
