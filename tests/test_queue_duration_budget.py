"""Cache estimates only for the media identities actually probed."""

import os
import time
import wave

import pytest
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from ui.file_queue import FileQueuePanel, _probe_stamp


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication(["duration-test", "-platform", "offscreen"])


@pytest.fixture
def panel(app, monkeypatch):
    monkeypatch.setattr(FileQueuePanel, "_find_ffprobe", staticmethod(lambda: None))
    panel = FileQueuePanel()
    yield panel
    panel.deleteLater()


class ProbeResult:
    def __init__(self, value):
        self.value = value

    def readAllStandardOutput(self):
        return self.value

    def readAllStandardError(self):
        return b""

    def deleteLater(self):
        pass


def finish_probe(panel, path, value, *, stamp=None, success=True):
    probe = ProbeResult(value)
    panel._procs.add(probe)
    panel._on_probe_done(probe, path, stamp or _probe_stamp(path), success)


def test_duration_stats_only_include_selected_rows(panel, tmp_path):
    paths = [tmp_path / f"clip{i}.wav" for i in range(3)]
    for path in paths:
        path.touch()
    panel.add_paths(paths, animate=False)
    finish_probe(panel, paths[0], b"500")
    finish_probe(panel, paths[1], b"65.5")
    assert panel.duration_stats([1, 2]) == (65.5, 1)
    assert panel.duration_stats([0, 1, 2]) == (500.0, 1)
    assert panel.duration_stats([2]) == (0.0, 1)
    assert panel.duration_stats([]) == (0.0, 0)


@pytest.mark.parametrize("value", [b"", b"N/A", b"nan", b"inf", b"-1", b"0"])
def test_invalid_duration_is_unknown(panel, tmp_path, value):
    path = tmp_path / "clip.wav"
    path.touch()
    panel.add_paths([path], animate=False)
    finish_probe(panel, path, value)
    assert panel.duration_stats([0]) == (0.0, 1)


def test_failed_probe_does_not_accept_partial_output(panel, tmp_path):
    path = tmp_path / "clip.wav"
    path.touch()
    panel.add_paths([path], animate=False)
    finish_probe(panel, path, b"100.5", success=False)
    assert panel.duration_stats([0]) == (0.0, 1)


def test_replacement_at_same_path_invalidates_cached_duration(panel, tmp_path):
    path = tmp_path / "clip.wav"
    replacement = tmp_path / "replacement.wav"
    path.write_bytes(b"old")
    replacement.write_bytes(b"new")
    mtime_ns = path.stat().st_mtime_ns
    os.utime(replacement, ns=(mtime_ns, mtime_ns))
    panel.add_paths([path], animate=False)
    finish_probe(panel, path, b"500")
    replacement.replace(path)
    assert panel.duration_stats([0]) == (0.0, 1)
    assert panel._rows[0]._dur.text() == ""


def test_changes_during_probe_and_removal_do_not_leak_old_durations(panel, tmp_path):
    path = tmp_path / "clip.wav"
    path.touch()
    panel.add_paths([path], animate=False)
    stamp = _probe_stamp(path)
    path.write_bytes(b"more audio")
    finish_probe(panel, path, b"500", stamp=stamp)
    assert panel.duration_stats([0]) == (0.0, 1)
    finish_probe(panel, path, b"25")
    assert panel.duration_stats([0]) == (25.0, 0)
    panel._on_clear()
    panel.add_paths([path], animate=False)
    assert panel.duration_stats([0]) == (0.0, 1)


def test_priority_preserves_cached_and_inflight_duration_probes(panel, tmp_path):
    paths = [tmp_path / f"clip{i}.wav" for i in range(3)]
    for path in paths:
        path.touch()
    panel.add_paths(paths, animate=False)
    finish_probe(panel, paths[1], b"70")
    pending_stamp = _probe_stamp(paths[2])
    assert panel.move_before(paths[2], paths[0])
    finish_probe(panel, paths[2], b"120", stamp=pending_stamp)
    assert panel.duration_stats([0]) == (120.0, 0)
    assert panel.duration_stats([1]) == (0.0, 1)
    assert panel.duration_stats([2]) == (70.0, 0)
    assert [row._dur.text() for row in panel._rows] == ["2:00", "", "1:10"]


def test_stale_probe_queues_only_one_replacement(panel, tmp_path, monkeypatch):
    path = tmp_path / "clip.wav"
    path.touch()
    panel.add_paths([path], animate=False)
    old_stamp = _probe_stamp(path)
    path.write_bytes(b"replacement audio")
    panel._ffprobe = "ffprobe"
    monkeypatch.setattr(panel, "_start_next_probe", lambda: None)
    finish_probe(panel, path, b"41.0", stamp=old_stamp)
    for _ in range(3):
        assert panel.duration_stats([0]) == (0.0, 1)
    assert list(panel._probe_queue) == [path]


def test_failed_or_missing_sources_are_not_retried_until_they_change(panel, tmp_path, monkeypatch):
    path = tmp_path / "not-ready.wav"
    path.touch()
    panel.add_paths([path], animate=False)
    finish_probe(panel, path, b"", success=False)
    panel._ffprobe = "ffprobe"
    monkeypatch.setattr(panel, "_start_next_probe", lambda: None)
    for _ in range(2):
        assert panel.duration_stats([0]) == (0.0, 1)
    path.unlink()
    for _ in range(2):
        assert panel.duration_stats([0]) == (0.0, 1)
    assert not panel._probe_queue
    path.write_bytes(b"new recording")
    for _ in range(2):
        assert panel.duration_stats([0]) == (0.0, 1)
    assert list(panel._probe_queue) == [path]


def test_replacement_is_measured_by_ffprobe_without_readding(app, tmp_path):
    panel = FileQueuePanel()
    if not panel._ffprobe:
        pytest.skip("ffprobe is unavailable")
    path = tmp_path / "recording.wav"

    def write_audio(seconds):
        replacement = tmp_path / "replacement.wav"
        with wave.open(str(replacement), "wb") as stream:
            stream.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            stream.writeframes(bytes(seconds * 8000 * 2))
        replacement.replace(path)

    def wait_for_probe():
        deadline = time.monotonic() + 5
        while panel._procs and time.monotonic() < deadline:
            QTest.qWait(20)
        assert not panel._procs

    try:
        write_audio(1)
        panel.add_paths([path], animate=False)
        wait_for_probe()
        assert panel.duration_stats([0]) == (1.0, 0)
        write_audio(3)
        assert panel.duration_stats([0]) == (0.0, 1)
        assert panel.duration_stats([0]) == (0.0, 1)
        assert not panel._probe_queue
        wait_for_probe()
        assert panel.duration_stats([0]) == (3.0, 0)
    finally:
        panel.deleteLater()
