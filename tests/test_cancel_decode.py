"""Small subprocess and stage-boundary tests for cooperative cancellation."""

import subprocess
import sys
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest

import transcribe
from transcribe import TranscribeConfig, TranscribeEngine, TranscriptionCancelled


@pytest.fixture
def stand_in_for_ffmpeg(monkeypatch):
    """Exercise real process and pipe cleanup without an FFmpeg or model dependency."""
    popen = subprocess.Popen
    processes = []

    def install(program):
        def launch(command, **kwargs):
            process = popen([sys.executable, "-c", program], **kwargs)
            processes.append((command, process))
            return process

        monkeypatch.setattr(transcribe.subprocess, "Popen", launch)
        return processes

    yield install
    for _, process in processes:
        if process.poll() is None:
            process.kill()
            process.wait(2)


@pytest.mark.parametrize("limit, threads", [(None, "0"), (2, "2")])
def test_audio_decode_keeps_pcm_and_honors_thread_limit(stand_in_for_ffmpeg, limit, threads):
    processes = stand_in_for_ffmpeg(
        "import struct, sys; sys.stdout.buffer.write(struct.pack('<hhh', -32768, 0, 16384))"
    )
    pcm = TranscribeEngine._load_audio(Path("source.mp4"), limit)
    np.testing.assert_array_equal(pcm, np.array([-1, 0, .5], dtype=np.float32))
    command, process = processes[0]
    assert process.returncode == 0
    assert command[command.index("-threads") + 1] == threads
    assert ("-filter_threads" in command) == (limit is not None)
    assert command[command.index("-ar") + 1] == "16000"
    assert command[command.index("-ac") + 1] == "1"


@pytest.mark.parametrize("limit", [None, 2])
def test_cancel_decode_reaps_the_process(stand_in_for_ffmpeg, limit):
    processes = stand_in_for_ffmpeg("import time; time.sleep(8)")
    with pytest.raises(TranscriptionCancelled):
        TranscribeEngine._load_audio(Path("source.mp4"), limit, lambda: bool(processes))
    assert processes[0][1].returncode is not None


def test_decode_timeout_kills_unresponsive_process(stand_in_for_ffmpeg, monkeypatch):
    processes = stand_in_for_ffmpeg("import time; time.sleep(8)")
    popen = transcribe.subprocess.Popen
    terminate = Mock()
    kill = Mock()

    def stubborn_process(command, **kwargs):
        process = popen(command, **kwargs)
        monkeypatch.setattr(process, "terminate", terminate)
        kill.side_effect = process.kill
        monkeypatch.setattr(process, "kill", kill)
        return process

    monkeypatch.setattr(transcribe.subprocess, "Popen", stubborn_process)
    monkeypatch.setattr(transcribe, "_AUDIO_DECODE_TIMEOUT_SECONDS", .05)
    monkeypatch.setattr(transcribe, "_AUDIO_TERMINATE_TIMEOUT_SECONDS", .05)
    with pytest.raises(TimeoutError, match="FFmpeg"):
        TranscribeEngine._load_audio(Path("source.mp4"), 2)
    terminate.assert_called_once()
    kill.assert_called_once()
    assert processes[0][1].returncode is not None


def test_decode_error_keeps_stderr(stand_in_for_ffmpeg):
    stand_in_for_ffmpeg("import sys; sys.stderr.write('no audio stream'); sys.exit(1)")
    with pytest.raises(RuntimeError, match="no audio stream"):
        TranscribeEngine._load_audio(Path("source.mp4"), None)


@pytest.mark.parametrize("stage", ["align", "diarize"])
def test_cancel_on_return_from_blocking_native_stage(monkeypatch, tmp_path, stage):
    source = tmp_path / "source.wav"
    source.write_bytes(b"synthetic")
    stop = Event()
    raw = {"segments": [{"start": 0.0, "end": 1.0, "text": "речь"}], "language": "ru"}
    engine = TranscribeEngine()
    monkeypatch.setattr(transcribe, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    monkeypatch.setattr(engine, "_load_audio", Mock(return_value=np.zeros(16000)))
    monkeypatch.setattr(engine, "_transcribe", Mock(return_value=raw))
    monkeypatch.setattr(engine, "_resolve_hf_token", Mock(return_value=True))

    def align(*_):
        if stage == "align":
            stop.set()
        return raw

    def diarize(*_):
        stop.set()
        return raw

    monkeypatch.setattr(engine, "_align", align)
    diarization = Mock(side_effect=diarize)
    monkeypatch.setattr(engine, "_diarize", diarization)
    with pytest.raises(TranscriptionCancelled):
        engine.run(source, TranscribeConfig(device="cpu", diarize=stage == "diarize"),
                   should_stop=stop.is_set)
    assert diarization.call_count == (1 if stage == "diarize" else 0)
