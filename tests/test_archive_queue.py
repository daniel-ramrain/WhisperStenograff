"""Archive workflow regressions exercised without starting a speech model."""

import json
import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from transcribe import Segment, TranscribeConfig, TranscribeEngine, TranscribeResult
from ui import queue_state
from ui.exporters import export_all, load_json_result


def test_silent_export_has_terminal_status_and_source(tmp_path):
    source = tmp_path / "capture.mp4"
    source.write_bytes(b"synthetic")
    result = TranscribeResult(duration_audio=2)
    outputs = export_all(result, tmp_path / "results", source.stem, source_path=source)
    payload = json.loads(outputs["json"].read_text(encoding="utf-8"))
    assert payload["source_path"] == str(source.resolve())
    assert payload["status"] == "no_speech"
    assert load_json_result(outputs["json"]).no_speech


@pytest.mark.parametrize("changed", ["source", "json", "srt"])
def test_completed_queue_entry_reopens_only_if_unchanged(tmp_path, monkeypatch, changed):
    state = tmp_path / "session" / "queue.json"
    monkeypatch.setattr(queue_state, "_STATE_PATH", state)
    source = tmp_path / "capture.mp4"
    source.write_bytes(b"synthetic")
    pending = tmp_path / "unfinished.mp4"
    result = TranscribeResult(segments=[Segment(0, 1, "hello")])
    outputs = export_all(result, tmp_path / "results", source.stem, source_path=source)
    receipt = queue_state.record_completion(
        source, queue_state.file_fingerprint(source), outputs, no_speech=False,
    )
    assert queue_state.save_queue([
        queue_state.QueueEntry(source, receipt), queue_state.QueueEntry(pending),
    ])
    first, second = queue_state.load_queue()
    assert first.path == source and first.completion.is_current(source)
    assert second.path == pending and second.completion is None

    if changed == "source":
        source.write_bytes(b"different original")
    elif changed == "json":
        outputs["json"].write_text("{}", encoding="utf-8")
    else:
        outputs["srt"].unlink()
    assert not first.completion.is_current(source)


def test_legacy_queue_keeps_unfinished_paths(tmp_path, monkeypatch):
    state = tmp_path / "queue.json"
    source = tmp_path / "not-mounted.mp4"
    state.write_text(json.dumps({"files": [str(source)]}), encoding="utf-8")
    monkeypatch.setattr(queue_state, "_STATE_PATH", state)
    assert queue_state.load_queue() == [queue_state.QueueEntry(source)]


def test_empty_speech_skips_postprocessing_and_reuses_checkpoint(tmp_path, monkeypatch):
    import numpy as np
    import transcribe

    source = tmp_path / "capture.wav"
    source.write_bytes(b"synthetic")
    monkeypatch.setattr(transcribe, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    engine = TranscribeEngine()
    monkeypatch.setattr(engine, "_load_audio", Mock(return_value=np.zeros(16000)))
    recognize = Mock(return_value={"segments": [], "language": "ru"})
    align = Mock(side_effect=AssertionError("alignment ran on an empty result"))
    diarize = Mock(side_effect=AssertionError("diarization ran on an empty result"))
    monkeypatch.setattr(engine, "_transcribe", recognize)
    monkeypatch.setattr(engine, "_align", align)
    monkeypatch.setattr(engine, "_diarize", diarize)
    config = TranscribeConfig(device="cpu", diarize=True)
    assert engine.run(source, config).no_speech
    assert engine.run(source, config).no_speech
    recognize.assert_called_once()
    align.assert_not_called()
    diarize.assert_not_called()


def test_replaced_source_never_reuses_previous_pcm_checkpoint(tmp_path, monkeypatch):
    import numpy as np
    import transcribe

    source = tmp_path / "capture.wav"
    source.write_bytes(b"old")
    same_second = 1_700_000_000_000_000_000
    os.utime(source, ns=(same_second, same_second))
    cache = tmp_path / "checkpoints"
    monkeypatch.setattr(transcribe, "CHECKPOINT_DIR", cache)
    engine = TranscribeEngine()
    monkeypatch.setattr(engine, "_load_audio", Mock(return_value=np.zeros(16000)))
    raw = {"segments": [], "language": "ru"}
    config = TranscribeConfig(device="cpu", diarize=False)
    recognize = Mock(return_value=raw)
    monkeypatch.setattr(engine, "_transcribe", recognize)

    engine.run(source, config)
    source.write_bytes(b"new")
    later = same_second + 20_000_000
    os.utime(source, ns=(later, later))
    engine.run(source, config)
    assert recognize.call_count == 2

    def replace_during_inference(*args):
        source.write_bytes(b"remade")
        return raw

    source.write_bytes(b"other")
    recognize.side_effect = replace_during_inference
    engine.run(source, config)
    recognize.side_effect = None
    engine.run(source, config)
    assert recognize.call_count == 4


def test_background_cpu_bounds_torch_and_restores_it_on_error(monkeypatch):
    import transcribe

    engine = TranscribeEngine()
    monkeypatch.setattr(engine, "_run", Mock(side_effect=OSError("test")))
    monkeypatch.setattr(transcribe.torch, "get_num_threads", lambda: 12)
    set_threads = Mock()
    monkeypatch.setattr(transcribe.torch, "set_num_threads", set_threads)
    config = TranscribeConfig(device="cpu", cpu_threads=3)
    with pytest.raises(OSError, match="test"):
        engine.run(Path("capture.wav"), config)
    assert [call.args for call in set_threads.call_args_list] == [(3,), (12,)]
