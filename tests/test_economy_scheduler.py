"""Exercise the actual queue, stage planner and checkpoint handoff with synthetic audio."""

import pytest

import transcribe
from tests.test_queue_workspace import configure_memory_admission, media, wait_for, window
from ui.file_queue import FileStatus


@pytest.mark.parametrize("free_ram, expected_phases", [
    (3.7, ["recognize"] * 4 + ["align"] * 4 + ["recognize"] * 2 + ["align"] * 2),
    (10.0, [None] * 6),
])
def test_economy_queue_respects_scope_and_preserves_results(
    window, tmp_path, monkeypatch, free_ram, expected_phases,
):
    paths = [media(tmp_path, f"clip-{i}.wav") for i in range(7)]
    window._file_queue.add_paths(paths, animate=False)
    configure_memory_admission(window, monkeypatch, [1.0] * len(paths), [free_ram])
    window._change_settings(None, {"model": "large-v3-turbo", "compute_type": "int8", "diarize": False,
                                   "archive_mode": False, "batch_size": 1})
    monkeypatch.setattr(transcribe, "CHECKPOINT_DIR", tmp_path / "raw")
    engine = window._ensure_engine()
    monkeypatch.setattr(engine, "_load_audio", lambda *args: range(16_000))
    monkeypatch.setattr(engine, "_transcribe", lambda *args: {
        "segments": [{"start": 0, "end": 1.0, "text": "одна секунда"}],
    })
    monkeypatch.setattr(engine, "_align", lambda audio, raw, config: raw)
    calls = []
    run = engine.run

    def record(path, config, **kwargs):
        calls.append((path, config.resource_phase, config.model_name, config.compute_type, config.batch_size))
        return run(path, config, **kwargs)

    monkeypatch.setattr(engine, "run", record)
    window._start_pass(list(range(6)), include_new=False)
    wait_for(lambda: window._worker is None)
    assert [phase for _, phase, *_ in calls] == expected_phases
    for path in paths[:6]:
        stages = [phase for source, phase, *_ in calls if source == path]
        assert stages == (["recognize", "align"] if free_ram == 3.7 else [None])
        assert window._queue_entries[path].completion.has_current_transcript(path)
        assert not window._queue_entries[path].align_checkpoint
    assert {tuple(call[2:]) for call in calls} == {("large-v3-turbo", "int8", 1)}
    assert window._file_queue.statuses == [FileStatus.DONE] * 6 + [FileStatus.PENDING]
    assert paths[-1] not in {call[0] for call in calls}


def test_full_run_exhausts_memory_in_alignment_then_recovers_saved_asr(window, tmp_path, monkeypatch):
    source = media(tmp_path, "recover.wav")
    window._file_queue.add_paths([source])
    configure_memory_admission(window, monkeypatch, [1.0], [8.0])
    monkeypatch.setattr(transcribe, "CHECKPOINT_DIR", tmp_path / "raw")
    engine = window._ensure_engine()
    monkeypatch.setattr(engine, "_load_audio", lambda *args: range(16_000))
    recognitions, attempts = [], []

    def recognize(*args):
        recognitions.append(True)
        return {"segments": [{"start": 0.0, "end": 1.0, "text": "речь"}]}

    def align(audio, raw, config):
        attempts.append(config.resource_phase)
        if len(attempts) == 1:
            raise MemoryError("allocation")
        return raw

    monkeypatch.setattr(engine, "_transcribe", recognize)
    monkeypatch.setattr(engine, "_align", align)
    window._start_pass([0])
    wait_for(lambda: window._worker is None)
    assert recognitions == [True]
    assert attempts == [None, "align"]
    assert window._queue_entries[source].completion.has_current_transcript(source)
    assert not window._queue_entries[source].align_checkpoint
