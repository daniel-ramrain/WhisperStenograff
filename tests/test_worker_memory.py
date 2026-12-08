"""Exercise memory failure routing without loading recognition models."""

import errno
from collections import deque

import pytest

from transcribe import Step, TranscribeConfig, TranscribeResult, TranscriptionCancelled
from ui.queue_state import file_fingerprint
from ui.worker import TranscribeWorker


class FakeEngine:
    def __init__(self, *attempts):
        self.attempts = deque(attempts)
        self.calls = []
        self.unloads = 0

    def unload(self):
        self.unloads += 1

    def run(self, path, config, **callbacks):
        self.calls.append((path, config.batch_size))
        return self.attempts.popleft()(**callbacks)


def fail_at(exc, step=Step.TRANSCRIBE, progress=0.25):
    def run(*, on_progress, should_stop):
        on_progress(step, progress, "")
        raise exc
    return run


def collect(worker):
    events = []

    def receive(kind, idx, detail, source=None):
        events.append((kind, idx, detail, source))
        worker.acknowledge_result()

    worker.file_finished.connect(lambda *args: receive("result", *args))
    worker.file_error.connect(lambda *args: receive("error", *args))
    worker.file_memory_error.connect(lambda *args: receive("memory", *args))
    return events


@pytest.mark.parametrize("error", [MemoryError(), OSError(errno.ENOMEM, "allocation failure"),
                                   RuntimeError("CUDA error: out of memory"),
                                   RuntimeError("CUDNN_STATUS_ALLOC_FAILED")])
def test_memory_error_reports_the_source_and_does_not_retry_by_default(tmp_path, error):
    path = tmp_path / "audio.wav"
    path.touch()
    worker = TranscribeWorker()
    engine = FakeEngine(fail_at(error))
    events = collect(worker)
    worker.setup([path], TranscribeConfig(batch_size=8), engine=engine, wait_for_save=True)
    worker.run()
    assert [batch for _, batch in engine.calls] == [8]
    assert [(kind, idx, stamp) for kind, idx, _, stamp in events] == [("memory", 0, file_fingerprint(path))]
    assert not worker.stop_requested
    assert engine.unloads == 1


@pytest.mark.parametrize("step,progress,batch", [
    (Step.LOAD_AUDIO, 0.4, 8), (Step.TRANSCRIBE, 0.0, 8),
    (Step.TRANSCRIBE, 1.0, 8), (Step.ALIGN, 0.1, 8),
    (Step.DIARIZE, 0.1, 8), (Step.TRANSCRIBE, 0.25, 1),
])
def test_smaller_batch_is_only_used_during_asr(tmp_path, step, progress, batch):
    path = tmp_path / "audio.wav"
    path.touch()
    worker = TranscribeWorker()
    engine = FakeEngine(fail_at(MemoryError(), step, progress))
    events = collect(worker)
    worker.setup([path], TranscribeConfig(batch_size=batch), engine=engine,
                 wait_for_save=True, retry_smaller_batch=True)
    worker.run()
    assert [size for _, size in engine.calls] == [batch]
    assert [kind for kind, *_ in events] == ["memory"]


@pytest.mark.parametrize("second_succeeds", [True, False])
def test_smaller_batch_retries_down_to_one_only_if_needed(tmp_path, second_succeeds):
    path = tmp_path / "audio.wav"
    path.touch()
    config = TranscribeConfig(batch_size=8)
    worker = TranscribeWorker()
    second = (lambda **_: TranscribeResult()) if second_succeeds else fail_at(MemoryError())
    engine = FakeEngine(fail_at(MemoryError()), second, *(fail_at(MemoryError()) for _ in range(3)))
    events = collect(worker)
    worker.setup([path], config, engine=engine, wait_for_save=True, retry_smaller_batch=True)
    worker.run()
    assert [batch for _, batch in engine.calls] == ([8, 4] if second_succeeds else [8, 4, 3, 2, 1])
    assert config.batch_size == 8
    assert [kind for kind, *_ in events] == ["result" if second_succeeds else "memory"]
    assert engine.unloads == (0 if second_succeeds else 1)


def test_cudnn_compatibility_failure_is_an_ordinary_error(tmp_path):
    path = tmp_path / "audio.wav"
    path.touch()
    worker = TranscribeWorker()
    engine = FakeEngine(fail_at(RuntimeError("cuDNN_STATUS_NOT_SUPPORTED")))
    events = collect(worker)
    worker.setup([path], TranscribeConfig(batch_size=8), engine=engine,
                 wait_for_save=True, retry_smaller_batch=True)
    worker.run()
    assert [batch for _, batch in engine.calls] == [8]
    assert events == [("error", 0, "cuDNN_STATUS_NOT_SUPPORTED", None)]


def test_watchdog_stop_calls_memory_handler_and_next_file_can_run(tmp_path):
    paths = [tmp_path / name for name in ("first.wav", "second.wav")]
    for path in paths:
        path.touch()
    worker = TranscribeWorker()

    def stop_for_memory(*, on_progress, should_stop):
        worker.request_memory_stop("Слишком мало свободной RAM")
        assert should_stop()
        raise TranscriptionCancelled()

    def complete_next(*, on_progress, should_stop):
        assert not should_stop()
        assert engine.unloads == 1
        return TranscribeResult()

    engine = FakeEngine(stop_for_memory, complete_next)
    events = collect(worker)
    worker.setup(paths, TranscribeConfig(batch_size=8), engine=engine, wait_for_save=True)
    worker.run()
    assert not worker.stop_requested
    assert engine.calls == [(paths[0], 8), (paths[1], 8)]
    assert events[0] == ("memory", 0, "Слишком мало свободной RAM", file_fingerprint(paths[0]))
    assert events[1][:2] == ("result", 1)


def test_human_stop_does_not_turn_into_memory_error(tmp_path):
    path = tmp_path / "audio.wav"
    path.touch()
    worker = TranscribeWorker()

    def stop_by_hand(*, on_progress, should_stop):
        worker.request_stop()
        worker.request_memory_stop("Не хватило RAM")
        assert should_stop()
        raise TranscriptionCancelled()

    events = collect(worker)
    engine = FakeEngine(stop_by_hand)
    worker.setup([path], TranscribeConfig(), engine=engine, wait_for_save=True)
    worker.run()
    assert worker.stop_requested
    assert not events
