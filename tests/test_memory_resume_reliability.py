"""Memory admission and recovery on synthetic files; no models are loaded."""

from ui import hardware, main_window, queue_state
from ui.file_queue import FileStatus
from tests.test_queue_workspace import configure_memory_admission, media, wait_for, window


def test_stable_short_recording_resumes_while_larger_one_fluctuates(window, tmp_path, monkeypatch, sample_result):
    long, short = [media(tmp_path, name) for name in ("long.wav", "short.wav")]
    w = window
    w._file_queue.add_paths([long, short])
    free = [1.0]
    configure_memory_admission(w, monkeypatch, [10800, 2], free)
    calls = []

    class Engine:
        def run(self, path, config, **kwargs):
            calls.append(path)
            return sample_result

    monkeypatch.setattr(w, "_ensure_engine", Engine)
    w._on_start()
    assert w._memory_resume_timer.isActive()
    for gb in (4.25, 6.0, 4.25):
        free[0] = gb
        w._check_memory_resume()
    wait_for(lambda: calls and w._worker is None)
    assert calls == [short]
    assert w._file_queue.statuses == [FileStatus.DEFERRED, FileStatus.TEXT_READY]


def test_first_blocked_poll_releases_idle_models_then_rechecks(window, tmp_path, monkeypatch, sample_result):
    long, short = [media(tmp_path, name) for name in ("long.wav", "short.wav")]
    w = window
    w._file_queue.add_paths([long, short])
    free = [4.25]
    configure_memory_admission(w, monkeypatch, [10800, 2], free)
    calls = []

    class Engine:
        def run(self, path, config, **kwargs):
            calls.append(path)
            return sample_result

        def cached_models(self, config):
            return frozenset()

        def unload(self):
            calls.append("unload")
            free[0] = 8.0

    engine = Engine()
    w._engine = engine
    monkeypatch.setattr(w, "_ensure_engine", lambda: engine)
    w._on_start()
    wait_for(lambda: calls and w._worker is None)
    assert calls == [short] and w._memory_resume_timer.isActive()
    w._check_memory_resume()
    assert calls == [short, "unload"] and w._engine is None
    for _ in range(main_window._MEMORY_RESUME_SAMPLES):
        w._check_memory_resume()
    wait_for(lambda: w._worker is None)
    assert calls == [short, "unload", long]


def test_retry_during_automatic_wait_keeps_budget_and_failure_history(window, tmp_path, monkeypatch):
    w = window
    path = media(tmp_path, "waiting.wav")
    w._file_queue.add_paths([path])
    configure_memory_admission(w, monkeypatch, [2], [1.0])
    w._on_start()
    assert w._memory_resume_timer.isActive()
    w._memory_deferrals[path] = 1
    w._oom_baselines[path] = {"ОЗУ": 1.0}
    issue = w._queue_entries[path].issue
    writes = []
    monkeypatch.setattr(queue_state, "save_queue", lambda entries: writes.append(list(entries)) or True)
    w._on_retry_failed()
    assert w._queue_entries[path].issue == issue and w._file_queue.statuses == [FileStatus.DEFERRED]
    assert w._memory_deferrals[path] == 1 and w._oom_baselines[path] == {"ОЗУ": 1.0}
    assert w._memory_resume_timer.isActive() and not writes
    w._on_stop()
    w._on_retry_failed()
    assert w._worker is None and not w._memory_resume_timer.isActive()


def test_many_files_check_one_shared_profile_and_only_necessary_batch_sizes(window, tmp_path, monkeypatch):
    w = window
    paths = [media(tmp_path, f"clip{i}.wav") for i in range(32)]
    w._file_queue.add_paths(paths)
    configure_memory_admission(w, monkeypatch, [2] * len(paths), [1.0])
    w._change_settings(None, {"auto_batch": True, "batch_size": 32})
    build = w._build_config
    configs = []

    def counted(path, *, settings=None):
        configs.append(path)
        return build(path, settings=settings)

    monkeypatch.setattr(w, "_build_config", counted)
    assess = hardware.assess_config
    budgets = []

    def measured(cfg, *args, **kwargs):
        budgets.append(cfg["batch_size"])
        return assess(cfg, *args, **kwargs)

    monkeypatch.setattr(hardware, "assess_config", measured)
    admitted, deferred = w._memory_candidate(list(range(len(paths))))
    assert admitted is None and len(deferred) == len(paths)
    assert configs == paths[:1]
    assert set(budgets) == {1, 32} and len(budgets) <= 3 * len(paths)


def test_missing_gpu_counter_at_oom_recovers_only_after_gpu_headroom_returns(window, tmp_path, monkeypatch):
    w = window
    path = media(tmp_path, "driver-warmup.wav")
    w._file_queue.add_paths([path])
    vram = [None]
    monkeypatch.setattr(main_window, "get_memory_info",
                        lambda **opts: hardware.MemoryInfo(True, 8, vram[0], 16, 10))
    monkeypatch.setattr(w._file_queue, "duration_stats", lambda indices: (2, 0))
    w._active_path, w._active_index = path, 0
    w._run_paths = {path}
    w._active_config = w._build_config(path)
    w._active_config.device = "cuda"
    w._persist_worker_memory_error(0, "Не хватило видеопамяти для обработки файла.",
                                   queue_state.file_fingerprint(path))
    assert w._oom_baselines[path] == {"видеопамяти": None}
    assert w._memory_recovered_indices([0]) == []
    vram[0] = 4.0
    assert w._memory_recovered_indices([0]) == []
    assert w._oom_baselines[path] == {"видеопамяти": 4.0}
    vram[0] = 4.3
    assert w._memory_recovered_indices([0]) == [0]
    w._active_path = None


def test_batch_search_matches_every_budget_boundary():
    cfg = dict(model="tiny", device="cpu", compute_type="int8", batch_size=32, auto_batch=True, diarize=False)
    for expected in range(1, 33):
        known = hardware.MemoryInfo(False, ram_total_gb=16, ram_free_gb=16)
        rec = hardware.assess_config({**cfg, "batch_size": expected}, known, suggest=False)
        known.ram_free_gb = rec.ram.needed_gb + rec.ram.reserve_gb + 0.001
        assert hardware.fit_batch_size(cfg, known) == expected


def test_temporary_driver_loss_during_wait_keeps_job_for_automatic_resume(window, tmp_path, monkeypatch, sample_result):
    import transcribe

    w = window
    path = media(tmp_path, "driver-wait.wav")
    w._file_queue.add_paths([path])
    w._change_settings(None, {"model": "tiny", "device": "cuda", "batch_size": 1, "diarize": False})
    monkeypatch.setattr(transcribe, "cuda_device_available", lambda: True)
    monkeypatch.setattr(w, "_memory_candidate", main_window.MainWindow._memory_candidate.__get__(w))
    monkeypatch.setattr(w._file_queue, "duration_stats", lambda indices: (2, 0))
    current = [hardware.MemoryInfo(True, 8, 0.5, 16, 8)]
    monkeypatch.setattr(main_window, "get_memory_info", lambda **opts: current[0])
    calls = []

    class Engine:
        def run(self, source, config, **kwargs):
            calls.append(source)
            return sample_result

    monkeypatch.setattr(w, "_ensure_engine", Engine)
    w._on_start()
    assert w._memory_resume_timer.isActive()
    current[0] = hardware.MemoryInfo(False, ram_total_gb=16, ram_free_gb=8)
    w._check_memory_resume()
    assert w._memory_resume_timer.isActive() and w._file_queue.statuses == [FileStatus.DEFERRED]
    assert "видеокартой" in w._progress_card._status.text()
    current[0] = hardware.MemoryInfo(True, 8, 7, 16, 8)
    for _ in range(main_window._MEMORY_RESUME_SAMPLES):
        w._check_memory_resume()
    wait_for(lambda: calls and w._worker is None)
    assert calls == [path] and w._file_queue.statuses == [FileStatus.DONE]
