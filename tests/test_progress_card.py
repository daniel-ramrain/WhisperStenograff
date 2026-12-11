"""Reversible pause, mandatory stop and resume states of the progress card."""

import pytest
from PySide6.QtWidgets import QApplication

from ui.progress_card import ProgressCard


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication(["progress-test", "-platform", "offscreen"])


def test_pause_after_file_can_be_withdrawn_while_progress_continues(app):
    card = ProgressCard()
    pause = card._after_file_btn
    requested = []
    card.pause_after_requested.connect(requested.append)
    card.set_pause_control(True)
    assert pause.isHidden()
    card.start_run()
    card.set_pause_control(True)
    card.set_stage("transcribe", "Распознавание")
    assert not pause.isHidden()
    pause.click()
    assert pause.isChecked()
    assert requested == [True]
    card.set_stage("align", "Выравнивание")
    card.set_overall(67, 45)
    assert "Выравнивание" in card._status.text() and "пауза" in card._status.text()
    assert card._percent.text() == "67%"
    assert card._eta_label.text()
    card.set_pause_control(True, True)
    assert requested == [True]  # Reflecting scheduler state never emits another request.
    pause.click()
    assert requested == [True, False]
    assert not pause.isChecked()
    assert card._status.text() == "Выравнивание"
    card.set_pause_control(True, True)
    card.finish(paused=True)
    assert card._status.text() == "На паузе"
    assert pause.isHidden() and card._cancel_btn.isHidden()
    assert "Продолжить" in card._file_label.text()
    card.start_run()
    assert not pause.isChecked()
    assert "Продолжить" not in card._file_label.text()
    card.deleteLater()


def test_mandatory_stop_keeps_immediate_cancel_and_locks_pause(app):
    card = ProgressCard()
    card.start_run()
    card.set_pause_control(True, True)
    cancels, pauses = [], []
    card.cancel_requested.connect(lambda: cancels.append(True))
    card.pause_after_requested.connect(pauses.append)
    card.set_stopping(after_file=True)
    card.set_pause_control(True, True)
    assert card._after_file_btn.isHidden() and not card._after_file_btn.isEnabled()
    assert card._cancel_btn.isEnabled()
    card._after_file_btn.click()
    card._cancel_btn.click()
    assert pauses == [] and cancels == [True]
    card.set_stopping()
    assert not card._cancel_btn.isEnabled()
    card.finish(ok=False)
    assert card._status.text() == "Остановлено"
    card.deleteLater()


def test_wait_displays_the_batch_one_shortfall_and_updates_when_memory_returns(app):
    from ui.hardware import MemoryInfo, plan_recording

    cpu_and_gpu = MemoryInfo(True, 8.60, 2.46, 16.4, 5.2)
    config = dict(model="large-v3-turbo", device="cuda", compute_type="float16", batch_size=4,
                  auto_batch=True, diarize=True, defer_speakers_on_memory=True)
    card = ProgressCard()
    def show(memory):
        plan = plan_recording(config, memory, longest_seconds=60)
        estimate = plan.estimate, 1.7, {**plan.settings, "_memory": memory}
        card.wait_for_memory("Ожидаем память", filename="clip.wav", estimate=estimate)
    show(cpu_and_gpu)
    assert "batch 1" in card._wait_budget.text()
    assert "0,98 ГБ видеопамяти" in card._wait_budget.text()
    assert "clip.wav" in card._file_label.text()
    assert "6,14" in card._memory_summary.text()
    show(MemoryInfo(True, 8.60, 5, 16.4, 5.2))
    assert "достаточно" in card._wait_budget.text()
    card.start_run()
    assert card._wait_budget.isHidden()
    card.deleteLater()


def test_fixed_batch_wait_keeps_batch_one_as_reference_and_speakers_have_no_whisper_batch():
    from ui.hardware import MemoryInfo, assess_config, format_wait_budget

    mem = MemoryInfo(True, 8.60, 3.71, 16.4, 5.2)
    fixed = dict(model="large-v3-turbo", device="cuda", compute_type="float16", batch_size=4, diarize=False)
    rec = assess_config(fixed, mem, suggest=False)
    one = assess_config({**fixed, "batch_size": 1}, mem, suggest=False)
    text = format_wait_budget(rec, {**fixed, "_batch_one": one})
    assert "batch 4" in text and "1,52" in text
    assert "batch 1" in text and "0,98" in text and "выключено" in text
    assert "batch" not in format_wait_budget(rec, {"diarize_only": True})


def test_usage_strip_partitions_process_without_substituting_a_model_estimate(app):
    from ui.progress_card import MemoryGauge

    gauge = MemoryGauge("Видеопамять", video=True)
    gauge.set_values(8.59, 1.72, 2.80)
    assert "6,87 из 8,59" in gauge.reading.text()
    assert "Stenograff 2,80 ГБ" in gauge.legend.text()
    assert "Остальное 4,07 ГБ" in gauge.legend.text()
    assert sum(width for width, _ in gauge.bar.parts) == pytest.approx(6.87 / 8.59)
    gauge.set_values(8.59, 1.72, None)
    assert "Stenograff — нет данных" in gauge.legend.text()
    assert len(gauge.bar.parts) == 1
    gauge.set_values(8.59, 1.72, 0)
    assert "Stenograff 0,00 ГБ" in gauge.legend.text()
    gauge.set_values(8.59, None, None)
    assert gauge.bar.isHidden() and gauge.reading.text() == "Нет данных"
    gauge.deleteLater()


def test_speaker_wait_shows_actual_phase_deficit_and_future_whisper_batch_is_omitted(app):
    from ui.hardware import assess_config, MemoryInfo

    mem = MemoryInfo(True, 8.59, 2.70, 16.44, 5.3, "RTX", .86, .32)
    settings = dict(diarize_only=True, device="cuda", model="large-v3-turbo",
                    compute_type="float16", batch_size=2)
    rec = assess_config(settings, mem, suggest=False)
    card = ProgressCard()
    card.wait_for_memory("Ожидание", filename="clip.wav",
                         estimate=(rec, None, {**settings, "_memory": mem}))
    wait = card._wait_budget.text()
    assert "разметки спикеров" in wait and "0,46 ГБ видеопамяти" in wait
    assert "доступно задаче 1,84 ГБ" in wait and "нужно ≈2,30 ГБ" in wait
    assert "batch" not in card._profile.text() and "RTX" in card._profile.text()
    assert "Текст готов" in card._status.text() and card._memory_toggle.isChecked()
    card._memory_toggle.setChecked(False)
    assert card._memory_details.isHidden() and not card._memory_summary.isHidden()
    card.deleteLater()


def test_cpu_budget_stays_ram_only_while_card_shows_cached_gpu(app, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    from ui import hardware
    from ui.main_window import MainWindow

    ram = hardware.MemoryInfo(False, ram_total_gb=16.44, ram_free_gb=5.3, process_ram_gb=.86)
    sample = hardware.MemoryInfo(False, 8.59, 2.7, gpu_name="RTX", process_vram_gb=.32)
    monkeypatch.setattr(hardware, "_display_gpu_sample", lambda device: sample)
    config = dict(device="cpu", model="small", compute_type="int8", batch_size=2)
    estimate = hardware.assess_config(config, ram, suggest=False)
    card = ProgressCard()
    path = Path("clip.wav")
    cfg = SimpleNamespace(model_name="small", device="cpu", compute_type="int8",
                          batch_size=2, diarize=False, num_speakers=None, resource_phase=None)
    values = MainWindow._memory_config(cfg)
    win = SimpleNamespace(_memory_config=MainWindow._memory_config, _speaker_jobs=None,
                          _auto_speaker_active=False, _engine=None, _progress_card=card,
                          _active_index=0, _active_path=path, _file_estimates={path:(estimate,None,values)},
                          _file_queue=SimpleNamespace(duration_stats=lambda indices:(25,0)))
    MainWindow._display_memory(win, cfg, ram)
    assert not card._vram.isHidden() and "Stenograff 0,32 ГБ" in card._vram.legend.text()
    assert estimate.vram is None and "ОЗУ" in card._entry_estimate.text()
    assert ram.vram_total_gb == 0
    cfg.batch_size = 1
    MainWindow._display_memory(win, cfg, ram)
    assert card._entry_estimate.isHidden() and "batch 1" in card._profile.text()
    card.deleteLater()


def test_shared_toolbar_keeps_idle_actions_and_exposes_one_wait_action(app):
    card = ProgressCard()
    card.set_external_controls(True)
    for action in (card._after_file_btn, card._cancel_btn):
        assert not action.isHidden() and not action.isEnabled()
    card.start_run()
    card.set_pause_control(True)
    assert card._after_file_btn.isEnabled() and card._cancel_btn.isEnabled()
    card.wait_for_memory("Ожидание")
    assert card._after_file_btn.isHidden() and card._cancel_btn.isEnabled()
    assert card._cancel_btn.text() == "Приостановить автозапуск"
    card.finish()
    assert not card._after_file_btn.isHidden() and not card._cancel_btn.isEnabled()
    assert card._cancel_btn.text() == "Отменить файл"
    card.deleteLater()


def test_visible_workspace_reads_usage_before_start_and_after_completion(app, monkeypatch):
    from ui import hardware, progress_card

    calls = []
    free = [5.0]
    def read_ram(*, include_gpu):
        calls.append(include_gpu)
        return hardware.MemoryInfo(False, ram_total_gb=16.0, ram_free_gb=free[0], process_ram_gb=1.0)

    gpu = hardware.MemoryInfo(False, 8.0, 3.0, process_vram_gb=.75)
    monkeypatch.setattr(progress_card, "get_memory_info", read_ram)
    monkeypatch.setattr(hardware, "_display_gpu_sample", lambda device: gpu)
    card = ProgressCard()
    card.show()
    app.processEvents()
    assert calls == [False] and card._idle_memory_timer.isActive()
    assert not card._memory_details.isHidden() and not card._vram.isHidden()
    assert "11,00 из 16,00" in card._ram.reading.text() and "Stenograff 0,75" in card._vram.legend.text()
    assert card._entry_estimate.isHidden()
    card.start_run()
    card._idle_memory_timer.timeout.emit()
    card.wait_for_memory("Ожидание")
    card._idle_memory_timer.timeout.emit()
    assert calls == [False]
    free[0] = 9.0
    card.finish()
    assert "7,00 из 16,00" in card._ram.reading.text() and card._entry_estimate.isHidden()
    free[0] = 10.0
    card._idle_memory_timer.timeout.emit()
    assert "6,00 из 16,00" in card._ram.reading.text()
    card.hide()
    card._idle_memory_timer.timeout.emit()
    assert calls == [False, False, False] and not card._idle_memory_timer.isActive()
    card.deleteLater()
