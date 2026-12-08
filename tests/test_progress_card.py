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

    cpu_and_gpu = MemoryInfo(True, 8.60, 3.71, 16.4, 5.2)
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
    assert "4,89" in card._memory_summary.text()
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
