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
