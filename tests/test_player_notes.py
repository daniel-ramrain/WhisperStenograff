import pytest
from PySide6.QtWidgets import QApplication

from tests.test_queue_workspace import media, window
from ui import audio_player


def test_note_below_player_tracks_selected_recording_and_edits(window, tmp_path):
    if not window._audio.available:
        pytest.skip("Qt Multimedia is unavailable")
    first, second = [media(tmp_path, name) for name in ("first.mp4", "second.wav")]
    queue = window._file_queue
    queue.add_paths([first, second], animate=False)
    queue.select_file(0)
    assert not window._note_preview.isVisible()
    long_note = "<проект> " + "контекст встречи " * 200
    window._save_note(first, long_note)
    QApplication.processEvents()
    preview = window._record_detail
    assert window._note_preview.isVisibleTo(window._audio)
    layout = window._audio.layout()
    assert layout.itemAt(layout.count() - 1).widget() is window._note_preview
    assert preview.toPlainText() == long_note
    assert preview.isReadOnly() and preview.verticalScrollBar().maximum() > 0
    assert preview.height() <= 4 * preview.fontMetrics().lineSpacing() + 1
    preview.verticalScrollBar().setValue(preview.verticalScrollBar().maximum())
    window._update_record_actions()
    assert preview.verticalScrollBar().value() > 0

    queue.select_file(1)
    assert not window._note_preview.isVisible() and not preview.toPlainText()
    window._note_btn.click()
    assert window._intake._note.isVisible() and window._intake_scope == second
    window._intake._note.setText("Для портфолио")
    window._intake._note.textEdited.emit("Для портфолио")
    window._show_workspace()
    QApplication.processEvents()
    assert preview.toPlainText() == "Для портфолио" and window._note_preview.isVisible()
    assert preview.height() < 3 * preview.fontMetrics().lineSpacing()
    queue.select_file(0)
    assert preview.toPlainText() == long_note and preview.verticalScrollBar().value() == 0


@pytest.fixture
def no_playback(monkeypatch):
    monkeypatch.setattr(audio_player, "AUDIO_AVAILABLE", False)


def test_note_remains_available_when_multimedia_is_missing(no_playback, window, tmp_path):
    source = media(tmp_path, "audio.wav")
    window._file_queue.add_paths([source], animate=False)
    window._file_queue.select_file(0)
    window._save_note(source, "Проверка инструкции")
    assert not window._audio.available and window._note_preview.isVisible()
    assert window._record_detail.toPlainText() == "Проверка инструкции"
    window._save_note(source, "")
    assert not window._note_preview.isVisible()
