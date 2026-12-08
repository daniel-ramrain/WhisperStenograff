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
    assert not window._note_btn.isVisible()
    window._include_note.setChecked(True)
    assert window._note_btn.isVisible()
    window._note_btn.click()
    long_note = "<проект> " + "контекст встречи " * 200
    window._save_note(first, long_note)
    QApplication.processEvents()
    preview = window._record_detail
    assert window._note_preview.isVisibleTo(window._audio)
    layout = window._audio.layout()
    assert layout.itemAt(layout.count() - 1).widget() is window._note_preview
    assert preview.toPlainText() == long_note
    assert not preview.isReadOnly() and preview.verticalScrollBar().maximum() > 0
    assert preview.height() <= 80
    preview.verticalScrollBar().setValue(preview.verticalScrollBar().maximum())
    window._update_record_actions()
    assert preview.verticalScrollBar().value() > 0

    queue.select_file(1)
    assert not window._note_preview.isVisible() and not preview.toPlainText()
    window._note_btn.click()
    assert window._pages.currentWidget() == window._workspace_page
    preview.setPlainText("Для портфолио")
    window._flush_workspace_note()
    QApplication.processEvents()
    assert preview.toPlainText() == "Для портфолио" and window._note_preview.isVisible()
    window._include_note.setChecked(False)
    assert window._note_btn.isHidden() and window._note_preview.isHidden()
    queue.select_file(0)
    assert preview.toPlainText() == long_note and preview.verticalScrollBar().value() == 0


@pytest.fixture
def no_playback(monkeypatch):
    monkeypatch.setattr(audio_player, "AUDIO_AVAILABLE", False)


def test_note_remains_available_when_multimedia_is_missing(no_playback, window, tmp_path):
    source = media(tmp_path, "audio.wav")
    window._file_queue.add_paths([source], animate=False)
    window._file_queue.select_file(0)
    window._include_note.setChecked(True)
    window._note_btn.click()
    window._save_note(source, "Проверка инструкции")
    assert not window._audio.available and window._note_preview.isVisible()
    assert window._record_detail.toPlainText() == "Проверка инструкции"
    window._save_note(source, "")
    window._note_btn.click()
    assert not window._note_preview.isVisible()
