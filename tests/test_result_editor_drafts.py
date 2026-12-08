"""Regression tests for Qt edit commits while navigating the file queue."""

from dataclasses import replace
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QInputDialog

from transcribe import TranscribeResult
from ui.result_editor import ResultEditor


@pytest.fixture
def editor(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    widget = ResultEditor()
    yield widget
    widget.close()
    app.processEvents()


def test_uncommitted_text_survives_refresh_and_file_switch(editor, sample_result):
    sample_result.warnings.append("source metadata")
    edits = QSignalSpy(editor.edited)
    meeting = Path("meeting.wav")
    editor.load_result(sample_result, source_path=meeting, cell=(1, 2))
    item = editor._table.currentItem()
    editor._table.editItem(item)
    field = editor._table.indexWidget(editor._table.currentIndex())
    field.setText("Исправление")

    editor.highlight_at(4)
    editor.load_result(sample_result, source_path=meeting)
    assert field.text() == "Исправление"
    assert edits.count() == 0
    editor.flush_edit()
    assert edits.count() == 1
    assert "Есть правки" in editor._header.text()
    cell = editor.current_cell()
    draft = editor.get_edited_result()
    assert draft.segments[1].text == "Исправление"
    assert draft.warnings == ["source metadata"]
    assert draft.duration_audio == sample_result.duration_audio
    assert sample_result.segments[1].text == "How are you"

    editor.set_file_status("next.wav", "Обработка")
    assert editor._header.text() == "next.wav"
    assert editor._empty_hint.text() == "Обработка"
    editor.load_result(draft, source_path=meeting, dirty=True, cell=cell)
    assert editor.current_cell() == (1, 2)
    assert editor._table.currentItem().text() == "Исправление"
    assert "meeting.wav" in editor._header.text()
    assert edits.count() == 1


def test_only_content_changes_mark_the_editor_dirty(editor, sample_result, monkeypatch):
    edits = QSignalSpy(editor.edited)
    editor.load_result(sample_result, source_path=Path("meeting.wav"))
    editor.highlight_at(1)
    editor.highlight_at(5)
    editor._search.setText("hello")
    editor._search.clear()
    assert edits.count() == 0

    item = editor._table.item(0, 1)
    editor._table.setCurrentItem(item)
    editor._table.editItem(item)
    field = editor._table.indexWidget(editor._table.currentIndex())
    field.setText("Discard")
    QTest.keyClick(field, Qt.Key.Key_Escape)
    assert item.text() == "SPEAKER_00"
    assert edits.count() == 0

    item.setText("Anna")
    assert edits.count() == 1
    assert "Anna" in editor._speaker_colors
    assert item.foreground().color().name() == editor._speaker_colors["Anna"]
    assert editor.get_edited_result().segments[0].speaker == "Anna"
    monkeypatch.setattr(QInputDialog, "getText", lambda *args, **kwargs: ("Anna", True))
    editor._rename_speaker("SPEAKER_00")
    assert edits.count() == 2
    assert editor.get_edited_result().speakers == ["Anna", "SPEAKER_01"]
    assert editor._speaker_filter.count() == 3  # All speakers and the two names.
    editor._speaker_filter.setCurrentIndex(editor._speaker_filter.findData("Anna"))
    assert not editor._table.isRowHidden(0)
    assert editor._table.isRowHidden(1)

    editor.set_dirty(False)
    assert "Есть правки" not in editor._header.text()
    editor.load_result(TranscribeResult(), source_path=Path("silence.flac"))
    assert editor.get_edited_result().no_speech
    assert "Речь не обнаружена" in editor._header.text()
    assert edits.count() == 2


def test_same_basename_in_separate_folders_has_independent_view(editor, sample_result, tmp_path):
    a = tmp_path / "first" / "meeting.wav"
    b = tmp_path / "second" / "meeting.wav"
    editor.load_result(sample_result, source_path=a)
    editor._search.setText("hello")
    table = editor._table
    table.setCurrentCell(0, 2)
    table.editItem(table.currentItem())
    table.indexWidget(table.currentIndex()).setText("First draft")
    drafts = []
    editor.edited.connect(lambda: drafts.append(editor.get_edited_result()))

    second = replace(sample_result, segments=[replace(sample_result.segments[0], text="Second file")])
    editor.load_result(second, source_path=b)
    assert editor._search.text() == ""
    assert not table.isRowHidden(0)
    assert table.item(0, 2).text() == "Second file"
    assert "Есть правки" not in editor._header.text()
    assert len(drafts) == 1
    assert drafts[0].segments[0].text == "First draft"

    editor.load_result(drafts[0], source_path=a, dirty=True)
    assert table.item(0, 2).text() == "First draft"
    assert "Есть правки" in editor._header.text()


def test_narrow_editor_retains_every_speaker_and_can_rename_from_menu(editor, sample_result, monkeypatch):
    names = [f"Участник рабочей встречи {i}" for i in range(8)]
    segments = [replace(sample_result.segments[0], speaker=name) for name in names]
    editor.resize(340, 250)
    editor.show()
    editor.load_result(replace(sample_result, segments=segments))
    QApplication.processEvents()
    assert editor._search.isVisible() and editor._all_speakers.isVisible()
    assert sorted(action.text() for action in editor._speaker_menu.actions()) == names
    monkeypatch.setattr(QInputDialog, "getText", lambda *args, **kwargs: ("Анна", True))
    editor._speaker_menu.actions()[-1].trigger()
    assert editor.get_edited_result().segments[-1].speaker == "Анна"
    editor.set_preview(True)
    assert not editor._all_speakers.isVisible()
    editor.set_preview(False)
    assert editor._all_speakers.isVisible()
