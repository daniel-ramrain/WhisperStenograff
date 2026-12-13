"""Queue interaction tests use an offscreen widget and temporary media paths."""

import pytest
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog

from ui.file_queue import FileQueuePanel, FileStatus


@pytest.fixture(scope="module")
def queue_app():
    return QApplication.instance() or QApplication(["queue-test", "-platform", "offscreen"])


@pytest.fixture
def panel(queue_app, monkeypatch):
    monkeypatch.setattr(FileQueuePanel, "_find_ffprobe", staticmethod(lambda: None))
    panel = FileQueuePanel()
    panel.resize(360, 430)
    panel.show()
    queue_app.processEvents()
    yield panel
    panel.close()
    panel.deleteLater()


def test_empty_queue_keeps_header_at_top_and_accepts_a_drop(panel, queue_app, tmp_path):
    header_top = panel._header.geometry().top()
    body_height = panel._queue_body.height()
    panel.resize(panel.width(), panel.height() + 300)
    queue_app.processEvents()
    assert panel._header.geometry().top() == header_top
    assert panel._queue_body.height() == body_height + 300
    assert panel._drop_hint.isVisible()
    assert not panel._search.isVisible()
    assert not panel._filter.isVisible()
    assert not panel._all_check.isVisible()
    assert not panel._prune_btn.isVisible()

    source = tmp_path / "added.wav"
    source.touch()
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(source))])
    center = panel._drop_hint.mapTo(panel, panel._drop_hint.rect().center())
    for event_type in (QDragEnterEvent, QDragMoveEvent, QDropEvent):
        position = QPointF(center) if event_type is QDropEvent else center
        event = event_type(position, Qt.DropAction.CopyAction, mime,
                           Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(panel, event)
        assert event.isAccepted()
    assert panel.files == [source]
    assert panel._list.isVisible()
    assert panel._search.isVisible()
    assert panel._prune_btn.isVisible()
    assert not panel._drop_hint.isVisible()


def test_no_matches_can_reset_filters_without_losing_marks(panel, tmp_path):
    source = tmp_path / "meeting.wav"
    panel.add_paths([source], animate=False)
    panel.set_checked_paths([source])
    panel._search.setText("missing")
    panel._filter.setCurrentText(FileStatus.DONE)
    assert not panel.visible_paths()
    assert panel._no_matches.isVisible()
    assert panel._search.isVisible()
    assert not panel._drop_hint.isVisible()
    assert not panel._all_check.isEnabled()

    QTest.mouseClick(panel._reset_filters_btn, Qt.MouseButton.LeftButton)
    assert not panel._search.text()
    assert panel._filter.currentIndex() == 0
    assert panel.visible_paths() == [source]
    assert panel.checked_paths() == [source]
    assert panel._list.isVisible()

    panel._search.setText("meeting")
    panel._filter.setCurrentText(FileStatus.PENDING)
    panel._remove([0])
    assert panel._drop_hint.isVisible()
    assert not panel._search.isVisible()
    assert not panel._search.text()
    assert panel._filter.currentIndex() == 0
    panel.add_paths([tmp_path / "another.wav"], animate=False)
    assert panel.visible_paths() == panel.files
    assert panel._list.isVisible()


def test_restoring_before_show_waits_for_a_real_selection(queue_app, monkeypatch, tmp_path):
    monkeypatch.setattr(FileQueuePanel, "_find_ffprobe", staticmethod(lambda: None))
    panel = FileQueuePanel()
    opened = []
    panel.file_selected.connect(opened.append)
    paths = [tmp_path / "quiet.wav", tmp_path / "conversation.wav"]
    panel.add_paths(paths, animate=False)
    panel.show()
    queue_app.processEvents()
    assert panel.selected_path is None
    assert opened == []
    rect = panel._list.visualItemRect(panel._list.item(0))
    QTest.mouseClick(panel._list.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
    assert panel.selected_path == paths[0]
    assert opened == [0]
    QTest.keyClick(panel._list, Qt.Key.Key_Down)
    assert panel.selected_path == paths[1]
    assert opened == [0, 1]
    panel.close()
    panel.deleteLater()


def test_picker_and_drop_append_only_new_media_in_input_order(panel, tmp_path, monkeypatch):
    paths = [tmp_path / name for name in ("b.WAV", "c.mp4", "z.txt", "a.mp3")]
    for path in paths:
        path.touch()
    monkeypatch.setattr(QFileDialog, "getOpenFileNames",
                        lambda *args: ([str(paths[i]) for i in (0, 2, 1, 0)], ""))
    changed = []
    panel.files_changed.connect(lambda: changed.append(panel.files))
    panel._on_add_files()
    assert panel.files == [paths[0], paths[1]]
    panel.select_file(1)
    opened = []
    panel.file_selected.connect(opened.append)

    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(paths[i])) for i in (2, 1, 3, 3)])
    panel.set_enabled(False)  # Files can be dropped on the list during a run.
    point = panel._list.visualItemRect(panel._list.item(1)).center()
    for _ in range(2):
        for event_type in (QDragEnterEvent, QDragMoveEvent, QDropEvent):
            position = QPointF(point) if event_type is QDropEvent else point
            event = event_type(position, Qt.DropAction.CopyAction, mime,
                               Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            QApplication.sendEvent(panel._list.viewport(), event)
            assert event.isAccepted()
    assert panel.files == [paths[0], paths[1], paths[3]]
    assert len(changed) == 2
    assert panel.selected_path == paths[1]
    assert opened == []


def test_scroll_follows_only_when_reading_the_end(panel, queue_app, tmp_path):
    old = [tmp_path / f"offline_{i}.wav" for i in range(30)]
    panel.add_paths(old, animate=False)
    queue_app.processEvents()
    assert panel.files == old
    assert panel._reveal.isHidden()
    assert panel._header.text() == "Файлы"
    panel.select_file(2)
    scroll = panel._list.verticalScrollBar()
    assert scroll.maximum() > 0
    scroll.setValue(scroll.maximum() // 3)
    position = scroll.value()
    new = tmp_path / "new.wav"
    new.touch()
    panel.add_paths([new, new])
    QTest.qWait(240)
    assert scroll.value() == position
    assert "Добавлено: 1" in panel._header.text()
    assert panel.selected_path == old[2]

    scroll.setValue(scroll.maximum())
    old_end = scroll.value()
    last = tmp_path / "last.MP3"
    last.touch()
    panel.add_paths([last])
    assert not panel._reveal.isHidden()
    assert scroll.value() == old_end
    QTest.qWait(240)
    assert scroll.value() == scroll.maximum() > old_end
    assert panel._reveal.isHidden()
    assert panel.selected_path == old[2]


@pytest.mark.parametrize("clear", [False, True])
def test_removal_can_be_cancelled_before_any_change(panel, tmp_path, clear):
    paths = [tmp_path / f"{i}.mp3" for i in range(4)]
    panel.add_paths(paths, animate=False)
    panel.select_file(1)
    panel._list.item(3).setSelected(True)
    opened, changed, prompts = [], [], []
    panel.file_selected.connect(opened.append)
    panel.files_changed.connect(lambda: changed.append(panel.files))

    def deny(removed):
        assert panel.files == paths
        assert panel.selected_path == paths[1]
        prompts.append(removed)
        return False

    panel.confirm_removal = deny
    remove = panel._on_clear if clear else panel._on_remove_selected
    remove()
    assert prompts == [paths if clear else [paths[1], paths[3]]]
    assert panel.files == paths
    assert panel.selected_path == paths[1]
    assert len(panel._list.selectedItems()) == 2
    assert opened == changed == []

    panel.confirm_removal = lambda removed: True
    remove()
    assert panel.selected_path is None
    assert panel.files == ([] if clear else [paths[0], paths[2]])
    assert changed == [panel.files]
    assert opened == []


def test_removing_an_earlier_row_preserves_the_current_path(panel, tmp_path):
    paths = [tmp_path / f"{i}.wav" for i in range(4)]
    panel.add_paths(paths, animate=False)
    panel.select_file(3)
    panel._list.item(3).setSelected(False)
    panel._list.item(0).setSelected(True)
    opened = []
    panel.file_selected.connect(opened.append)
    panel._on_remove_selected()
    assert panel.selected_path == paths[3]
    assert opened == []


def test_priority_button_targets_only_one_eligible_pending_file(panel, tmp_path):
    paths = [tmp_path / f"{i}.wav" for i in range(5)]
    panel.add_paths(paths, animate=False)
    panel.set_status(0, FileStatus.PROCESSING)
    panel.set_status(2, FileStatus.ERROR)
    panel.set_priority_candidates([paths[1], paths[2], paths[4]])
    requests = []
    panel.priority_requested.connect(requests.append)
    for row in (0, 1, 2, 3):
        panel.select_file(row)
        assert panel._priority_btn.isHidden()
    panel.select_file(4)
    assert panel._priority_btn.isVisible()
    panel._list.item(1).setSelected(True)
    assert panel._priority_btn.isHidden()
    panel._list.item(1).setSelected(False)
    assert panel._priority_btn.isVisible()
    panel._priority_btn.click()
    assert requests == [paths[4]]
    assert panel.files == paths
    panel.set_priority_candidates([])
    assert panel._priority_btn.isHidden()


def test_promoting_moves_existing_rows_without_reopening_or_restarting(panel, queue_app, tmp_path):
    paths = [tmp_path / f"{i}.wav" for i in range(5)]
    panel.add_paths(paths, animate=False)
    panel.set_status(0, FileStatus.PROCESSING)
    panel.set_progress(0, 0.62)
    panel.set_status(1, FileStatus.ERROR)  # Will be retried on the next ordinary run.
    panel.set_status(2, FileStatus.DONE)
    panel.set_priority_candidates([paths[1], paths[3], paths[4]])
    panel.select_file(4)
    selected_item = panel._list.currentItem()
    row_widgets = dict(zip(paths, panel._rows))
    opened, orders = [], []
    panel.file_selected.connect(opened.append)
    panel.files_changed.connect(lambda: orders.append(panel.files))
    assert panel.move_before(paths[4], paths[1])
    queue_app.processEvents()

    expected = [paths[0], paths[4], paths[1], paths[2], paths[3]]
    assert panel.files == expected
    assert panel.statuses == [FileStatus.PROCESSING, FileStatus.PENDING, FileStatus.ERROR,
                              FileStatus.DONE, FileStatus.PENDING]
    assert panel._rows[0]._bar.value() == 62
    for i, path in enumerate(expected):
        assert panel._rows[i] is panel._list.itemWidget(panel._list.item(i)) is row_widgets[path]
    assert panel._list.currentItem() is selected_item
    assert panel._list.selectedItems() == [selected_item]
    assert panel.selected_path == paths[4]
    assert opened == []
    assert orders == [expected]
    assert not panel.move_before(paths[4], paths[1])  # Already immediately before the anchor.
    assert not panel.move_before(paths[0], paths[3])  # Active file.
    assert not panel.move_before(tmp_path / "vanished.wav", paths[3])
    assert orders == [expected]
