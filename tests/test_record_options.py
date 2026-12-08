"""Recording-specific controls in the workspace and bulk selection of a long queue."""

import json

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from ui import hardware, main_window, queue_state
from ui.file_queue import FileQueuePanel, FileStatus


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setattr(FileQueuePanel, "_find_ffprobe", staticmethod(lambda: None))
    return QApplication.instance() or QApplication([])


def test_workspace_and_error_edit_only_the_open_recording(app, tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"device": "cpu", "compute_type": "int8", "batch_size": 2}),
                      encoding="utf-8")
    monkeypatch.setattr(main_window, "CONFIG_PATH", config)
    monkeypatch.setattr(queue_state, "_STATE_PATH", tmp_path / "queue.json")
    monkeypatch.setattr(hardware, "get_memory_info",
                        lambda **opts: hardware.MemoryInfo(False, ram_total_gb=16, ram_free_gb=8))
    window = main_window.MainWindow()
    try:
        window.show()
        window._show_workspace()
        window._set_queue_panel_visible(True)
        first, second = tmp_path / "one.wav", tmp_path / "two.wav"
        for path in (first, second):
            path.touch()
        window._file_queue.add_paths([first, second])
        window._file_queue.select_file(0)
        window._params_btn.click()
        quick = window._quick_options
        assert all(w.isVisible() for w in (quick._device, quick._precision, quick._batch))
        QTest.keyClick(quick._batch, Qt.Key.Key_Up)
        assert window._effective_settings(first)["batch_size"] == 3
        assert window._effective_settings(second)["batch_size"] == 2
        assert json.loads(config.read_text(encoding="utf-8"))["batch_size"] == 2
        more = next(b for b in quick.findChildren(QPushButton) if b.text() == "Все параметры записи…")
        more.click()
        assert window._intake.isVisible() and window._intake._selected == first
        window._intake.close_requested.emit()
        if window._params_btn.isChecked():
            window._params_btn.click()
        window._on_file_error(0, "Испытательная ошибка декодирования")
        window._file_queue.select_file(1)
        window._file_queue.select_file(0)
        issue = window._issue_panel
        assert issue.isVisible() and issue._options.isVisible()
        assert issue._options._batch.value() == 3
        QTest.keyClick(issue._options._batch, Qt.Key.Key_Down)
        QTest.keyClick(issue._options._batch, Qt.Key.Key_Down)
        assert window._effective_settings(first)["batch_size"] == 1
        assert window._effective_settings(second)["batch_size"] == 2
        retried = []
        monkeypatch.setattr(window, "_retry_files", retried.append)
        issue._retry.click()
        assert retried == [[0]]
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_mark_all_and_filtered_subsets_of_200_offline_recordings(app, tmp_path):
    paths = [tmp_path / f"clip-{i:03}.mp4" for i in range(200)]
    queue = FileQueuePanel()
    try:
        # Restore paths exactly as an offline saved queue would. No media or decoders are required.
        queue.add_paths(paths, animate=False)
        failed = paths[::19]
        for index in range(0, 200, 19):
            queue.set_status(index, FileStatus.ERROR)
        queue._all_check.click()
        assert queue.checked_paths() == paths
        queue._filter.setCurrentText(FileStatus.ERROR)
        assert sum(not queue._list.item(i).isHidden() for i in range(200)) == len(failed)
        queue._all_check.click()
        assert set(queue.checked_paths()) == set(paths) - set(failed)
        queue._search.setText("057")
        queue._all_check.click()
        assert set(queue.checked_paths()) == (set(paths) - set(failed)) | {paths[57]}
        queue._search.clear()
        queue._filter.setCurrentIndex(0)
        assert queue._all_check.checkState() == Qt.CheckState.PartiallyChecked
        queue._all_check.click()
        queue._all_check.click()
        assert queue.checked_paths() == []
        assert not any(tmp_path.iterdir())
    finally:
        queue.close()
        queue.deleteLater()
        app.processEvents()
