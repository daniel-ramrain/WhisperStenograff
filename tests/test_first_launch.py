"""Exercise the desktop entry point with an empty, isolated installation state."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("restored", [False, True])
def test_launch_opens_intake_and_logs_click_locally(tmp_path, restored):
    root = Path(__file__).resolve().parents[1]
    if restored:
        config = dict(model="small", device="cpu", language="en", batch_size=3,
                      compute_type="int8", defer_speakers_on_memory=False, queue_panel_visible=True)
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        # Also exercise a saved queue whose input lives on a disconnected drive.
        queue = {"files": [{"path": str(tmp_path / "offline-recording.wav")}]}
        (tmp_path / "queue.json").write_text(json.dumps(queue), encoding="utf-8")
    script = """
import sys
from pathlib import Path
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QLabel
from ui import app_logging, main_window, queue_state, settings_dialog

state = Path(sys.argv[1])
restored = sys.argv[2] == "True"
app_logging.LOGS_DIR = state / "logs"
app_logging.APP_LOG = app_logging.LOGS_DIR / "app.log"
app_logging.CRASH_LOG = app_logging.LOGS_DIR / "crash.log"
import app
app._LOCK_PATH = state / "single.lock"
app.CONFIG_PATH = main_window.CONFIG_PATH = settings_dialog.CONFIG_PATH = state / "config.json"
queue_state._STATE_PATH = state / "queue.json"
original_show = main_window.MainWindow.show

def show(window):
    original_show(window)
    def exercise():
        if window._pages.currentWidget() is not window._intake or "torch" in sys.modules:
            QApplication.exit(3)
            return
        intake = window._intake
        titles = [label.text() for label in intake.findChildren(QLabel, "intakeTitle") if label.isVisible()]
        if "Добавить записи" not in titles or not intake._drop_label.isVisible():
            QApplication.exit(4)
            return
        if restored:
            if (intake._model.currentData() != "small" or intake._language.currentData() != "en"
                    or intake._settings()["batch_size"] != 3 or intake._defer_speakers.isChecked()
                    or "из очереди: 1" not in intake._drop_hint.text() or not window._queue_panel.isVisible()):
                QApplication.exit(5)
                return
            intake._toggle_queue.click()
            intake.close_requested.emit()
            if not window._queue_settings_btn.isVisible():
                QApplication.exit(6)
                return
            window._queue_settings_btn.click()
            if window._pages.currentWidget() is not intake or intake._settings()["batch_size"] != 3:
                QApplication.exit(7)
                return
        window._intake._toggle_queue.click()
        window.close()
    QTimer.singleShot(100, exercise)
main_window.MainWindow.show = show
app.main()
"""
    environment = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "HF_HUB_OFFLINE": "1",
                   "CUDA_VISIBLE_DEVICES": "-1", "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run([sys.executable, "-c", script, str(tmp_path), str(restored)], cwd=root,
                            timeout=30, capture_output=True, env=environment)
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    assert (tmp_path / "config.json").is_file()
    log = (tmp_path / "logs" / "app.log").read_text(encoding="utf-8")
    assert '"action":"queue.visibility"' in log
    assert '"action":"click.' in log
    assert "Приложение закрыто (код 0)" in log
