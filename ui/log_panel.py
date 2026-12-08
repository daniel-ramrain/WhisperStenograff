"""Live log view with a logging handler bridge.

This is now purely the (collapsible) technical log. Run status, progress and
ETA live in ui/progress_card.py instead.
"""

from __future__ import annotations

import logging
from datetime import datetime

from PySide6.QtCore import QEvent, QObject, Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget, QPlainTextEdit


class LogSignalBridge(QObject):
    message = Signal(str)


class QtLogHandler(logging.Handler):
    def __init__(self, bridge: LogSignalBridge):
        super().__init__()
        self._bridge = bridge
        # No timestamp here: LogPanel.append_log adds a unified date+time prefix
        # to every line, including direct (non-logging) worker messages.
        self.setFormatter(logging.Formatter("%(levelname)s %(message)s"))

    def emit(self, record: logging.LogRecord):
        try:
            msg = self.format(record)
            self._bridge.message.emit(msg)
        except RuntimeError:
            pass


class LogPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._bridge = LogSignalBridge(self)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._log_view = QPlainTextEdit()
        self._log_view.setReadOnly(True)
        self._log_view.setMaximumBlockCount(5000)
        self._log_view.setMaximumHeight(88)
        layout.addWidget(self._log_view)

        self._bridge.message.connect(self.append_log)

    def showEvent(self, event):
        super().showEvent(event)
        self.window().installEventFilter(self)
        self._fit_height()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Resize and watched is self.window():
            self._fit_height()
        return super().eventFilter(watched, event)

    def _fit_height(self):
        # Leave space for the transcript on laptops; a taller window shows more lines.
        height = min(150, max(62, (self.window().height() - 510) // 3))
        self._log_view.setFixedHeight(height)

    @property
    def log_handler(self) -> QtLogHandler:
        return QtLogHandler(self._bridge)

    def append_log(self, text: str):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for line in text.split("\n"):
            stripped = line.strip()
            # Keep blank spacers and decorative separator lines clean.
            if not stripped or set(stripped) <= {"="}:
                self._log_view.appendPlainText(line)
            else:
                self._log_view.appendPlainText(f"[{ts}] {line}")
        sb = self._log_view.verticalScrollBar()
        sb.setValue(sb.maximum())

    def clear(self):
        self._log_view.clear()
