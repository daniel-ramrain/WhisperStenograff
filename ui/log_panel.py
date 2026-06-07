"""Live log view with a logging handler bridge.

This is now purely the (collapsible) technical log. Run status, progress and
ETA live in ui/progress_card.py instead.
"""

from __future__ import annotations

import logging

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget, QPlainTextEdit


class LogSignalBridge(QObject):
    message = Signal(str)


class QtLogHandler(logging.Handler):
    def __init__(self, bridge: LogSignalBridge):
        super().__init__()
        self._bridge = bridge
        self.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))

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
        self._log_view.setFixedHeight(150)
        layout.addWidget(self._log_view)

        self._bridge.message.connect(self.append_log)

    @property
    def log_handler(self) -> QtLogHandler:
        return QtLogHandler(self._bridge)

    def append_log(self, text: str):
        self._log_view.appendPlainText(text)
        sb = self._log_view.verticalScrollBar()
        sb.setValue(sb.maximum())

    def clear(self):
        self._log_view.clear()
