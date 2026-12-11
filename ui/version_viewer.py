"""Read-only inspection of previous transcriptions."""

from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout,
)

from ui.app_logging import log_ui_action
from ui.exporters import format_segment_text, load_json_result
from ui.queue_state import FileFingerprint
from ui.result_versions import list_versions, version_label, versions_dir


class RecordingVersionsDialog(QDialog):
    def __init__(self, source: Path, fingerprint: FileFingerprint, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Предыдущие версии расшифровки")
        self.resize(720, 470)
        self._folder = versions_dir(source, fingerprint)
        self._paths = list_versions(source, fingerprint)
        layout = QVBoxLayout(self)
        caption = QLabel(source.name)
        caption.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(caption)
        self._versions = QComboBox()
        self._versions.setAccessibleName("Время сохранения версии")
        self._versions.addItems([version_label(path) for path in self._paths])
        self._versions.setVisible(bool(self._paths))
        layout.addWidget(self._versions)
        self._text = QPlainTextEdit()
        self._text.setReadOnly(True)
        self._text.setAccessibleName("Текст предыдущей версии")
        self._text.setPlaceholderText("Stenograff сохранит текущую расшифровку перед повторным распознаванием.")
        layout.addWidget(self._text, 1)

        footer = QHBoxLayout()
        self._copy = QPushButton("Копировать текст")
        self._copy.clicked.connect(self._copy_text)
        footer.addWidget(self._copy)
        self._open_folder = QPushButton("Открыть папку")
        self._open_folder.setEnabled(self._folder.is_dir())
        self._open_folder.clicked.connect(self._open_versions_folder)
        footer.addWidget(self._open_folder)
        footer.addStretch()
        close = QPushButton("Закрыть")
        close.setDefault(True)
        close.clicked.connect(self.accept)
        footer.addWidget(close)
        layout.addLayout(footer)
        self._versions.currentIndexChanged.connect(self._show_version)
        self._show_version(self._versions.currentIndex())
        log_ui_action("record.versions_open", count=len(self._paths))

    def _show_version(self, index: int):
        self._copy.setEnabled(False)
        self._text.clear()
        if index < 0:
            return
        try:
            result = load_json_result(self._paths[index])
            text = ("Речь не обнаружена" if result.no_speech
                    else "\n".join(format_segment_text(seg) for seg in result.segments))
        except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
            self._text.setPlainText("Не удалось прочитать эту версию. Её JSON можно открыть в папке.")
            log_ui_action("record.version_read", index=index, success=False)
            return
        self._text.setPlainText(text)
        self._copy.setEnabled(True)
        log_ui_action("record.version_read", index=index, success=True)

    def _copy_text(self):
        QApplication.clipboard().setText(self._text.toPlainText())

    def _open_versions_folder(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._folder)))
