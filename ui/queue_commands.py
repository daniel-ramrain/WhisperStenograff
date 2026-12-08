"""Workspace commands share an explicit scope independent of the open editor."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFrame, QHBoxLayout, QLabel, QMenu,
    QPushButton, QSizePolicy, QToolButton, QVBoxLayout,
)
from ui.settings_controls import SpeakerCountField


def recordings(count):
    if count % 10 == 1 and count % 100 != 11:
        return "запись"
    if 2 <= count % 10 <= 4 and not 12 <= count % 100 <= 14:
        return "записи"
    return "записей"


class QueueCommands(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("queueCommands")
        self.setStyleSheet("""
            QFrame#queueCommands { background: #232435; border: 1px solid #3a3b50; border-radius: 6px; }
            QFrame#queueCommands QPushButton { padding: 4px 8px; }
            QPushButton#startBtn:enabled { background: #a9c7ff; color: #182136; }
            QPushButton#startBtn:enabled:hover { background: #b8d2ff; }
            QFrame#queueCommands QToolButton { border: 0; padding: 2px 6px; color: #b7c8e7; }
            QFrame#queueCommands QLabel { background: transparent; }
        """)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 5, 10, 5)
        layout.setSpacing(12)
        def column(title, stretch):
            col = QVBoxLayout()
            col.setContentsMargins(0, 0, 0, 0)
            col.setSpacing(3)
            caption = QLabel(title)
            caption.setObjectName("subtext")
            col.addWidget(caption)
            layout.addLayout(col, stretch)
            return col

        scope = column("Применить к", 2)
        self.scope = QComboBox()
        for key, label in (("open", "Открытой записи"), ("marked", "Отмеченным в списке"),
                           ("visible", "Показанным в списке"), ("all", "Всей очереди")):
            self.scope.addItem(label, key)
        self.scope.setAccessibleName("К каким записям применить команды")
        scope.addWidget(self.scope)
        self.scope_detail = QLabel()
        self.scope_detail.setObjectName("subtext")
        self.scope_detail.setTextFormat(Qt.TextFormat.PlainText)
        self.scope_detail.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        scope.addWidget(self.scope_detail)

        text = column("Для записей без текста", 3)
        self.transcribe = QPushButton("Транскрибировать")
        self.transcribe.setObjectName("startBtn")
        text.addWidget(self.transcribe)
        self.result = QToolButton()
        self.result.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.result.setAccessibleName("Результат транскрибации")
        self.result.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.result_menu = QMenu(self.result)
        self.text_only = self.result_menu.addAction("Только текст")
        self.with_speakers = self.result_menu.addAction("Текст с разделением на спикеров")
        for action in (self.text_only, self.with_speakers):
            action.setCheckable(True)
        self.result_menu.addSeparator()
        self.deferral_hint = self.result_menu.addAction("")
        self.deferral_hint.setEnabled(False)
        self.result.setMenu(self.result_menu)
        text.addWidget(self.result)

        speakers = column("Для записей с готовым текстом", 3)
        self.speakers = QPushButton("Разметить спикеров")
        speakers.addWidget(self.speakers)
        self.speaker_options = QToolButton()
        self.speaker_options.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.speaker_options.setAccessibleName("Параметры разметки спикеров")
        options = QMenu(self.speaker_options)
        self.edit_speakers = options.addAction("Изменить параметры разметки…")
        self.one_speaker = options.addAction("Назначить одного спикера без анализа")
        self.speaker_options.setMenu(options)
        speakers.addWidget(self.speaker_options)
        self.controls = column("Управление очередью", 3)


def choose_speaker_settings(parent, count, initial):
    dialog = QDialog(parent)
    dialog.setWindowTitle("Параметры разметки")
    form = QVBoxLayout(dialog)
    form.addWidget(QLabel(f"Применить к записям с готовым текстом: {count}"))
    field = SpeakerCountField(dialog)
    field.load(initial)
    form.addWidget(field)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    form.addWidget(buttons)
    settings = field.settings() if dialog.exec() == QDialog.DialogCode.Accepted else None
    dialog.deleteLater()
    return settings
