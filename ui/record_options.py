"""Compact settings for the next processing attempt of one recording."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ui.settings_controls import WheelSafeComboBox, WheelSafeSpinBox


class RecordOptions(QWidget):
    edited = Signal(dict)
    all_requested = Signal()
    retranscribe_requested = Signal()
    versions_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self._device = WheelSafeComboBox()
        self._device.addItem("Процессор", "cpu")
        self._device.addItem("Видеокарта NVIDIA", "cuda")
        self._precision = WheelSafeComboBox()
        self._precision.addItems(["float16", "int8", "float32"])
        self._batch = WheelSafeSpinBox()
        self._batch.setRange(1, 32)
        for title, control in (("Обрабатывать на", self._device), ("Точность", self._precision),
                               ("Фрагментов за раз", self._batch)):
            column = QVBoxLayout()
            label = QLabel(title)
            label.setBuddy(control)
            control.setAccessibleName(title)
            column.addWidget(label)
            column.addWidget(control)
            row.addLayout(column, 1)
        layout.addLayout(row)
        footer = QHBoxLayout()
        hint = QLabel("Для этой записи при следующем запуске")
        hint.setObjectName("subtext")
        footer.addWidget(hint, 1)
        all_options = QPushButton("Все параметры записи…")
        all_options.clicked.connect(self.all_requested)
        footer.addWidget(all_options)
        layout.addLayout(footer)
        actions = QHBoxLayout()
        self._retranscribe = QPushButton("Распознать текст заново…")
        self._retranscribe.clicked.connect(self.retranscribe_requested)
        self._versions = QPushButton("Предыдущие версии…")
        self._versions.clicked.connect(self.versions_requested)
        actions.addWidget(self._retranscribe)
        actions.addWidget(self._versions)
        actions.addStretch()
        layout.addLayout(actions)
        self.set_result_actions(False)
        self._loading = False
        self._device.activated.connect(self._device_changed)
        self._precision.activated.connect(self._precision_changed)
        self._batch.valueChanged.connect(self._batch_changed)

    def set_result_actions(self, available: bool, *, can_rerun: bool = True):
        self._retranscribe.setVisible(available)
        self._versions.setVisible(available)
        self._retranscribe.setEnabled(can_rerun)

    def load(self, settings: dict):
        self._loading = True
        try:
            device = settings["device"]
            self._device.setCurrentIndex(self._device.findData(device))
            for value, enabled in (("int8", device == "cpu"), ("float16", device == "cuda")):
                self._precision.model().item(self._precision.findText(value)).setEnabled(enabled)
            self._precision.setCurrentText(settings["compute_type"])
            self._batch.setValue(settings["batch_size"])
        finally:
            self._loading = False

    def _device_changed(self):
        device = self._device.currentData()
        updates = {"device": device, "background_cpu": False}
        precision = self._precision.currentText()
        if device == "cpu" and precision == "float16":
            updates["compute_type"] = "int8"
        elif device == "cuda" and precision == "int8":
            updates["compute_type"] = "float16"
        self.edited.emit(updates)

    def _precision_changed(self):
        self.edited.emit({"compute_type": self._precision.currentText(), "background_cpu": False})

    def _batch_changed(self, value: int):
        if not self._loading:
            self.edited.emit({"batch_size": value})
