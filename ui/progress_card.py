"""Consolidated progress card: stage stepper, current file, percent, ETA, cancel."""

from __future__ import annotations

from PySide6.QtCore import Signal, Qt
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QProgressBar, QPushButton, QFrame,
)

# (step value -> short stepper caption); kept in sync with transcribe.Step.
_STAGES = [
    ("load_audio", "Загрузка"),
    ("transcribe", "Транскрибация"),
    ("align", "Выравнивание"),
    ("diarize", "Спикеры"),
]
_STAGE_ORDER = [s[0] for s in _STAGES]

_DONE_COLOR = "#a6e3a1"
_ACTIVE_COLOR = "#89b4fa"
_PENDING_COLOR = "#6c7086"


def _fmt_eta(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return ""
    seconds = int(seconds)
    if seconds < 60:
        return f"осталось ~{seconds} с"
    m, s = divmod(seconds, 60)
    if m < 60:
        return f"осталось ~{m}:{s:02d}"
    h, m = divmod(m, 60)
    return f"осталось ~{h}:{m:02d}:00"


class ProgressCard(QFrame):
    """Single source of truth for run status, replacing spinner/kitten/log status."""

    cancel_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("progressCard")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)

        top = QHBoxLayout()
        self._status = QLabel("Готово к работе")
        self._status.setObjectName("heading")
        top.addWidget(self._status, stretch=1)
        self._percent = QLabel("")
        self._percent.setObjectName("heading")
        self._percent.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        top.addWidget(self._percent)
        layout.addLayout(top)

        self._bar = QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setValue(0)
        self._bar.setFixedHeight(8)
        layout.addWidget(self._bar)

        stepper = QHBoxLayout()
        stepper.setSpacing(4)
        self._stage_labels: dict[str, QLabel] = {}
        for i, (value, caption) in enumerate(_STAGES):
            lbl = QLabel(caption)
            lbl.setStyleSheet(f"color: {_PENDING_COLOR}; font-size: 11px;")
            self._stage_labels[value] = lbl
            stepper.addWidget(lbl)
            if i < len(_STAGES) - 1:
                arrow = QLabel("›")
                arrow.setStyleSheet(f"color: {_PENDING_COLOR}; font-size: 11px;")
                stepper.addWidget(arrow)
        stepper.addStretch()
        layout.addLayout(stepper)

        bottom = QHBoxLayout()
        self._file_label = QLabel("")
        self._file_label.setObjectName("subtext")
        bottom.addWidget(self._file_label, stretch=1)
        self._eta_label = QLabel("")
        self._eta_label.setObjectName("subtext")
        bottom.addWidget(self._eta_label)
        self._cancel_btn = QPushButton("Отмена")
        self._cancel_btn.setObjectName("cancelBtn")
        self._cancel_btn.setVisible(False)
        self._cancel_btn.clicked.connect(self.cancel_requested.emit)
        bottom.addWidget(self._cancel_btn)
        layout.addLayout(bottom)

    def reset(self):
        self._status.setText("Готово к работе")
        self._percent.setText("")
        self._bar.setValue(0)
        self._file_label.setText("")
        self._eta_label.setText("")
        self._cancel_btn.setVisible(False)
        for value in _STAGE_ORDER:
            self._set_stage_color(value, _PENDING_COLOR)

    def start_run(self):
        self._cancel_btn.setVisible(True)
        self._cancel_btn.setEnabled(True)
        self._bar.setValue(0)
        self._status.setText("Подготовка...")

    def set_file(self, name: str, index: int, total: int):
        self._file_label.setText(f"Файл {index + 1} из {total} · {name}")

    def set_stage(self, step_value: str, label: str):
        self._status.setText(label)
        if step_value not in _STAGE_ORDER:
            return
        active_idx = _STAGE_ORDER.index(step_value)
        for i, value in enumerate(_STAGE_ORDER):
            if i < active_idx:
                self._set_stage_color(value, _DONE_COLOR)
            elif i == active_idx:
                self._set_stage_color(value, _ACTIVE_COLOR)
            else:
                self._set_stage_color(value, _PENDING_COLOR)

    def set_overall(self, percent: int, eta_seconds: float | None = None):
        self._bar.setValue(max(0, min(100, percent)))
        self._percent.setText(f"{max(0, min(100, percent))}%")
        self._eta_label.setText(_fmt_eta(eta_seconds))

    def set_stopping(self):
        self._status.setText("Останавливаю (после текущего шага)...")
        self._cancel_btn.setEnabled(False)
        self._eta_label.setText("")

    def finish(self, ok: bool = True):
        self._cancel_btn.setVisible(False)
        self._eta_label.setText("")
        self._file_label.setText("")
        if ok:
            self._status.setText("Готово!")
            self._bar.setValue(100)
            self._percent.setText("100%")
            for value in _STAGE_ORDER:
                self._set_stage_color(value, _DONE_COLOR)
        else:
            self._status.setText("Остановлено")

    def _set_stage_color(self, value: str, color: str):
        lbl = self._stage_labels.get(value)
        if lbl:
            weight = "bold" if color == _ACTIVE_COLOR else "normal"
            lbl.setStyleSheet(f"color: {color}; font-size: 11px; font-weight: {weight};")
