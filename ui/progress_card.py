"""Consolidated progress card: stage stepper, current file, percent, ETA, cancel."""

from __future__ import annotations

import logging

from PySide6.QtCore import Signal, Qt
from PySide6.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QProgressBar, QPushButton, QFrame,
    QSizePolicy, QToolButton, QWidget,
)

from ui.hardware import MemoryBudget, Recommendation, format_wait_budget

logger = logging.getLogger(__name__)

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
_PENDING_COLOR = "#9399ad"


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
    pause_after_requested = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("progressCard")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 6, 12, 6)
        layout.setSpacing(4)
        self.setStyleSheet("""
            QFrame#progressCard QLabel, QWidget#memoryDetails { background: transparent; }
            QFrame#progressCard QLabel#subtext { color: #b2b9cf; font-size: 12px; }
            QFrame#progressCard QPushButton { padding: 3px 8px; }
            QToolButton#memoryToggle { background: transparent; border: 0; color: #b7c2d8; }
            QProgressBar#availableBar, QProgressBar#neededBar {
                background: #36394b; border: 0; border-radius: 2px; padding: 0; }
            QProgressBar#availableBar::chunk { background: #8c9eb6; border-radius: 2px; }
            QProgressBar#neededBar::chunk { background: #94cfc0; border-radius: 2px; }
        """)

        top = QHBoxLayout()
        self._status = QLabel("Готово к работе")
        self._status.setObjectName("heading")
        self._status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        top.addWidget(self._status, stretch=1)
        self._percent = QLabel("")
        self._percent.setObjectName("heading")
        self._percent.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        top.addWidget(self._percent)
        layout.addLayout(top)

        self._bar = QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setValue(0)
        self._bar.setTextVisible(False)
        self._bar.setFixedHeight(8)
        layout.addWidget(self._bar)

        stepper = QHBoxLayout()
        stepper.setSpacing(4)
        self._stage_labels: dict[str, QLabel] = {}
        self._stage_arrows: dict[str, QLabel] = {}
        for i, (value, caption) in enumerate(_STAGES):
            lbl = QLabel(caption)
            lbl.setStyleSheet(f"color: {_PENDING_COLOR}; font-size: 11px;")
            self._stage_labels[value] = lbl
            stepper.addWidget(lbl)
            if i < len(_STAGES) - 1:
                arrow = QLabel("›")
                arrow.setStyleSheet(f"color: {_PENDING_COLOR}; font-size: 11px;")
                self._stage_arrows[value] = arrow
                stepper.addWidget(arrow)
        stepper.addStretch()
        layout.addLayout(stepper)

        bottom = QHBoxLayout()
        self._file_label = QLabel("")
        self._file_label.setObjectName("subtext")
        self._file_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._file_label.setTextFormat(Qt.TextFormat.PlainText)
        bottom.addWidget(self._file_label, stretch=1)
        self._eta_label = QLabel("")
        self._eta_label.setObjectName("subtext")
        bottom.addWidget(self._eta_label)
        self._stopping = False
        self._stage_text: str | None = None
        self._after_file_btn = QPushButton()
        self._after_file_btn.setCheckable(True)
        self._after_file_btn.clicked.connect(self._request_pause)
        self.set_pause_control(False)
        stepper.addWidget(self._after_file_btn)
        self._cancel_btn = QPushButton("Отменить файл")
        self._cancel_btn.setObjectName("cancelBtn")
        self._cancel_btn.setVisible(False)
        self._cancel_btn.clicked.connect(self.cancel_requested.emit)
        stepper.addWidget(self._cancel_btn)
        layout.addLayout(bottom)

        self._queue_summary = QLabel()
        self._queue_summary.setObjectName("subtext")
        self._queue_summary.hide()
        bottom.setSpacing(12)
        bottom.addWidget(self._queue_summary)
        self._batch_notice = QLabel()
        self._batch_notice.setObjectName("subtext")
        self._batch_notice.hide()
        layout.addWidget(self._batch_notice)
        self._wait_budget = QLabel(objectName="subtext")
        self._wait_budget.setTextFormat(Qt.TextFormat.PlainText)
        self._wait_budget.setWordWrap(True)
        self._wait_budget.hide()
        layout.addWidget(self._wait_budget)
        memory_header = QHBoxLayout()
        self._memory_toggle = QToolButton(objectName="memoryToggle")
        self._memory_toggle.setText("Память для этой записи")
        self._memory_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._memory_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self._memory_toggle.setCheckable(True)
        self._memory_toggle.setAutoRaise(True)
        self._memory_toggle.hide()
        memory_header.addWidget(self._memory_toggle)
        self._memory_summary = QLabel(objectName="subtext")
        self._memory_summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        memory_header.addWidget(self._memory_summary, 1)
        self._memory_summary.hide()
        layout.addLayout(memory_header)
        self._memory_details = QWidget(objectName="memoryDetails")
        meters = QGridLayout(self._memory_details)
        meters.setContentsMargins(4, 1, 0, 0)
        meters.setVerticalSpacing(2)
        meters.setHorizontalSpacing(8)
        meters.addWidget(QLabel("Доступно с резервом", objectName="subtext"), 0, 1, 1, 2)
        meters.addWidget(QLabel("Нужно дополнительно, оценка", objectName="subtext"), 0, 3, 1, 2)
        meters.setColumnStretch(1, 1)
        meters.setColumnStretch(3, 1)
        self._meter_rows = []
        for i, caption in enumerate(("ОЗУ", "Видеопамять"), 1):
            name = QLabel(caption)
            meters.addWidget(name, i, 0)
            row = [name]
            for col, key in ((1, "availableBar"), (3, "neededBar")):
                bar = QProgressBar(objectName=key)
                bar.setRange(0, 1000)
                bar.setFixedHeight(6)
                bar.setTextVisible(False)
                label = QLabel()
                meters.addWidget(bar, i, col)
                meters.addWidget(label, i, col + 1)
                row.extend([bar, label])
            self._meter_rows.append(row)
        self._memory_details.hide()
        layout.addWidget(self._memory_details)
        self._memory_toggle.toggled.connect(self._toggle_memory_details)

    def set_queue_summary(self, text: str):
        self._queue_summary.setText(text)
        self._queue_summary.setVisible(bool(text))

    def set_batch_notice(self, old: int, new: int):
        self._batch_notice.setText(f"Для этой записи размер пакета уменьшен с {old} до {new}")
        self._batch_notice.show()

    def set_memory(self, recommendation: Recommendation, model_size: float | None, mem, *, unknown_duration=False):
        labels = [f"Размер Whisper ≈ {self._gb(model_size)} ГБ"] if model_size is not None else []
        rows = ((recommendation.ram, mem.ram_total_gb), (recommendation.vram, mem.vram_total_gb))
        for widgets, (budget, total) in zip(self._meter_rows, rows):
            self._update_meter(widgets, budget, total)
            if budget is not None and budget.free_gb is not None and total:
                occupied = max(0, total - budget.free_gb)
                labels.append(f"{widgets[0].text()} занято {self._gb(occupied)} из {self._gb(total)} ГБ")
        summary = "   ·   ".join(labels)
        self._memory_summary.setText(summary)
        tooltip = summary + "\nУказана занятая память всей системы. Размер Whisper — оценка объёма модели в памяти."
        if unknown_duration:
            tooltip += "\nДлительность записи неизвестна. Её звуковой буфер пока не учтён в оценке."
        self._memory_summary.setToolTip(tooltip)
        self._memory_toggle.setToolTip("Сравнить доступную память и оценку дополнительной потребности.")
        self._memory_toggle.show()
        self._memory_summary.show()
        self._memory_details.setVisible(self._memory_toggle.isChecked())

    @staticmethod
    def _gb(value):
        return f"{value:.2f}".replace(".", ",")

    def _update_meter(self, widgets, budget: MemoryBudget | None, total: float):
        for widget in widgets:
            widget.setVisible(budget is not None)
        if budget is None:
            return
        scale = max(total or 0, budget.needed_gb, budget.usable_gb or 0, 0.001)
        for bar, label, value in ((widgets[1], widgets[2], budget.usable_gb),
                                  (widgets[3], widgets[4], budget.needed_gb)):
            bar.setVisible(value is not None)
            bar.setValue(round(1000 * (value or 0) / scale))
            label.setText("нет данных" if value is None else self._gb(value) + " ГБ")

    def _toggle_memory_details(self, checked: bool):
        self._memory_toggle.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)
        self._memory_details.setVisible(checked and not self._memory_toggle.isHidden())
        logger.info("Интерфейс · сведения о памяти · %s", "открыты" if checked else "свёрнуты")

    def reset(self):
        self._stage_text = None
        self._wait_budget.hide()
        self._status.setText("Готово к работе")
        self._percent.setText("")
        self._bar.setValue(0)
        self._file_label.setText("")
        self._file_label.setToolTip("")
        self._eta_label.setText("")
        self._cancel_btn.setText("Отменить файл")
        self._cancel_btn.setVisible(False)
        self._batch_notice.hide()
        self._memory_toggle.hide()
        self._memory_summary.hide()
        self._memory_details.hide()
        self.set_queue_summary("")
        self._stopping = False
        self.set_pause_control(False)
        for value in _STAGE_ORDER:
            self._set_stage_color(value, _PENDING_COLOR)

    def start_run(self, *, speaker_only: bool = False, archive_mode: bool = False):
        self.reset()
        stages = _STAGE_ORDER[-1:] if speaker_only else _STAGE_ORDER[:-1] if archive_mode else _STAGE_ORDER
        for value, label in self._stage_labels.items():
            label.setVisible(value in stages)
        for value, arrow in self._stage_arrows.items():
            arrow.setVisible(value in stages[:-1])
        self._stage_text = "Подготовка..."
        self._show_stage_text()
        self._cancel_btn.setVisible(True)
        self._cancel_btn.setEnabled(True)

    def set_pause_control(self, available: bool, requested: bool = False):
        """Show the scheduler's pause state; only a user click emits a request."""
        available = available and self._stage_text is not None and not self._stopping
        requested = requested and available
        self._after_file_btn.setChecked(requested)
        self._after_file_btn.setVisible(available)
        self._after_file_btn.setEnabled(available)
        self._after_file_btn.setText("Отменить паузу" if requested else "Пауза после текущего файла")
        self._after_file_btn.setToolTip(
            "Продолжить обработку очереди без паузы" if requested else
            "Завершить текущий файл и приостановить обработку остальных"
        )
        self._show_stage_text()

    def _request_pause(self, requested: bool):
        self.set_pause_control(True, requested)
        self.pause_after_requested.emit(requested)

    def _show_stage_text(self):
        if self._stage_text is not None and not self._stopping:
            suffix = " · затем пауза" if self._after_file_btn.isChecked() else ""
            self._status.setText(self._stage_text + suffix)

    def set_file(self, name: str, index: int, total: int):
        self._file_label.setText(f"Файл {index + 1} из {total} · {name}")
        self._file_label.setToolTip(name)

    def set_stage(self, step_value: str, label: str | None):
        if label is not None and self._stage_text is not None:
            self._stage_text = label
            self._show_stage_text()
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
        if not self._stopping:
            self._eta_label.setText(_fmt_eta(eta_seconds))

    def set_stopping(self, *, after_file: bool = False, memory: bool = False):
        self._stopping = True
        self.set_pause_control(False)
        if memory:
            self._status.setText("Мало ОЗУ · останавливаю текущий файл…")
        else:
            self._status.setText("Завершаю и сохраняю текущий файл…" if after_file else
                                 "Отмена текущего файла…")
        self._cancel_btn.setEnabled(after_file)
        self._eta_label.setText("")

    def wait_for_memory(self, reason: str, *, filename="", estimate=None):
        self._status.setText(reason)
        self._file_label.setText(f"Автопродолжение · {filename}" if filename else
                                 "Очередь продолжится автоматически после проверки.")
        self._file_label.setToolTip(filename)
        self._wait_budget.setVisible(estimate is not None)
        if estimate is not None:
            rec, size, profile = estimate
            self._wait_budget.setText(format_wait_budget(rec, profile))
            mem = profile.get("_memory")
            if mem is not None:
                self.set_memory(rec, None if profile.get("diarize_only") else size, mem)
        else:
            self._memory_toggle.hide()
            self._memory_summary.hide()
            self._memory_details.hide()
        self._cancel_btn.setText("Остановить ожидание")
        self._cancel_btn.setVisible(True)
        self._cancel_btn.setEnabled(True)

    def finish(self, ok: bool = True, *, paused: bool = False, pause_reason: str = "",
               completion_note: str = ""):
        self._wait_budget.hide()
        if paused:
            self.reset()
            self._status.setText(f"На паузе · {pause_reason}" if pause_reason else "На паузе")
            self._file_label.setText("Нажмите «Продолжить», чтобы обработать оставшиеся файлы.")
            return
        self._stage_text = None
        self._cancel_btn.setVisible(False)
        self.set_pause_control(False)
        self._stopping = False
        self._eta_label.setText("")
        self._file_label.setText("")
        self._file_label.setToolTip("")
        if ok:
            self._status.setText("Готово!")
            self._bar.setValue(100)
            self._percent.setText("100%")
            for value in _STAGE_ORDER:
                self._set_stage_color(value, _DONE_COLOR)
        else:
            self._status.setText(completion_note or "Остановлено")

    def _set_stage_color(self, value: str, color: str):
        lbl = self._stage_labels.get(value)
        if lbl:
            weight = "bold" if color == _ACTIVE_COLOR else "normal"
            lbl.setStyleSheet(f"color: {color}; font-size: 11px; font-weight: {weight};")
