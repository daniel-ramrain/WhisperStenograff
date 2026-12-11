"""Consolidated progress card: stage stepper, current file, percent, ETA, cancel."""

from __future__ import annotations

import logging

from PySide6.QtCore import QRectF, QTimer, Signal, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath
from PySide6.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QLabel, QProgressBar, QPushButton, QFrame,
    QSizePolicy, QToolButton, QWidget,
)

from ui.hardware import Recommendation, format_wait_budget, get_memory_info, memory_for_display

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


def _gb(value):
    return f"{value:.2f}".replace(".", ",")


class _MemoryStrip(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(7)
        self.parts = []

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()), 3, 3)
        painter.setClipPath(path)
        painter.fillRect(self.rect(), QColor("#414558"))
        start = 0.0
        for fraction, color in self.parts:
            length = fraction * self.width()
            painter.fillRect(QRectF(start, 0, length, self.height()), QColor(color))
            start += length


class MemoryGauge(QWidget):
    """System usage with the measured application share on the same scale."""
    def __init__(self, caption: str, *, video: bool = False, parent=None):
        super().__init__(parent)
        self._caption = caption
        self._system_color = "#93c3b9" if video else "#778aa9"
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        header = QHBoxLayout()
        header.addWidget(QLabel(caption, objectName="subtext"))
        self.reading = QLabel(objectName="subtext")
        self.reading.setAlignment(Qt.AlignRight)
        header.addWidget(self.reading, 1)
        layout.addLayout(header)
        self.bar = _MemoryStrip()
        layout.addWidget(self.bar)
        self.legend = QLabel(objectName="subtext")
        self.legend.setWordWrap(True)
        self.legend.setTextFormat(Qt.RichText)
        layout.addWidget(self.legend)
        self.set_values(0, None, None)

    def set_values(self, total_gb, free_gb, process_gb):
        parts = []
        key = []
        app_color, free_color = "#bfa9ed", "#71788e"
        used = total_gb - free_gb if total_gb and free_gb is not None and 0 <= free_gb <= total_gb else None
        app_detail = "— нет данных" if process_gb is None else f"{_gb(process_gb)} ГБ"
        key.append((app_color, "Stenograff " + app_detail))
        if used is not None:
            self.reading.setText(f"Занято {_gb(used)} из {_gb(total_gb)} ГБ")
            # The process and adapter are sampled independently. If the samples
            # cannot be partitioned, keep the measured process value in the legend.
            if process_gb is not None and 0 <= process_gb <= used:
                parts.append((process_gb / total_gb, app_color))
                other = used - process_gb
                key.append((self._system_color, f"Остальное {_gb(other)} ГБ"))
            else:
                other = used
                key.append((self._system_color, f"Занято {_gb(used)} ГБ"))
            parts.append((other / total_gb, self._system_color))
            key.append((free_color, f"Свободно {_gb(free_gb)} ГБ"))
        else:
            self.reading.setText("Нет данных")
        self.bar.parts = parts
        self.bar.update()
        self.bar.setVisible(used is not None)
        self.legend.setText("&nbsp;&nbsp;&nbsp;".join(f'<span style="color:{color}">●</span> {label}'
                                    for color, label in key))
        description = self.reading.text() + "; " + "; ".join(label for _, label in key)
        self.setAccessibleName(self._caption)
        self.setAccessibleDescription(description)
        self.setToolTip(description)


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
        self.active_steps = tuple(_STAGE_ORDER)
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
        self._waiting = False
        self._external_controls = False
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
        layout.insertLayout(0, bottom)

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
        self._profile = QLabel(objectName="subtext")
        self._profile.setTextFormat(Qt.PlainText)
        self._profile.hide()
        profile_row = QHBoxLayout()
        profile_row.addWidget(self._profile, 1)
        self._entry_estimate = QLabel(objectName="subtext")
        self._entry_estimate.hide()
        profile_row.addWidget(self._entry_estimate)
        layout.addLayout(profile_row)
        memory_header = QHBoxLayout()
        self._memory_toggle = QToolButton(objectName="memoryToggle")
        self._memory_toggle.setText("Память")
        self._memory_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._memory_toggle.setArrowType(Qt.ArrowType.DownArrow)
        self._memory_toggle.setCheckable(True)
        self._memory_toggle.setChecked(True)
        self._memory_toggle.setAutoRaise(True)
        self._memory_toggle.hide()
        memory_header.addWidget(self._memory_toggle)
        self._memory_summary = QLabel(objectName="subtext")
        self._memory_summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        memory_header.addWidget(self._memory_summary, 1)
        self._memory_summary.hide()
        layout.addLayout(memory_header)
        self._memory_details = QWidget(objectName="memoryDetails")
        meters = QHBoxLayout(self._memory_details)
        meters.setContentsMargins(6, 2, 0, 2)
        meters.setSpacing(16)
        self._ram = MemoryGauge("Оперативная память")
        self._vram = MemoryGauge("Видеопамять", video=True)
        meters.addWidget(self._ram, 1)
        meters.addWidget(self._vram, 1)
        self._memory_details.hide()
        memory_header.addWidget(self._memory_details, 1)
        self._memory_toggle.toggled.connect(self._toggle_memory_details)
        self._idle_memory_timer = QTimer(self, interval=3000)
        self._idle_memory_timer.timeout.connect(self._refresh_idle_memory)

    def showEvent(self, event):
        super().showEvent(event)
        self._idle_memory_timer.start()
        self._refresh_idle_memory()

    def hideEvent(self, event):
        self._idle_memory_timer.stop()
        super().hideEvent(event)

    def _refresh_idle_memory(self):
        if (not self.isVisible() or self.window().isMinimized() or self._waiting
                or self._stage_text is not None or self._stopping):
            return
        # RAM is a local OS counter. GPU data comes from the same background
        # cache used during CPU inference; an idle page never probes CUDA here.
        mem = memory_for_display(get_memory_info(include_gpu=False))
        self.set_memory(None, None, mem)

    def set_queue_summary(self, text: str):
        self._queue_summary.setText(text)
        self._queue_summary.setVisible(bool(text))

    def set_external_controls(self, enabled: bool):
        """In the shared toolbar the two idle actions keep their positions."""
        self._external_controls = enabled
        if self._stage_text is None and not self._waiting:
            self._cancel_btn.setVisible(enabled)
            self._cancel_btn.setEnabled(False)
            self.set_pause_control(False)

    def set_batch_notice(self, old: int, new: int):
        self._batch_notice.setText(f"Для этой записи размер пакета уменьшен с {old} до {new}")
        self._batch_notice.show()

    def set_memory(self, recommendation: Recommendation | None, model_size: float | None, mem, *, unknown_duration=False):
        self._ram.set_values(mem.ram_total_gb, mem.ram_free_gb, mem.process_ram_gb)
        self._vram.set_values(mem.vram_total_gb, mem.vram_free_gb, mem.process_vram_gb)
        show_gpu = bool(mem.cuda_available or mem.vram_total_gb or recommendation is None or recommendation.vram is not None)
        self._vram.setVisible(show_gpu)
        summary = "ОЗУ · " + self._ram.reading.text()
        if show_gpu:
            summary += "     Видеопамять · " + self._vram.reading.text()
        self._memory_summary.setText(summary)
        tooltip = summary
        if model_size is not None:
            tooltip += f"\nРазмер Whisper по оценке: {_gb(model_size)} ГБ."
        if unknown_duration:
            tooltip += "\nДлительность записи неизвестна. Её звуковой буфер пока не учтён в оценке."
        self._memory_toggle.setToolTip(tooltip)
        self._memory_toggle.show()
        self._memory_summary.setVisible(not self._memory_toggle.isChecked())
        self._memory_details.setVisible(self._memory_toggle.isChecked())

    def set_profile(self, config: dict, mem=None, *, admission=None):
        device = (getattr(mem, "gpu_name", "") or "Видеокарта NVIDIA") if config.get("device") == "cuda" else "Процессор (CPU)"
        if config.get("diarize_only"):
            label = f"Разметка спикеров   ·   {device}   ·   число спикеров: {config.get('num_speakers') or 'авто'}"
        elif config.get("resource_phase") == "align":
            label = f"Выравнивание таймкодов   ·   {device}"
        else:
            model = config.get("model") or config.get("model_name")
            profile = (device, model, config.get("compute_type"), f"batch {config['batch_size']}" if "batch_size" in config else None)
            label = "   ·   ".join(str(part) for part in profile if part)
        self._profile.setText(label)
        self._profile.show()
        if admission:
            gpu = admission.vram is not None
            budget = admission.vram if gpu else admission.ram
            resource = "видеопамяти" if gpu else "ОЗУ"
            self._entry_estimate.setText(f"Оценка при запуске ≈{_gb(budget.needed_gb)} ГБ {resource}")
        self._entry_estimate.setVisible(admission is not None)

    def _toggle_memory_details(self, checked: bool):
        self._memory_toggle.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)
        self._memory_details.setVisible(checked and not self._memory_toggle.isHidden())
        self._memory_summary.setVisible(not checked and not self._memory_toggle.isHidden())
        logger.info("Интерфейс · сведения о памяти · %s", "открыты" if checked else "свёрнуты")

    def reset(self):
        self._stage_text = None
        self._waiting = False
        self._wait_budget.hide()
        self._status.setText("Готово к работе")
        self._percent.setText("")
        self._bar.setValue(0)
        self._bar.show()
        self._file_label.setText("")
        self._file_label.setToolTip("")
        self._eta_label.setText("")
        self._cancel_btn.setText("Отменить файл")
        self._cancel_btn.setVisible(self._external_controls)
        self._cancel_btn.setEnabled(False)
        self._batch_notice.hide()
        self._profile.hide()
        self._entry_estimate.hide()
        self.set_queue_summary("")
        self._stopping = False
        self.set_pause_control(False)
        for value in _STAGE_ORDER:
            self._set_stage_color(value, _PENDING_COLOR)

    def start_run(self, *, speaker_only: bool = False, archive_mode: bool = False, resource_phase: str | None = None):
        self.reset()
        stages = _STAGE_ORDER[-1:] if speaker_only else _STAGE_ORDER[:-1] if archive_mode else _STAGE_ORDER
        if resource_phase == "recognize":
            stages = ["load_audio", "transcribe"]
        elif resource_phase == "align":
            stages = [step for step in stages if step != "transcribe"]
        self.active_steps = tuple(stages)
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
        self._after_file_btn.setVisible(available or self._external_controls and not self._waiting)
        self._after_file_btn.setEnabled(available)
        self._after_file_btn.setText("Отменить паузу" if requested else "Пауза после файла")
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
        self._waiting = True
        self.set_pause_control(False)
        self._bar.hide()
        self._percent.clear()
        for label in (*self._stage_labels.values(), *self._stage_arrows.values()):
            label.hide()
        self._status.setText(reason)
        self._file_label.setText(f"Автопродолжение · {filename}" if filename else
                                 "Очередь продолжится автоматически после проверки.")
        self._file_label.setToolTip(filename)
        self._wait_budget.setVisible(estimate is not None)
        if estimate is not None:
            rec, size, profile = estimate
            self._wait_budget.setText(format_wait_budget(rec, profile))
            mem = profile.get("_memory")
            self.set_profile(profile, mem)
            if profile.get("diarize_only"):
                vram_only = rec.ram.fits and rec.vram is not None and (rec.vram.shortfall_gb or 0) > 0
                self._status.setText("Текст готов. Спикеры ждут " + ("видеопамяти" if vram_only else "памяти"))
            if mem is not None:
                self.set_memory(rec, None if profile.get("diarize_only") else size, mem)
        else:
            self._memory_toggle.hide()
            self._memory_summary.hide()
            self._memory_details.hide()
        self._cancel_btn.setText("Приостановить автозапуск" if self._external_controls else "Остановить ожидание")
        self._cancel_btn.setVisible(True)
        self._cancel_btn.setEnabled(True)

    def finish(self, ok: bool = True, *, paused: bool = False, pause_reason: str = "",
               completion_note: str = ""):
        self._wait_budget.hide()
        self._entry_estimate.hide()
        if paused:
            self.reset()
            self._status.setText(f"На паузе · {pause_reason}" if pause_reason else "На паузе")
            self._file_label.setText("Нажмите «Продолжить», чтобы обработать оставшиеся файлы.")
            return
        self._stage_text = None
        self._waiting = False
        self._cancel_btn.setText("Отменить файл")
        self._cancel_btn.setVisible(self._external_controls)
        self._cancel_btn.setEnabled(False)
        self.set_pause_control(False)
        self._stopping = False
        self._eta_label.setText("")
        self._file_label.setText("")
        self._file_label.setToolTip("")
        if ok:
            self._status.setText("Готово!")
            self._bar.show()
            self._bar.setValue(100)
            self._percent.setText("100%")
            for value in _STAGE_ORDER:
                self._set_stage_color(value, _DONE_COLOR)
        else:
            self._status.setText(completion_note or "Остановлено")
        self._refresh_idle_memory()

    def _set_stage_color(self, value: str, color: str):
        lbl = self._stage_labels.get(value)
        if lbl:
            weight = "bold" if color == _ACTIVE_COLOR else "normal"
            lbl.setStyleSheet(f"color: {color}; font-size: 11px; font-weight: {weight};")
