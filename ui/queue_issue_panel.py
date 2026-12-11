"""Recording detail while waiting for memory or after a failed attempt."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame, QGridLayout, QHBoxLayout, QLabel, QProgressBar, QPushButton,
    QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)

from ui.hardware import MemoryBudget, Recommendation, format_wait_budget
from ui.record_options import RecordOptions


def _gb(value: float) -> str:
    return f"{value:.2f} ГБ".replace(".", ",")


def _label(name: str = "") -> QLabel:
    label = QLabel(objectName=name)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label


class QueueIssuePanel(QWidget):
    settings_requested = Signal()
    retry_requested = Signal()
    force_requested = Signal()
    options_changed = Signal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        layout.addWidget(scroll)
        body = QWidget()
        body.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        scroll.setWidget(body)
        page = QVBoxLayout(body)
        page.setContentsMargins(18, 12, 18, 12)
        page.setSpacing(10)

        self._file = _label("issueFile")
        self._settings = _label("issueSecondary")
        self._heading = _label("issueHeading")
        self._summary = _label()
        self._reason = _label("issueSecondary")
        self._reason.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        for w in (self._file, self._settings, self._heading, self._summary, self._reason):
            page.addWidget(w)

        self._memory = QWidget()
        memory = QVBoxLayout(self._memory)
        memory.setContentsMargins(0, 6, 0, 0)
        memory.setSpacing(9)
        self._memory_title = _label("issueSection")
        memory.addWidget(self._memory_title)
        grid = QGridLayout()
        self._bars = []
        self._figures = []
        for i, caption in enumerate(("Доступно с резервом", "Нужно по оценке")):
            grid.addWidget(QLabel(caption), i, 0)
            bar = QProgressBar(objectName="issueAvailable" if i == 0 else "issueNeeded")
            bar.setTextVisible(False)
            bar.setFixedHeight(7)
            bar.setRange(0, 1000)
            grid.addWidget(bar, i, 1)
            number = QLabel()
            number.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            grid.addWidget(number, i, 2)
            self._bars.append(bar)
            self._figures.append(number)
        grid.setColumnStretch(1, 1)
        memory.addLayout(grid)
        self._breakdown = _label("issueSecondary")
        self._other_budget = _label()
        memory.addWidget(self._breakdown)
        memory.addWidget(self._other_budget)
        page.addWidget(self._memory)

        self._policy = _label("issueSecondary")
        page.addWidget(self._policy)
        self._options = RecordOptions()
        self._options.edited.connect(self.options_changed)
        self._options.all_requested.connect(self.settings_requested)
        page.addWidget(self._options)
        buttons = QHBoxLayout()
        self._configure = QPushButton("Параметры этой записи")
        self._configure.clicked.connect(self.settings_requested.emit)
        self._retry = QPushButton("Повторить эту запись")
        self._retry.clicked.connect(self.retry_requested.emit)
        self._force = QPushButton("Попробовать сейчас")
        self._force.clicked.connect(self.force_requested.emit)
        for button in (self._configure, self._retry, self._force):
            buttons.addWidget(button)
        buttons.addStretch(1)
        page.addLayout(buttons)
        self._hint = _label("issueSecondary")
        page.addWidget(self._hint)
        page.addStretch(1)
        self.setStyleSheet("""
            QLabel#issueFile { font-size: 19px; font-weight: 600; }
            QLabel#issueHeading { font-size: 17px; font-weight: 600; }
            QLabel#issueSection { font-size: 15px; font-weight: 600; }
            QLabel#issueSecondary { color: #a6adc8; }
            QProgressBar { background-color: #3c4054; border: 0; border-radius: 3px; }
            QProgressBar#issueAvailable::chunk { background: #91a0b7; border-radius: 3px; }
            QProgressBar#issueNeeded::chunk { background: #ebc68e; border-radius: 3px; }
        """)

    @staticmethod
    def _exceeds(budget: MemoryBudget) -> bool:
        return budget.usable_gb is not None and budget.needed_gb > budget.usable_gb

    def _show_budget(self, budget: MemoryBudget, *, vram: bool, model_size: float | None):
        self._memory_title.setText("Память для этой записи · " + ("видеопамять" if vram else "ОЗУ"))
        usable = budget.usable_gb
        scale = max(budget.needed_gb, usable or 0, 0.001)
        for bar, value in zip(self._bars, (usable, budget.needed_gb)):
            bar.setVisible(usable is not None)
            bar.setValue(round((value or 0) * 1000 / scale))
        self._figures[0].setText("неизвестно" if usable is None else _gb(usable))
        self._figures[1].setText("≈ " + _gb(budget.needed_gb))
        pieces = []
        if budget.free_gb is not None:
            pieces.extend([f"Свободно {_gb(budget.free_gb)}", f"резерв системы {_gb(budget.reserve_gb)}"])
        if model_size is not None:
            pieces.append(f"Размер Whisper ≈ {_gb(model_size)}")
        self._breakdown.setText("  ·  ".join(pieces))

    def set_issue(self, path: Path, reason: str, *, deferred: bool,
                  recommendation: Recommendation | None = None, model_size: float | None = None,
                  auto_batch: bool = False, waiting: bool = False, settings: dict | None = None,
                  admission_profile: dict | None = None):
        self._file.setText(Path(path).name)
        self._file.setToolTip(str(path))
        settings = settings or {}
        device = {"cpu": "Процессор", "cuda": "Видеокарта NVIDIA"}.get(settings.get("device"))
        details = [device, settings.get("model"), settings.get("compute_type")]
        if settings.get("batch_size"):
            details.append(f"batch {settings['batch_size']}")
        self._settings.setText("  ·  ".join(str(s) for s in details if s))
        self._settings.setVisible(bool(self._settings.text()))
        quick_options = not deferred and all(key in settings for key in ("device", "compute_type", "batch_size"))
        self._options.setVisible(quick_options)
        if quick_options:
            self._options.load(settings)
        self._configure.setVisible(not quick_options)
        self._reason.setText(reason)
        # A deferred preflight may carry the full diagnostic already summarised by the meters.
        self._reason.setVisible(bool(reason) and not (deferred and recommendation))
        self._heading.setToolTip(reason)
        self._heading.setStyleSheet("color: #ebc68e" if deferred else "color: #eba0ac")
        self._heading.setText("Ждёт освобождения памяти" if deferred else "Ошибка обработки")
        self._retry.setVisible(not deferred)
        self._force.setVisible(deferred)
        self._memory.setVisible(deferred and recommendation is not None)
        self._policy.setVisible(deferred)
        self._hint.setVisible(deferred)
        self._other_budget.hide()
        if not deferred:
            self._summary.setText("Проверьте причину и параметры перед повтором.")
            return

        self._summary.setText("Свежая оценка памяти пока недоступна.")
        if recommendation is not None:
            ram, gpu = recommendation.ram, recommendation.vram
            gpu_primary = gpu is not None and (self._exceeds(gpu) or not self._exceeds(ram))
            primary = gpu if gpu_primary else ram
            self._show_budget(primary, vram=gpu_primary, model_size=model_size)
            resource = "видеопамяти" if gpu_primary else "ОЗУ"
            self._heading.setText(f"Ждёт {resource}")
            if self._exceeds(primary):
                gap = primary.shortfall_gb
                self._summary.setText(f"Для запуска нужно ещё примерно {_gb(gap)} {resource}.")
            elif primary.usable_gb is None or ram.usable_gb is None:
                self._summary.setText("Свободный объём памяти уточняется.")
            elif recommendation.fits:
                self._summary.setText("По текущей оценке памяти уже достаточно.")
            else:
                self._summary.setText("Для запуска требуется дополнительная проверка устройства и длительности.")
            if admission_profile:
                self._summary.setText(format_wait_budget(recommendation, admission_profile))
            secondary = ram if gpu_primary else gpu
            if secondary is not None:
                resource = "ОЗУ" if gpu_primary else "Видеопамять"
                available = _gb(secondary.usable_gb) if secondary.usable_gb is not None else "неизвестно"
                self._other_budget.setText(f"{resource} · доступно {available} с резервом · нужно ≈ {_gb(secondary.needed_gb)}")
                self._other_budget.show()
        action = ("Stenograff автоматически проверит память перед повтором." if waiting else
                  "Продолжите очередь, чтобы Stenograff снова проверил память.")
        adapt = "включено" if auto_batch else "выключено"
        self._policy.setText(f"{action}\nУменьшение batch для этой записи {adapt}.")
        self._hint.setText("«Попробовать сейчас» один раз пропустит проверку для этой записи. Если памяти не хватит, запись можно повторить.")
