"""Recording intake, queue defaults and local recording overrides."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QLineEdit, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy,
    QToolButton, QToolTip, QVBoxLayout, QWidget,
)

from ui import hardware
from ui.recording_metadata import recordings_dir
from ui.settings_controls import SpeakerCountField, WheelSafeComboBox, WheelSafeSpinBox
from ui.settings_dialog import DEFAULTS, MODEL_CHOICES, load_language, normalize_cpu_threads

logger = logging.getLogger(__name__)
_MODEL_NAMES = [name for name, _ in MODEL_CHOICES]
_SPEAKER_FIELDS = ("speakers", "min_speakers", "max_speakers")
_HELP = {
    "model": "Крупная модель обычно распознаёт речь точнее, но требует больше памяти. Оценка справа обновится после выбора.",
    "language": "Язык, на котором говорят в записи.",
    "device": "Процессор использует оперативную память. Для ускорения на совместимой видеокарте NVIDIA используется CUDA.",
    "compute_type": "float16 экономит память на видеокарте. int8 доступна на процессоре. float32 требует больше памяти.",
    "batch_size": "Сколько фрагментов одной записи обрабатывать одновременно. Больший пакет требует больше памяти и может ускорить распознавание. Диапазон — от 1 до 32.",
    "auto_batch": "При нехватке памяти Стенограф может уменьшить пакет для одной записи. На следующей снова проверит ваш предел. Модель останется выбранной вами.",
    "cpu_threads": "Верхняя граница числа рабочих потоков движка. Меньшее число оставляет больше процессорного времени другим приложениям.",
    "diarize": "Разметить голоса сразу, отложить до готовности текста или указать одного спикера без анализа голосов.",
    "speakers": "Можно определить число автоматически, указать точное число или задать диапазон.",
    "defer_speakers_on_memory": "Если для разметки не хватает памяти, Стенограф сохранит текст и таймкоды. Когда память освободится, он автоматически вернётся к спикерам.",
}
_FIELD_KEYS = {
    "device": ("device", "background_cpu"),
    "diarize": ("diarize", "archive_mode"),
    "speakers": _SPEAKER_FIELDS,
}


def _gb(value):
    return f"{value:.2f} ГБ".replace(".", ",") if value is not None else "неизвестно"


def _time(seconds):
    minutes, s = divmod(int(seconds), 60)
    if minutes >= 60:
        return f"{minutes // 60}:{minutes % 60:02}:{s:02}"
    return f"{minutes:02}:{s:02}"


def effective_intake_settings(defaults, overrides=None):
    """Resolve legacy CPU preference and per-recording precision exactly as shown."""
    config = {**DEFAULTS, **defaults}
    config.setdefault("auto_batch", bool(config.get("retry_smaller_batch")))
    if config.get("background_cpu"):
        config.update(device="cpu", compute_type="int8")
    config.update(overrides or {})
    if config.get("background_cpu"):
        config.update(device="cpu", compute_type="int8")
    elif config["device"] == "cpu" and config["compute_type"] == "float16":
        config["compute_type"] = "int8"
    elif config["device"] == "cuda" and config["compute_type"] == "int8":
        config["compute_type"] = "float16"
    return config


def _button(text, slot, name=None):
    button = QPushButton(text)
    if name:
        button.setObjectName(name)
    button.clicked.connect(slot)
    return button


def _caption(text, name):
    label = QLabel(text)
    label.setObjectName(name)
    label.setWordWrap(True)
    return label


class _Options(QWidget):
    """Keyboard-accessible segmented choices; optional numeric entry for batch."""

    changed = Signal(object)

    def __init__(self, values, *, custom=False):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self._group = QButtonGroup(self)
        self._buttons = {}
        self._number = None
        for value in values:
            button = QPushButton(str(value))
            button.setCheckable(True)
            button.setObjectName("intakeChoice")
            self._group.addButton(button)
            layout.addWidget(button)
            self._buttons[value] = button
            button.clicked.connect(lambda _, v=value: self.changed.emit(v))
        if custom:
            more = _button("Другое…", self._custom_value, "intakeChoice")
            more.setCheckable(True)
            self._group.addButton(more)
            self._buttons[None] = more
            layout.addWidget(more)
            self._number = WheelSafeSpinBox()
            self._number.setRange(1, 32)
            self._number.setAccessibleName("Другой размер пакета")
            self._number.setValue(5)
            self._number.setKeyboardTracking(False)
            self._number.valueChanged.connect(self.changed.emit)
            layout.addWidget(self._number)
            self._number.hide()

    def _custom_value(self):
        self._number.show()
        self._number.setFocus()
        self._number.selectAll()
        self.changed.emit(self._number.value())

    def load(self, value):
        listed = value in self._buttons
        chosen = self._buttons.get(value) if listed else self._buttons.get(None)
        if chosen:
            chosen.setChecked(True)
        if self._number:
            self._number.setVisible(not listed)
            if not listed:
                self._number.setValue(value)
            elif self._number.value() <= 4:
                self._number.setValue(5)

    def allow(self, value, enabled):
        self._buttons[value].setEnabled(enabled)


class _ProbeSignals(QObject):
    ready = Signal(object, bool)


class _MemoryProbe(QRunnable):
    def __init__(self, gpu):
        super().__init__()
        self.gpu = gpu
        self.signals = _ProbeSignals()

    def run(self):
        try:
            memory = hardware.get_memory_info(include_gpu=self.gpu)
        except Exception:
            logger.exception("Не удалось измерить свободную память")
            memory = hardware.MemoryInfo(False)
        self.signals.ready.emit(memory, self.gpu)


class IntakePage(QWidget):
    close_requested = Signal()
    files_requested = Signal()
    files_dropped = Signal(list)
    toggle_queue_requested = Signal()
    scope_requested = Signal(object)
    start_requested = Signal(object, bool)
    settings_changed = Signal(object, dict)
    note_changed = Signal(object, str)
    token_requested = Signal()
    note_location_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("intakePage")
        self.setAcceptDrops(True)
        self._paths = []
        self._defaults = dict(DEFAULTS)
        self._overrides = {}
        self._selected = None
        self._durations = {}
        self._queue_visible = False
        self._running = False
        self._restored_count = 0
        self._text_ready = False
        self._speakers_pending = False
        self._recognition_pending = False
        self._loading = False
        self._fields = {}
        self._reset_buttons = {}
        self._source_labels = {}
        self._scope_signature = None
        self._memory = None
        self._gpu_probed = False
        self._probe = None
        self._suggested_model = None
        self._pending_note = None
        self._note_drafts = {}
        self._saving_note = None
        self._note_timer = QTimer(self, singleShot=True, interval=350)
        self._note_timer.timeout.connect(self.flush_note)
        self._probe_timer = QTimer(self, interval=10000)
        self._probe_timer.timeout.connect(self.refresh_memory)
        self._build()
        self._escape = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self._escape.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._escape.activated.connect(self._close)
        self.set_context([], DEFAULTS)

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        nav = QHBoxLayout()
        self._heading = _caption("Подготовка к запуску", "intakeTitle")
        nav.addWidget(self._heading)
        self._toggle_queue = _button("Показать очередь", self.toggle_queue_requested.emit)
        nav.addWidget(self._toggle_queue)
        nav.addStretch()
        nav.addWidget(_button("Закрыть  ·  Esc", self._close))
        root.addLayout(nav)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        root.addWidget(self._scroll, 1)
        body = QWidget()
        body.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._scroll.setWidget(body)
        flow = QVBoxLayout(body)
        flow.setContentsMargins(6, 8, 6, 8)
        flow.setSpacing(14)

        self._band = QFrame(objectName="intakeBand")
        band_layout = QVBoxLayout(self._band)
        drop = QHBoxLayout()
        self._drop_label = _caption("", "intakeBandTitle")
        drop.addWidget(self._drop_label, 1)
        self._browse = _button("Выбрать файлы", self.files_requested.emit)
        drop.addWidget(self._browse)
        band_layout.addLayout(drop)
        self._drop_hint = _caption("Один файл, несколько записей или вся подборка сразу", "intakeMuted")
        band_layout.addWidget(self._drop_hint)
        self._chips_panel = QWidget()
        self._chips = QHBoxLayout(self._chips_panel)
        self._chips.setContentsMargins(0, 0, 0, 0)
        band_layout.addWidget(self._chips_panel)
        flow.addWidget(self._band)

        self._columns = QGridLayout()
        self._columns.setContentsMargins(0, 0, 0, 0)
        self._columns.setHorizontalSpacing(16)
        flow.addLayout(self._columns)
        self._form = QWidget()
        self._form.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        form = QVBoxLayout(self._form)
        form.setContentsMargins(3, 0, 3, 0)
        title_row = QHBoxLayout()
        self._title = _caption("", "intakeSubtitle")
        title_row.addWidget(self._title, 1)
        self._reset = _button("Вернуть параметры очереди", self._reset_all, "intakeLink")
        title_row.addWidget(self._reset)
        form.addLayout(title_row)
        self._scope_label = _caption("", "intakeMuted")
        form.addWidget(self._scope_label)
        self._grid = QGridLayout()
        self._grid.setContentsMargins(0, 4, 0, 4)
        self._grid.setVerticalSpacing(9)
        self._grid.setHorizontalSpacing(12)
        form.addLayout(self._grid)
        self._model = self._combo("model", [(name,name) for name in _MODEL_NAMES])
        self._language = self._combo("language", [])
        self._device = self._combo("device", [("Видеокарта NVIDIA · CUDA","cuda"),("Процессор (CPU)","cpu")])
        self._precision = _Options(["float16", "int8", "float32"])
        self._precision.changed.connect(lambda value: self._edit("compute_type", value))
        self._batch = _Options([1, 2, 3, 4], custom=True)
        self._batch.changed.connect(lambda value: self._edit("batch_size", value))
        self._auto = QCheckBox("Уменьшать batch")
        self._auto.clicked.connect(lambda value: self._edit("auto_batch", value))
        self._threads = WheelSafeSpinBox()
        self._threads.setRange(1, os.cpu_count() or 1)
        self._threads.setKeyboardTracking(False)
        self._threads.valueChanged.connect(lambda value: self._edit("cpu_threads", value))
        self._diarization = self._combo("diarize", [
            ("Сразу после распознавания","now"),("Отложить разметку","later"),
            ("Один спикер","one"),("Без разметки","off")])
        self._speakers = SpeakerCountField()
        self._speakers.findChild(QLabel).hide()
        self._speakers.changed.connect(self._speaker_edit)
        self._field("model", "Модель", self._model, 0, 0)
        self._field("language", "Язык речи", self._language, 0, 1)
        self._field("device", "Обрабатывать на", self._device, 1, 0)
        self._field("compute_type", "Точность вычислений", self._precision, 1, 1)
        self._field("batch_size", "Фрагментов за раз (batch)", self._batch, 2, 0)
        self._field("auto_batch", "При нехватке памяти", self._auto, 2, 1)
        self._field("cpu_threads", "Лимит потоков CPU", self._threads, 3, 0)
        self._field("diarize", "Разметка спикеров", self._diarization, 4, 0)
        self._field("speakers", "Количество спикеров", self._speakers, 4, 1)
        self._defer_speakers = QCheckBox("Если памяти мало — разметить спикеров позже")
        self._defer_speakers.clicked.connect(lambda value: self._edit("defer_speakers_on_memory", value))
        self._field("defer_speakers_on_memory", "Порядок обработки", self._defer_speakers,
                    5, 0, span=2)
        self._grid.setColumnStretch(0, 1)
        self._grid.setColumnStretch(1, 1)
        token_row = QHBoxLayout()
        self._token_status = _caption("", "intakeMuted")
        token_row.addWidget(self._token_status, 1)
        self._token_btn = _button("Изменить токен…", self.token_requested.emit, "intakeLink")
        token_row.addWidget(self._token_btn)
        form.addLayout(token_row)
        form.addStretch(1)

        self._card = QFrame(objectName="intakeCard")
        self._card.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        panel = QVBoxLayout(self._card)
        panel.setContentsMargins(18, 15, 18, 15)
        panel.setSpacing(9)
        self._card_title = _caption("", "intakeSubtitle")
        self._card_context = _caption("", "intakeMuted")
        self._kind = QLabel()
        self._budget = _caption("", "intakeNumber")
        self._bar = QProgressBar()
        self._bar.setObjectName("intakeBudget")
        self._bar.setTextVisible(False)
        self._bar.setRange(0, 1000)
        self._bar.setFixedHeight(7)
        self._breakdown = _caption("", "intakeMuted")
        self._breakdown.setTextFormat(Qt.TextFormat.RichText)
        self._breakdown.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._advice = _caption("", "intakeAdvice")
        self._suggest = _button("", self._use_model, "intakeLink")
        for w in (self._card_title, self._card_context, self._kind, self._budget, self._bar,
                  self._breakdown, self._advice, self._suggest):
            panel.addWidget(w)
        panel.addStretch(1)
        self._stacked = None
        self._layout_columns(False)

        self._note_panel = QWidget()
        notes = QVBoxLayout(self._note_panel)
        notes.setContentsMargins(0, 0, 0, 0)
        header = QHBoxLayout()
        header.addWidget(_caption("Примечание к записи", "intakeSubtitle"), 1)
        header.addWidget(_button("Где хранится?", self._note_help, "intakeLink"))
        notes.addLayout(header)
        self._note = QLineEdit()
        self._note.setPlaceholderText("Например, зачем вы сохранили эту запись")
        self._note.setAccessibleName("Примечание к записи")
        self._note.textEdited.connect(self._note_edited)
        self._note.editingFinished.connect(self.flush_note)
        notes.addWidget(self._note)
        flow.addWidget(self._note_panel)
        flow.addStretch(1)
        actions = QHBoxLayout()
        self._save_status = _caption("", "intakeMuted")
        actions.addWidget(self._save_status, 1)
        self._retry_note = _button("Повторить сохранение", self.retry_notes)
        self._retry_note.hide()
        actions.addWidget(self._retry_note)
        self._try = _button("Попробовать сейчас", lambda: self._start(self._selected, True))
        self._start_one = _button("Запустить эту запись", lambda: self._start(self._selected, False))
        self._start_all = _button("", lambda: self._start(None, False), "startBtn")
        for w in (self._try, self._start_one, self._start_all):
            actions.addWidget(w)
        root.addLayout(actions)
        self.setStyleSheet("""
          QFrame#intakeBand { background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
             stop:0 #313e5a, stop:1 #242b40); border: 1px solid #53617f; border-radius: 6px; }
          QFrame#intakeCard { background-color: #242737; border: 1px solid #45475a; border-radius: 6px; }
          QFrame#intakeCard QLabel, QFrame#intakeBand QLabel, QFrame#intakeBand QWidget#chips { background: transparent; }
          QLabel#intakeTitle { font-size: 21px; font-weight: 600; }
          QLabel#intakeSubtitle, QLabel#intakeBandTitle { font-size: 16px; font-weight: 600; }
          QLabel#intakeNumber { font-size: 24px; font-weight: 600; }
          QLabel#intakeMuted { color: #a6adc8; }
          QPushButton#intakeLink { background: transparent; color: #89b4fa; padding: 3px; }
          QToolButton#intakeHelp { border: 1px solid #767b94; border-radius: 8px; color: #cdd6f4; }
          QPushButton#intakeChoice { padding: 5px 6px; background: #313244; border: 1px solid #45475a; }
          QPushButton#intakeChoice:checked { background: #394969; border: 1px solid #89b4fa; }
          QPushButton#intakeChoice:disabled { color: #777a90; }
          QProgressBar#intakeBudget { background: #414759; border: 0; border-radius: 3px; }
          QProgressBar#intakeBudget::chunk { background: #89b4fa; border-radius: 3px; }
        """)
        self._chips_panel.setObjectName("chips")

    def _combo(self, key, choices):
        combo = WheelSafeComboBox()
        combo.setSizeAdjustPolicy(combo.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(5)
        for caption, value in choices:
            combo.addItem(caption, value)
        combo.currentIndexChanged.connect(lambda _: self._edit(key, combo.currentData()))
        return combo

    def _field(self, key, title, editor, row, column, *, span=1):
        field = QWidget()
        form = QVBoxLayout(field)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(3)
        line = QHBoxLayout()
        line.setSpacing(5)
        label = QLabel(title)
        label.setBuddy(editor)
        editor.setAccessibleName(title)
        line.addWidget(label)
        help_button = QToolButton(objectName="intakeHelp")
        help_button.setFixedSize(17, 17)
        help_button.setText("?")
        help_button.setAccessibleName(f"Что означает «{title}»")
        help_button.setToolTip(_HELP[key])
        help_button.clicked.connect(lambda: self._help(key, help_button))
        line.addWidget(help_button)
        line.addStretch()
        source = _caption("Из очереди", "intakeSource")
        source.setStyleSheet("color: #a6adc8; font-size: 11px")
        line.addWidget(source)
        reset = _button("Сбросить", lambda: self._inherit(key), "intakeLink")
        reset.setToolTip("Использовать значение очереди")
        reset.setAccessibleName(f"Использовать значение очереди: {title}")
        line.addWidget(reset)
        form.addLayout(line)
        form.addWidget(editor)
        self._grid.addWidget(field, row, column, 1, span)
        self._fields[key] = field
        self._reset_buttons[key] = reset
        self._source_labels[key] = source

    def _help(self, key, button):
        logger.info("Интерфейс · подсказка параметра %s", key)
        QToolTip.showText(button.mapToGlobal(button.rect().bottomLeft()), _HELP[key], button)

    def _note_help(self):
        dialog = QMessageBox(self)
        dialog.setWindowTitle("Примечание к записи")
        dialog.setText("Примечание сохраняется автоматически в каталоге проекта.")
        dialog.setInformativeText(f"{recordings_dir()}\n\nЧтобы перенести комментарий вместе с расшифровкой, включите примечание при экспорте в JSON, TXT или DOCX.")
        folder = dialog.addButton("Открыть папку", QMessageBox.ButtonRole.ActionRole)
        dialog.addButton(QMessageBox.StandardButton.Close)
        logger.info("Интерфейс · сведения о хранении примечания")
        dialog.exec()
        if dialog.clickedButton() is folder:
            self.note_location_requested.emit()

    def _close(self):
        self.flush_note()
        self.close_requested.emit()

    def _start(self, path, force):
        self.flush_note()
        self.start_requested.emit(path, force)

    def _layout_columns(self, stacked):
        if self._stacked == stacked:
            return
        self._stacked = stacked
        self._columns.addWidget(self._form, 0, 0)
        self._columns.addWidget(self._card, int(stacked), int(not stacked))
        self._columns.setColumnStretch(0, 3)
        self._columns.setColumnStretch(1, 0 if stacked else 2)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._layout_columns(event.size().width() < 790)

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh_memory()
        self._probe_timer.start()

    def hideEvent(self, event):
        self._probe_timer.stop()
        self.flush_note()
        super().hideEvent(event)

    def dragEnterEvent(self, event):
        if any(url.isLocalFile() for url in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        if paths:
            self.files_dropped.emit(paths)
            event.acceptProposedAction()

    def set_context(self, paths, defaults, *, selected=None, overrides=None, note="",
                    durations=None, queue_visible=False, running=False, restored_count=0,
                    text_ready=False, speakers_pending=False, recognition_pending=False):
        changed_scope = self._selected != selected
        if changed_scope:
            self.flush_note()
        self._selected = selected
        self._paths = list(paths)
        self._defaults = effective_intake_settings(defaults)
        self._overrides = dict(overrides or {}) if selected is not None else {}
        self._durations = durations or {}
        self._queue_visible = queue_visible
        self._running = running
        self._restored_count = restored_count
        self._recognition_pending = selected is not None and recognition_pending
        self._text_ready = selected is not None and text_ready and not self._recognition_pending
        self._speakers_pending = self._text_ready and speakers_pending
        displayed_note = self._note_drafts.get(selected, note or "")
        if self._note.text() != displayed_note:
            self._note.setText(displayed_note)
        if changed_scope:
            self._save_status.clear()
            self._restore_note_status()
        self._render()

    def _settings(self):
        return effective_intake_settings(self._defaults, self._overrides)

    def _render(self):
        self._loading = True
        try:
            cfg = self._settings()
            file_view = self._selected is not None
            cpu = cfg["device"] == "cpu"
            load_language(self._language, cfg["language"])
            for combo, value in [(self._model,cfg["model"]), (self._device,cfg["device"])]:
                index = combo.findData(value)
                if index == -1 and value:
                    combo.addItem(str(value), value)
                    index = combo.count()-1
                combo.setCurrentIndex(index)
            self._precision.allow("float16", not cpu)
            self._precision.allow("int8", cpu)
            self._precision.load(cfg["compute_type"])
            self._batch.load(cfg["batch_size"])
            self._auto.setChecked(bool(cfg.get("auto_batch")))
            self._threads.setValue(normalize_cpu_threads(cfg.get("cpu_threads")))
            self._fields["cpu_threads"].setVisible(cpu)
            mode = "later" if cfg["archive_mode"] else "off" if not cfg["diarize"] else "one" if cfg["speakers"] == 1 else "now"
            self._diarization.setCurrentIndex(self._diarization.findData(mode))
            self._speakers.load(cfg)
            self._fields["speakers"].setEnabled(mode not in ("one", "off"))
            self._defer_speakers.setChecked(cfg["defer_speakers_on_memory"])
            self._fields["defer_speakers_on_memory"].setVisible(mode == "now")
            self._token_status.setText("Токен Hugging Face подключён" if cfg.get("hf_token") else "Токен Hugging Face ещё не указан")
            self._token_btn.setVisible(mode not in ("one", "off"))
            self._token_status.setVisible(mode not in ("one", "off"))
            self._toggle_queue.setText("Скрыть очередь" if self._queue_visible else "Показать очередь")
            self._title.setText(self._selected.name if file_view else "Общие параметры очереди")
            scope_hint = ("Индивидуальные параметры · «Сбросить» вернёт значение очереди" if file_view
                          else "Применяются ко всем записям без индивидуальных настроек")
            if self._running:
                scope_hint += " · Изменения действуют при следующем запуске записи"
            self._scope_label.setText(scope_hint)
            self._reset.setVisible(file_view and bool(self._overrides))
            for key, btn in self._reset_buttons.items():
                overridden = any(k in self._overrides for k in _FIELD_KEYS.get(key, (key,)))
                btn.setVisible(file_view and overridden)
                self._source_labels[key].setVisible(file_view and not overridden)
            self._note_panel.setVisible(file_view)
            self._start_one.setVisible(file_view)
            self._start_one.setEnabled(not self._running or self._text_ready and not self._speakers_pending)
            self._start_all.setEnabled(bool(self._paths) and not self._running)
            self._start_all.setText(f"Запустить всю очередь ({len(self._paths)})" if self._paths else "Запустить очередь")
            self._update_chips()
        finally:
            self._loading = False
        self._update_estimate()
        if self.isVisible() and self._settings()["device"] == "cuda" and not self._gpu_probed:
            self.refresh_memory()

    def _update_chips(self):
        count = len(self._paths)
        self._band.setMinimumHeight(98)
        self._browse.setText("Добавить ещё" if count else "Выбрать файлы")
        self._drop_label.setText("Перетащите сюда аудио или видео")
        if self._restored_count:
            self._drop_hint.setText(f"Восстановлено записей из очереди: {self._restored_count}. Загружены ваши сохранённые параметры.")
        elif count:
            self._drop_hint.setText(f"Записей в очереди: {count}. Выберите запись для индивидуальной настройки.")
        else:
            self._drop_hint.setText("Один файл, несколько записей или вся подборка сразу")
        self._chips_panel.setVisible(bool(count) and not self._queue_visible)
        visible = self._paths[:3]
        if self._selected and self._selected not in visible:
            visible = [*visible[:2], self._selected]
        signature = (count, tuple((p, self._durations.get(p)) for p in visible), self._selected, self._queue_visible)
        if self._scope_signature == signature:
            return
        self._scope_signature = signature
        while self._chips.count():
            item = self._chips.takeAt(0)
            if item.widget():
                item.widget().hide()
                item.widget().deleteLater()
        if self._queue_visible or not count:
            return
        for path in [None, *visible]:
            label = path.name if path else "Вся очередь"
            if path and self._durations.get(path):
                label += f" · {_time(self._durations[path])}"
            chip = _button(label, lambda _, p=path: self._choose_scope(p), "intakeChoice")
            chip.setToolTip(str(path) if path else "Общие параметры для очереди")
            chip.setCheckable(True)
            chip.setChecked(path == self._selected)
            chip.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            self._chips.addWidget(chip, 2 if path else 1)
        if count > len(visible):
            self._chips.addWidget(_button(f"Ещё {count-len(visible)}…", self.toggle_queue_requested.emit))

    def _choose_scope(self, path):
        self.flush_note()
        self.scope_requested.emit(path)

    def set_durations(self, durations):
        self._durations = durations
        self._update_chips()
        self._update_estimate()

    def _edit(self, key, value):
        if self._loading:
            return
        changes = {key:value}
        cfg = self._settings()
        if key == "device":
            changes["background_cpu"] = False
            if value == "cpu" and cfg["compute_type"] == "float16":
                changes["compute_type"] = "int8"
            if value == "cuda" and cfg["compute_type"] == "int8":
                changes["compute_type"] = "float16"
        elif key == "compute_type" and cfg.get("background_cpu") and value != "int8":
            changes["background_cpu"] = False
        elif key == "diarize":
            changes = {"diarize": value != "off", "archive_mode": value == "later"}
            if value == "one":
                changes.update(speakers=1, min_speakers=None, max_speakers=None)
            elif cfg["speakers"] == 1:
                changes.update(speakers=0,min_speakers=None,max_speakers=None)
        self._apply(changes)

    def _speaker_edit(self):
        if not self._loading:
            self._apply(self._speakers.settings())

    def _apply(self, changes):
        logger.info("Интерфейс · параметры %s · %s", "записи" if self._selected else "очереди", changes)
        if self._selected is None:
            self._defaults.update(changes)
            payload = changes
        else:
            remaining = dict(changes)
            # A speaker-count mode is one choice, even though its on-disk
            # representation spans three keys. Keep an explicit range from
            # accidentally inheriting a later change to the queue's exact count.
            if "speakers" in remaining:
                counts = {key: remaining.pop(key) for key in _SPEAKER_FIELDS}
                if all(value == self._defaults.get(key) for key, value in counts.items()):
                    for key in counts:
                        self._overrides.pop(key, None)
                else:
                    self._overrides.update(counts)
            for key, value in remaining.items():
                if value == self._defaults.get(key):
                    self._overrides.pop(key, None)
                else:
                    self._overrides[key] = value
            payload = dict(self._overrides)
        self._render()
        self.settings_changed.emit(self._selected, payload)

    def _inherit(self, key):
        keys = _FIELD_KEYS.get(key,(key,))
        self._apply({k:self._defaults.get(k) for k in keys})

    def _reset_all(self):
        self._overrides.clear()
        self._render()
        logger.info("Интерфейс · восстановлены параметры очереди для записи")
        self.settings_changed.emit(self._selected,{})

    def _note_edited(self, text):
        if self._selected is not None:
            self._pending_note = (self._selected,text)
            self._note_drafts[self._selected] = text
            self._save_status.setText("Сохраняем примечание…")
            self._note_timer.start()

    def focus_note(self):
        if self._selected is not None:
            self._scroll.ensureWidgetVisible(self._note)
            self._note.setFocus(Qt.FocusReason.OtherFocusReason)

    def flush_note(self):
        self._note_timer.stop()
        pending, self._pending_note = self._pending_note, None
        if pending:
            self._write_note(*pending)

    def _write_note(self, path, text):
        self._saving_note = path
        try:
            self.note_changed.emit(path, text)
        finally:
            self._saving_note = None

    def retry_notes(self):
        """Try all outstanding drafts before closing; keep failures for another try."""
        self._note_timer.stop()
        self._pending_note = None
        for path, text in list(self._note_drafts.items()):
            self._write_note(path, text)
        return not self._note_drafts

    def _restore_note_status(self):
        failed = bool(self._note_drafts) and self._pending_note is None
        self._retry_note.setVisible(failed)
        if failed:
            self._save_status.setText("Примечание пока не сохранено на диск")

    def set_saved(self, ok):
        if ok and self._saving_note is not None:
            self._note_drafts.pop(self._saving_note, None)
        self._save_status.setText("Сохранено в каталоге Стенографа" if ok else "Не удалось сохранить изменения. Подробности в журнале.")
        self._restore_note_status()

    def refresh_memory(self):
        settings = self._settings()
        if self._probe is not None or (self._speakers_pending and settings["speakers"] == 1):
            return
        self._probe = _MemoryProbe(settings["device"] == "cuda")
        self._probe.signals.ready.connect(self._memory_ready, Qt.ConnectionType.QueuedConnection)
        QThreadPool.globalInstance().start(self._probe)

    def _memory_ready(self, memory, gpu):
        self._probe = None
        self._gpu_probed = gpu
        self._memory = memory
        self._update_estimate()
        if self.isVisible() and self._settings()["device"] == "cuda" and not gpu:
            self.refresh_memory()

    def _update_estimate(self):
        cfg = self._settings()
        one_speaker = self._speakers_pending and cfg["speakers"] == 1
        for field in (self._kind, self._breakdown, self._advice):
            field.setVisible(not one_speaker)
        if one_speaker:
            self._card_title.setText("Разметка спикеров")
            self._card_context.setText("Текст и таймкоды уже сохранены")
            self._budget.setText("Один спикер · модели не загружаются")
            self._suggested_model = None
            for control in (self._bar, self._suggest, self._try):
                control.hide()
            self._start_one.setText("Продолжить разметку")
            return
        cuda = cfg["device"] == "cuda"
        cfg["diarize"] = cfg["diarize"] and not cfg["archive_mode"]
        cfg["num_speakers"] = cfg["speakers"] or None
        cfg["diarize_only"] = self._speakers_pending
        paths = [self._selected] if self._selected else self._paths
        durations = [self._durations.get(p) or 0 for p in paths]
        duration = max(durations, default=0.0)
        unknown = durations.count(0)
        memory = self._memory if self._memory is not None else hardware.MemoryInfo(False)
        requested = hardware.assess_config(cfg, memory, longest_seconds=duration, unknown_files=unknown, suggest=False)
        profile = cfg
        rec = requested
        if paths and not unknown and not requested.fits:
            plan = hardware.plan_recording(cfg, memory, longest_seconds=duration)
            profile = plan.settings
            rec = plan.estimate
        adjusted = profile["batch_size"] != cfg["batch_size"] or profile.get("speakers_deferred", False)
        main = rec.vram if cuda else rec.ram
        self._card_title.setText("Память для разметки спикеров" if self._speakers_pending else
                                 "Оценка для этой записи" if self._selected else "Оценка памяти")
        context = ("Текст и таймкоды уже сохранены" if self._speakers_pending else
                   "При повторном распознавании" if self._text_ready or self._recognition_pending else
                   "Первый запуск с этими параметрами")
        if duration:
            context += f" · {'длительность' if self._selected else 'самая длинная запись'} {_time(duration)}"
        if adjusted:
            context += f"\nДля старта · batch {profile['batch_size']}"
            if profile.get("speakers_deferred"):
                context += " · спикеры автоматически позже"
        self._card_context.setText(context)
        self._kind.setText("Видеопамять" if cuda else "Оперативная память")
        self._budget.setText(f"≈ {_gb(main.needed_gb)}" + (" + аудио" if not cuda and (not paths or unknown) else ""))
        usable = main.usable_gb
        self._bar.setVisible(usable is not None)
        self._bar.setValue(min(1000,round(main.needed_gb / max(0.001,usable or 0) * 1000)))
        total = memory.vram_total_gb if cuda else memory.ram_total_gb
        rows = [
            ("Свободно сейчас", _gb(main.free_gb)),
            ("Резерв для системы", _gb(main.reserve_gb) if total else "уточняется"),
            ("Доступно с резервом", _gb(usable)),
        ]
        if not self._speakers_pending:
            rows.append(("Размер Whisper", f"≈ {_gb(hardware.whisper_size_gb(cfg['model'], cfg['compute_type']))}"))
        if adjusted:
            requested_budget = requested.vram if cuda else requested.ram
            rows.append(("С исходными параметрами", f"≈ {_gb(requested_budget.needed_gb)}"))
        if cuda:
            suffix = " + аудио" if (not paths or unknown) else ""
            rows.append(("ОЗУ для обработки", f"≈ {_gb(rec.ram.needed_gb)}{suffix}"))
            self._device.setItemText(self._device.findData("cuda"),memory.gpu_name or "Видеокарта NVIDIA · CUDA")
        elif duration:
            base = hardware.assess_config(profile, memory, suggest=False).ram.needed_gb
            audio_gb = max(0, rec.ram.needed_gb - base)
            audio_size = f"≈ {_gb(audio_gb)}" if audio_gb >= .01 else "< 0,01 ГБ"
            rows.append((f"Буфер аудио для {_time(duration)}", audio_size))
        if unknown:
            rows.append(("Уточняем длительность", f"Файлов: {unknown}"))
        html = "".join(
            f'<tr><td>{label}</td><td align="right" style="color:#cdd6f4">{value}</td></tr>'
            for label, value in rows
        )
        self._breakdown.setText(f'<table width="100%" cellspacing="4">{html}</table>')
        short = [(title,b) for title,b in (("ОЗУ",rec.ram),("видеопамяти",rec.vram))
                 if b is not None and b.usable_gb is not None and b.needed_gb > b.usable_gb]
        self._suggested_model = None
        if self._memory is None or (cuda and not self._gpu_probed):
            advice = "Измеряем доступную память…"
        elif cuda and not memory.cuda_available:
            advice = "Видеокарта CUDA недоступна. Выберите процессор."
        elif short:
            operation = "разметки" if self._speakers_pending else f"запуска на batch {profile['batch_size']}"
            advice = f"Для {operation} нужно ещё " + " и ".join(f"≈ {_gb(b.shortfall_gb)} {title}" for title,b in short)
            if not unknown and not self._text_ready and cfg["model"] in _MODEL_NAMES:
                for model in _MODEL_NAMES[_MODEL_NAMES.index(cfg["model"])+1:]:
                    test = hardware.plan_recording({**cfg, "model": model}, memory, longest_seconds=duration)
                    if test.batch is not None:
                        self._suggested_model = model
                        break
        elif usable is None or rec.ram.usable_gb is None:
            advice = "Свободную память измерить не удалось."
        elif not paths or unknown:
            advice = "Оценку ОЗУ уточним по длительности аудио."
        else:
            advice = f"По оценке свободно ещё {_gb(usable-main.needed_gb)}"
        self._advice.setStyleSheet("color: #f9e2af" if short else "color: #a6e3a1" if rec.fits and paths else "color: #a6adc8")
        self._advice.setText(advice)
        self._suggest.setVisible(self._suggested_model is not None)
        if self._suggested_model:
            self._suggest.setText(f"Выбрать {self._suggested_model}")
        pressure = bool(short and paths)
        self._try.setVisible(pressure and not self._running and not self._text_ready)
        if not self._selected and paths:
            self._start_all.setText(f"Запустить всю очередь ({len(paths)})")
        elif self._recognition_pending:
            self._start_one.setText("Продолжить распознавание")
        elif self._text_ready:
            self._start_one.setText("Продолжить разметку" if self._speakers_pending else "Открыть расшифровку")
        elif self._selected:
            self._start_one.setText("Ждать памяти для записи" if pressure else "Запустить эту запись")

    def _use_model(self):
        if self._suggested_model:
            self._apply({"model":self._suggested_model})
