"""Main application window."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import replace
from itertools import count
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QTimer, QUrl, QByteArray
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QApplication,
    QPushButton, QMessageBox, QLabel, QCheckBox, QFrame,
    QScrollArea, QSplitter, QFileDialog, QSizePolicy,
)

from transcribe import TranscribeConfig, TranscribeResult, TranscribeEngine, overall_progress
from ui.file_queue import FileQueuePanel, FileStatus
from ui.log_panel import LogPanel
from ui.collapsible import CollapsibleSection
from ui.progress_card import ProgressCard
from ui.audio_player import AudioPlayer
from ui.result_editor import ResultEditor
from ui.settings_controls import SpeakerCountField, WheelSafeComboBox, WheelSafeSpinBox
from ui.settings_dialog import (
    SettingsDialog, CONFIG_PATH, DEFAULTS, MODEL_CHOICES, normalize_cpu_threads,
)
from ui.worker import SpeakerJob, TranscribeWorker
from ui.exporters import (
    export_all, export_txt, export_srt, export_docx, export_json, load_json_result,
)
from ui import queue_state
from ui import diagnostics
from ui.hardware import get_memory_info, assess_config, format_memory_summary, ram_reserve_gb
from ui.toast import SuccessToast

logger = logging.getLogger(__name__)

# Free the cached models after this much idle time so an open-but-unused window
# does not keep several GB of VRAM/RAM reserved.
_IDLE_UNLOAD_MS = 5 * 60 * 1000
_MEMORY_RESUME_INTERVAL_MS = 2500
_MEMORY_RESUME_SAMPLES = 3
_MAX_MEMORY_FAILURES_PER_PASS = 2
_FINISHED_STATUSES = (FileStatus.DONE, FileStatus.TEXT_READY, FileStatus.NO_SPEECH)
_RETRY_STATUSES = (FileStatus.ERROR, FileStatus.DEFERRED)
_SPLITTER_STYLE = (
    "QSplitter::handle { background-color: #313244; border-radius: 3px; }"
    "QSplitter::handle:hover { background-color: #585b70; }"
)

_COMPUTE_RU = {"float16": "точность float16", "int8": "точность int8",
               "float32": "точность float32"}

_STEP_LABELS = {
    "load_audio": "Загрузка аудио...",
    "transcribe": "Транскрибация...",
    "align": "Выравнивание слов...",
    "diarize": "Разделение по спикерам...",
}

_EXPORT_FUNCS = {
    "txt": export_txt,
    "srt": export_srt,
    "json": export_json,
    "docx": export_docx,
}


def _load_config() -> dict:
    data = dict(DEFAULTS)
    if CONFIG_PATH.exists():
        try:
            data.update(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            pass
    return data


def _save_config(data: dict):
    try:
        CONFIG_PATH.write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except OSError:
        pass


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("WhisperStenograff")
        self.setMinimumSize(1100, 700)
        self.resize(1300, 800)

        self._worker: TranscribeWorker | None = None
        self._engine: TranscribeEngine | None = None
        self._current_results: dict[Path, TranscribeResult] = {}
        self._result_sources: dict[Path, queue_state.FileFingerprint] = {}
        self._pending_completions: set[Path] = set()
        self._queue_unsaved = False
        self._open_path: Path | None = None
        self._dirty_paths: set[Path] = set()
        self._editor_cells: dict[Path, tuple[int, int]] = {}
        self._speaker_jobs: dict[Path, SpeakerJob] | None = None
        self._speakers_saved = 0
        self._queue_entries: dict[Path, queue_state.QueueEntry] = {}
        self._run_output_dir: Path | None = None
        self._background_cpu = False
        self._queue_warnings: list[str] = []
        self._queue_errors: list[str] = []
        self._file_start_time: float = 0.0
        self._active_path: Path | None = None
        self._active_index: int = -1
        self._run_paths: set[Path] | None = None
        self._accept_new_files = True
        self._active_source: queue_state.FileFingerprint | None = None
        self._deferred_active_path: Path | None = None
        self._resume_first_path: Path | None = None
        self._low_ram_samples = 0
        self._memory_deferrals: dict[Path, int] = {}
        self._memory_resume_candidate: Path | None = None
        self._memory_resume_samples = 0
        self._preflight_wait_requested = False
        self._pass_config: TranscribeConfig | None = None
        self._queue_paused = False
        self._close_after_queue = False
        self._loading: bool = False

        # Idle timer that frees the cached models after inactivity.
        self._idle_timer = QTimer(self)
        self._idle_timer.setSingleShot(True)
        self._idle_timer.timeout.connect(self._unload_engine)
        self._memory_timer = QTimer(self)
        self._memory_timer.setInterval(1000)
        self._memory_timer.timeout.connect(self._check_running_memory)
        self._memory_resume_timer = QTimer(self)
        self._memory_resume_timer.setInterval(_MEMORY_RESUME_INTERVAL_MS)
        self._memory_resume_timer.timeout.connect(self._check_memory_resume)

        self.setAcceptDrops(True)
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(12, 12, 12, 12)

        self._workspace_splitter = QSplitter(Qt.Orientation.Horizontal)
        self._workspace_splitter.setObjectName("workspaceSplitter")
        self._workspace_splitter.setHandleWidth(8)
        self._workspace_splitter.setChildrenCollapsible(False)
        self._workspace_splitter.setStyleSheet(_SPLITTER_STYLE)
        self._queue_panel = self._build_left_panel()
        self._workspace_splitter.addWidget(self._queue_panel)
        self._workspace_splitter.addWidget(self._build_right_panel())
        self._workspace_splitter.setStretchFactor(1, 1)
        self._workspace_splitter.setSizes([380, 880])
        root.addWidget(self._workspace_splitter)
        self._restore_splitter_state()

        root_logger = logging.getLogger()
        root_logger.addHandler(self._log_panel.log_handler)
        root_logger.setLevel(logging.INFO)

        self._file_queue.files_changed.connect(self._on_files_changed)
        self._file_queue.file_selected.connect(self._on_file_selected)
        self._file_queue.selection_changed.connect(self._update_speaker_controls)
        self._file_queue.checked_changed.connect(self._update_retry_btn)
        self._file_queue.priority_requested.connect(self._on_process_next)
        self._file_queue.confirm_removal = lambda paths: self._confirm_discard(paths, "Удалить из очереди")
        self._result_editor.edited.connect(self._on_result_edited)
        self._result_editor.seek_requested.connect(self._audio.play_from)
        self._audio.position_changed.connect(self._result_editor.highlight_at)
        self._progress_card.cancel_requested.connect(self._on_stop)
        self._progress_card.pause_after_requested.connect(self._on_pause_after_current)

        self._update_start_btn()
        self._update_scheduling_controls()
        self._apply_saved_config()
        self._success_toast = SuccessToast(self)
        entries = queue_state.load_queue()
        self._queue_entries = {entry.path.resolve(): entry for entry in entries}
        if entries:
            self._file_queue.add_paths([entry.path for entry in entries], animate=False)
            self._refresh_completed()

    @property
    def _active_result_index(self) -> int:
        files = self._file_queue.files
        return files.index(self._open_path) if self._open_path in files else -1

    def _on_files_changed(self):
        files = self._file_queue.files
        if self._run_paths is not None:
            if self._accept_new_files:
                self._run_paths.update(path for path in files if path not in self._queue_entries)
            self._run_paths.intersection_update(files)
        self._queue_entries = {
            path: self._queue_entries.get(path, queue_state.QueueEntry(path)) for path in files
        }
        self._current_results = {
            path: self._current_results[path] for path in files if path in self._current_results
        }
        self._dirty_paths.intersection_update(files)
        self._pending_completions.intersection_update(files)
        self._result_sources = {
            path: stamp for path, stamp in self._result_sources.items() if path in self._queue_entries
        }
        self._editor_cells = {
            path: cell for path, cell in self._editor_cells.items() if path in self._queue_entries
        }
        if self._open_path is not None and self._open_path not in self._queue_entries:
            self._open_path = None
            self._audio.set_source(None)
            self._show_file_status("")
        if not files:
            self._stop_memory_resume()
            self._memory_deferrals.clear()
            self._queue_paused = False
            self._run_paths = None
            self._progress_card.reset()
        elif (self._queue_paused and self._worker is None
              and not (self._memory_resume_indices() if self._memory_resume_timer.isActive()
                       else self._waiting_indices())):
            self._stop_memory_resume()
            self._queue_paused = False
            self._run_paths = None
            self._progress_card.finish(ok=not self._file_queue.retry_indices() and not self._queue_unsaved)
        if self._active_path is not None:
            self._active_index = files.index(self._active_path)
            self._progress_card.set_file(self._active_path.name, self._active_index, len(files))
        self._save_queue()
        self._update_start_btn()
        self._update_retry_btn()

    def _save_queue(self) -> bool:
        for index, path in enumerate(self._file_queue.files):
            if path not in self._pending_completions:
                continue
            completion = self._queue_entries[path].completion
            if completion is None or not completion.is_current(path):
                self._pending_completions.discard(path)
                self._queue_entries[path] = queue_state.QueueEntry(path)
                if path not in self._dirty_paths:
                    self._current_results.pop(path, None)
                    self._result_sources.pop(path, None)
                self._set_file_status(index, FileStatus.PENDING)
        saved = queue_state.save_queue(list(self._queue_entries.values()))
        was_unsaved = self._queue_unsaved
        self._queue_unsaved = not saved
        self._retry_queue_save_btn.setVisible(not saved)
        if saved:
            for index, path in enumerate(self._file_queue.files):
                if path in self._pending_completions:
                    completion = self._queue_entries[path].completion
                    if completion is not None:
                        self._set_file_status(index, self._completed_status(path, completion))
            self._pending_completions.clear()
            if was_unsaved:
                self._log_panel.append_log("Очередь сохранена. Можно продолжить обработку.")
        else:
            self._cancel_memory_resume("Очередь не сохранена")
            if self._worker is not None and (not self._worker.stop_requested or self._worker.pause_after_current):
                self._on_stop_after_current()
            if not was_unsaved:
                self._log_panel.append_log(
                    "Не удалось записать очередь. Готовые файлы экспорта сохранены. "
                    "Нажмите «Повторить сохранение очереди»."
                )
        self._update_start_btn()
        self._update_retry_btn()
        self._update_scheduling_controls()
        self._update_speaker_controls()
        return saved

    def _saved_editor_result(self, path: Path, stamp: queue_state.FileFingerprint | None):
        if stamp is None:
            return None
        saved_path = queue_state.existing_saved_result_path(path, stamp)
        try:
            return load_json_result(saved_path)
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Не удалось прочитать сохранённые правки для %s: %s", path.name, exc)
            return None

    def _completed_status(self, path: Path, completion: queue_state.QueueCompletion) -> str:
        effective = completion
        if completion.json_path != queue_state.saved_result_path(path, completion.source):
            effective = self._saved_editor_result(path, completion.source) or completion
        if effective.no_speech:
            return FileStatus.NO_SPEECH
        return FileStatus.TEXT_READY if effective.diarization_pending else FileStatus.DONE

    def _record_saved_result(self, index: int, path: Path, completion: queue_state.QueueCompletion) -> bool:
        self._queue_entries[path] = queue_state.QueueEntry(path, completion)
        self._pending_completions.add(path)
        self._set_file_status(index, FileStatus.UNSAVED)
        return self._save_queue()

    def _refresh_completed(self):
        changed = False
        for index, path in enumerate(self._file_queue.files):
            entry = self._queue_entries[path]
            completion = entry.completion
            if path in self._pending_completions:
                continue
            if completion is not None and completion.is_current(path):
                canonical = queue_state.saved_result_path(path, completion.source)
                if (completion.json_path != canonical
                        and queue_state.existing_saved_result_path(path, completion.source) != canonical):
                    edited = self._saved_editor_result(path, completion.source)
                    if edited is not None:
                        try:
                            export_json(edited, canonical, source_path=path)
                        except (OSError, ValueError, TypeError) as exc:
                            logger.warning("Не удалось перенести сохранённые правки %s: %s", path.name, exc)
                self._file_queue.set_status(index, self._completed_status(path, completion))
                continue
            stamp = queue_state.file_fingerprint(path)
            edited = self._saved_editor_result(path, stamp)
            if edited is not None:
                try:
                    canonical = queue_state.saved_result_path(path, stamp)
                    if not canonical.is_file():
                        export_json(edited, canonical, source_path=path)
                    recovered = queue_state.record_completion(
                        path, stamp, {"json": canonical}, no_speech=edited.no_speech,
                    )
                except (OSError, ValueError) as exc:
                    logger.warning("Не удалось восстановить результат для %s: %s", path.name, exc)
                else:
                    self._queue_entries[path] = queue_state.QueueEntry(path, recovered)
                    self._pending_completions.add(path)
                    self._set_file_status(index, FileStatus.UNSAVED)
                    changed = True
                    continue
            issue = entry.issue
            if issue is not None and issue.is_current(path):
                status = FileStatus.DEFERRED if issue.deferred else FileStatus.ERROR
                self._set_file_status(index, status, reason=issue.reason)
                continue
            if completion is None and issue is None:
                continue
            self._queue_entries[path] = queue_state.QueueEntry(path)
            if self._open_path == path:
                self._result_editor.flush_edit()
            if path not in self._dirty_paths:
                self._current_results.pop(path, None)
                self._editor_cells.pop(path, None)
            self._set_file_status(index, FileStatus.PENDING)
            changed = True
        if changed:
            self._save_queue()
        self._update_start_btn()
        self._update_retry_btn()
        self._update_speaker_controls()

    # ------------------------------------------------------------- UI build
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        if event.mimeData().hasUrls() and self._file_queue.add_drop_urls(event.mimeData().urls()):
            self._queue_toggle.setChecked(True)
            event.acceptProposedAction()

    def _build_left_panel(self) -> QWidget:
        left = QWidget()
        layout = QVBoxLayout(left)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        self._file_queue = FileQueuePanel()
        self._file_queue.setMinimumHeight(260)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(self._build_settings_panel())

        self._queue_splitter = QSplitter(Qt.Orientation.Vertical)
        self._queue_splitter.setObjectName("queueSplitter")
        self._queue_splitter.setHandleWidth(8)
        self._queue_splitter.setChildrenCollapsible(False)
        self._queue_splitter.setStyleSheet(_SPLITTER_STYLE)
        self._queue_splitter.addWidget(self._file_queue)
        self._queue_splitter.addWidget(scroll)
        self._queue_splitter.setStretchFactor(0, 1)
        self._queue_splitter.setSizes([430, 180])
        layout.addWidget(self._queue_splitter, stretch=1)

        speaker_actions = QHBoxLayout()
        self._rediarize_btn = QPushButton("Разделить по спикерам")
        self._rediarize_btn.setToolTip("Применить к выбранным записям с готовым текстом. Текст и таймкоды сохранятся.")
        self._rediarize_btn.clicked.connect(self._on_rediarize)
        speaker_actions.addWidget(self._rediarize_btn, stretch=1)
        self._one_speaker_btn = QPushButton("Один спикер")
        self._one_speaker_btn.setToolTip("Назначить один голос во всех репликах без анализа аудио.")
        self._one_speaker_btn.clicked.connect(lambda: self._start_speaker_pass(single_speaker=True))
        speaker_actions.addWidget(self._one_speaker_btn)
        layout.addLayout(speaker_actions)
        self._update_speaker_controls()

        self._settings_btn = QPushButton("Расширенные настройки")
        self._settings_btn.setToolTip("Фоновый режим CPU, токен, папка вывода и другие параметры")
        self._settings_btn.clicked.connect(self._on_open_settings)
        layout.addWidget(self._settings_btn)
        self._background_cpu_hint = QLabel()
        self._background_cpu_hint.setVisible(False)
        layout.addWidget(self._background_cpu_hint)
        self._memory_hint = QLabel()
        self._memory_hint.setWordWrap(True)
        self._memory_hint.setVisible(False)
        layout.addWidget(self._memory_hint)

        self._start_btn = QPushButton("Запустить очередь")
        self._start_btn.setObjectName("startBtn")
        self._start_btn.clicked.connect(self._on_start)
        layout.addWidget(self._start_btn)

        retry_actions = QHBoxLayout()
        self._retry_selected_btn = QPushButton("Запустить отмеченные")
        self._retry_selected_btn.setToolTip("Запустить отмеченные ожидающие и отложенные записи, а также записи с ошибкой")
        self._retry_selected_btn.clicked.connect(self._on_retry_selected)
        self._retry_selected_btn.hide()
        retry_actions.addWidget(self._retry_selected_btn)
        self._retry_btn = QPushButton("Повторить сбои")
        self._retry_btn.setToolTip("Повторить все записи с ошибкой или отложенные из-за памяти")
        self._retry_btn.clicked.connect(self._on_retry_failed)
        self._retry_btn.hide()
        retry_actions.addWidget(self._retry_btn)
        layout.addLayout(retry_actions)

        self._retry_queue_save_btn = QPushButton("Повторить сохранение очереди")
        self._retry_queue_save_btn.clicked.connect(self._save_queue)
        self._retry_queue_save_btn.setVisible(False)
        layout.addWidget(self._retry_queue_save_btn)

        return left

    def _build_settings_panel(self) -> QWidget:
        """Inline technical settings with a short hardware note under each one.

        These are the source of truth for a run; every change is saved to the
        config file so it persists and stays in sync with the full dialog.
        """
        panel = QWidget()
        col = QVBoxLayout(panel)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(4)

        title = QLabel("Настройки распознавания")
        title.setObjectName("heading")
        col.addWidget(title)

        self._archive_mode = QCheckBox("Архив: сначала только текст")
        self._archive_mode.setToolTip("Сохранить текст и таймкоды. Голоса можно разметить позже для выбранных файлов.")
        self._archive_mode.toggled.connect(self._on_diarize_toggled)
        col.addWidget(self._archive_mode)

        # --- Model ---
        self._model = WheelSafeComboBox()
        for value, label in MODEL_CHOICES:
            self._model.addItem(label, value)
        self._model.currentIndexChanged.connect(self._persist_quick)
        self._add_field(
            col, "Модель",
            self._model,
            "Крупнее модель — точнее текст, но дольше и больше памяти. "
            "large-v3 — максимум качества; turbo — почти то же, заметно быстрее; "
            "medium/small/tiny — для слабого железа и черновиков.",
        )

        # --- Language ---
        self._lang = WheelSafeComboBox()
        self._lang.addItems(["ru", "en", "de", "fr", "es", "zh", "ja", "ko", "uk", "ar"])
        self._lang.setEditable(True)
        self._lang.currentTextChanged.connect(self._persist_quick)
        self._add_field(
            col, "Язык речи",
            self._lang,
            "Язык в файле (код: ru, en, de…). Можно вписать свой.",
        )

        # --- Device ---
        self._device = WheelSafeComboBox()
        self._device.addItems(["cuda", "cpu"])
        self._device.currentTextChanged.connect(self._persist_quick)
        self._add_field(
            col, "Устройство",
            self._device,
            "cuda — видеокарта NVIDIA (быстро, нужна поддержка CUDA). "
            "cpu — без GPU: работает везде, но в разы медленнее.",
        )

        # --- Precision ---
        self._compute = WheelSafeComboBox()
        self._compute.addItems(["float16", "int8", "float32"])
        self._compute.currentTextChanged.connect(self._persist_quick)
        self._add_field(
            col, "Точность вычислений",
            self._compute,
            "float16 — для GPU (быстро, умеренная память). "
            "int8 — экономит память (подходит для CPU и слабых GPU). "
            "float32 — максимальная совместимость, самая медленная.",
        )

        # --- Batch size ---
        self._batch = WheelSafeSpinBox()
        self._batch.setRange(1, 32)
        self._batch.setValue(4)
        self._batch.valueChanged.connect(self._persist_quick)
        self._add_field(
            col, "Размер батча",
            self._batch,
            "Сколько кусков аудио обрабатывать разом. Больше — быстрее, "
            "но требует больше видеопамяти/ОЗУ. При ошибках нехватки памяти "
            "ставьте 1–2.",
        )

        # --- Diarization ---
        self._diarize_check = QCheckBox("Разделять по спикерам")
        self._diarize_check.setChecked(True)
        self._diarize_check.toggled.connect(self._on_diarize_toggled)
        col.addWidget(self._diarize_check)

        self._speaker_count = SpeakerCountField()
        self._speaker_count.changed.connect(self._persist_quick)
        col.addWidget(self._speaker_count)

        diar_hint = QLabel("Для анализа голосов нужен токен Hugging Face в дополнительных настройках.")
        diar_hint.setObjectName("subtext")
        diar_hint.setWordWrap(True)
        col.addWidget(diar_hint)

        return panel

    def _add_field(self, layout, title: str, control: QWidget, hint: str):
        label = QLabel(title)
        label.setStyleSheet("font-weight: 600;")
        layout.addWidget(label)
        layout.addWidget(control)
        hint_label = QLabel(hint)
        hint_label.setObjectName("subtext")
        hint_label.setWordWrap(True)
        layout.addWidget(hint_label)

    def _build_right_panel(self) -> QWidget:
        right = QWidget()
        layout = QVBoxLayout(right)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        self._queue_toggle = QPushButton("Скрыть очередь")
        self._queue_toggle.setCheckable(True)
        self._queue_toggle.setChecked(True)
        self._queue_toggle.toggled.connect(self._set_queue_panel_visible)
        layout.addWidget(self._queue_toggle, alignment=Qt.AlignmentFlag.AlignLeft)

        self._progress_card = ProgressCard()
        layout.addWidget(self._progress_card)

        self._result_editor = ResultEditor()
        self._audio = AudioPlayer()

        if self._audio.available:
            # Draggable divider between the transcript and the video/player so
            # the user can give more room to whichever they are focused on.
            self._media_splitter = QSplitter(Qt.Orientation.Vertical)
            self._media_splitter.setObjectName("mediaSplitter")
            self._media_splitter.setHandleWidth(8)
            self._media_splitter.setChildrenCollapsible(False)
            self._media_splitter.addWidget(self._result_editor)
            self._media_splitter.addWidget(self._audio)
            self._media_splitter.setStretchFactor(0, 3)
            self._media_splitter.setStretchFactor(1, 2)
            self._media_splitter.setSizes([460, 300])
            self._media_splitter.setStyleSheet(_SPLITTER_STYLE)
            layout.addWidget(self._media_splitter, stretch=1)
        else:
            layout.addWidget(self._result_editor, stretch=1)

        layout.addWidget(self._build_export_bar())

        self._log_panel = LogPanel()
        self._log_section = CollapsibleSection("Журнал", self._log_panel, collapsed=True)
        layout.addWidget(self._log_section)

        return right

    def _set_queue_panel_visible(self, visible: bool):
        self._queue_panel.setVisible(visible)
        self._queue_toggle.setText("Скрыть очередь" if visible else "Показать очередь")

    def _build_export_bar(self) -> QWidget:
        bar = QFrame()
        bar_layout = QVBoxLayout(bar)
        bar_layout.setContentsMargins(0, 0, 0, 0)
        bar_layout.setSpacing(4)
        formats = QHBoxLayout()
        formats.setSpacing(8)
        bar_layout.addLayout(formats)
        layout = QHBoxLayout()
        layout.setSpacing(8)
        bar_layout.addLayout(layout)

        self._format_checks: dict[str, QCheckBox] = {}
        for fmt in ("txt", "srt", "docx", "json"):
            cb = QCheckBox(fmt.upper())
            cb.setChecked(True)
            self._format_checks[fmt] = cb
            formats.addWidget(cb)

        formats.addStretch(1)
        layout.addStretch(1)
        self._copy_btn = QPushButton("Копировать")
        self._copy_btn.setEnabled(False)
        self._copy_btn.clicked.connect(self._on_copy)
        layout.addWidget(self._copy_btn)

        self._diag_btn = QPushButton("Диагностика")
        self._diag_btn.setToolTip("Собрать логи и сведения о системе в zip "
                                  "для отчёта о проблеме")
        self._diag_btn.clicked.connect(self._on_collect_diagnostics)
        formats.addWidget(self._diag_btn)

        self._open_dir_btn = QPushButton("Открыть папку")
        self._open_dir_btn.clicked.connect(self._on_open_output_dir)
        layout.addWidget(self._open_dir_btn)

        self._save_result_btn = QPushButton("Сохранить правки")
        self._save_result_btn.setEnabled(False)
        self._save_result_btn.clicked.connect(self._on_save_result)
        layout.addWidget(self._save_result_btn)

        self._export_all_btn = QPushButton("Экспортировать")
        self._export_all_btn.setObjectName("exportBtn")
        self._export_all_btn.setEnabled(False)
        self._export_all_btn.clicked.connect(self._on_export_all)
        layout.addWidget(self._export_all_btn)

        # A long export path must wrap instead of setting the workspace's minimum width.
        self._export_status = QLabel("")
        self._export_status.setObjectName("subtext")
        self._export_status.setWordWrap(True)
        self._export_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        bar_layout.addWidget(self._export_status)
        return bar

    # ----------------------------------------------------------- config glue
    def _apply_saved_config(self):
        cfg = _load_config()
        self._loading = True
        idx = self._model.findData(cfg.get("model", "large-v3"))
        if idx >= 0:
            self._model.setCurrentIndex(idx)
        self._lang.setCurrentText(cfg.get("language", "ru"))
        idx = self._device.findText(cfg.get("device", "cuda"))
        if idx >= 0:
            self._device.setCurrentIndex(idx)
        idx = self._compute.findText(cfg.get("compute_type", "float16"))
        if idx >= 0:
            self._compute.setCurrentIndex(idx)
        self._batch.setValue(cfg.get("batch_size", 4))
        self._diarize_check.setChecked(cfg.get("diarize", True))
        self._archive_mode.setChecked(cfg.get("archive_mode") is True)
        self._speaker_count.load(cfg)
        self._background_cpu = cfg.get("background_cpu") is True
        threads = normalize_cpu_threads(cfg.get("cpu_threads"))
        self._background_cpu_hint.setText(f"Фоновый CPU · потоки: {threads} · INT8")
        self._background_cpu_hint.setVisible(self._background_cpu)
        self._memory_hint.setVisible(False)
        self._device.setEnabled(not self._background_cpu)
        self._compute.setEnabled(not self._background_cpu)
        self._loading = False
        self._update_speaker_enabled()

    def _persist_quick(self, *_):
        if getattr(self, "_loading", False):
            return
        self._cancel_memory_resume("Настройки изменились")
        if hasattr(self, "_memory_hint"):
            self._memory_hint.setVisible(False)
        cfg = _load_config()
        cfg["model"] = self._model.currentData()
        cfg["language"] = self._lang.currentText().strip() or "ru"
        cfg["device"] = self._device.currentText()
        cfg["compute_type"] = self._compute.currentText()
        cfg["batch_size"] = self._batch.value()
        cfg["diarize"] = self._diarize_check.isChecked()
        cfg["archive_mode"] = self._archive_mode.isChecked()
        cfg.update(self._speaker_count.settings())
        _save_config(cfg)

    def _on_diarize_toggled(self, _checked: bool):
        self._update_speaker_enabled()
        self._persist_quick()

    def _update_speaker_enabled(self):
        self._diarize_check.setEnabled(self._worker is None and not self._archive_mode.isChecked())
        self._speaker_count.setEnabled(self._worker is None)

    def _selected_speaker_jobs(self) -> dict[Path, queue_state.QueueCompletion]:
        selected = set(self._file_queue.selected_paths())
        return {
            path: entry.completion for path, entry in self._queue_entries.items()
            if path in selected and entry.completion is not None and not entry.completion.no_speech
        }

    def _update_speaker_controls(self):
        enabled = self._worker is None and not self._queue_unsaved and bool(self._selected_speaker_jobs())
        self._rediarize_btn.setEnabled(enabled)
        self._one_speaker_btn.setEnabled(enabled)

    def _build_config(self) -> TranscribeConfig:
        cfg = _load_config()  # hf_token and output_dir still live in the dialog
        speakers = self._speaker_count.settings()
        return TranscribeConfig(
            model_name=self._model.currentData(),
            language=self._lang.currentText().strip() or "ru",
            device="cpu" if self._background_cpu else self._device.currentText(),
            compute_type="int8" if self._background_cpu else self._compute.currentText(),
            cpu_threads=normalize_cpu_threads(cfg.get("cpu_threads")) if self._background_cpu else None,
            batch_size=self._batch.value(),
            num_speakers=speakers["speakers"] or None,
            min_speakers=speakers["min_speakers"],
            max_speakers=speakers["max_speakers"],
            diarize=self._diarize_check.isChecked() and not self._archive_mode.isChecked(),
            hf_token=cfg.get("hf_token") or None,
            output_dir=Path(cfg.get("output_dir", str(DEFAULTS["output_dir"]))),
        )

    def _on_open_settings(self):
        previous_device = self._build_config().device
        dlg = SettingsDialog(self)
        if dlg.exec():
            self._cancel_memory_resume("Настройки изменились")
            self._apply_saved_config()
            if self._build_config().device != previous_device:
                self._unload_engine()

    # --------------------------------------------------------------- run flow
    def _on_start(self):
        if not self._file_queue.files or self._worker is not None:
            return
        self._refresh_completed()
        if self._memory_resume_timer.isActive() or (self._queue_paused and self._resume_first_path is not None):
            indices = self._memory_resume_indices()
        else:
            indices = self._waiting_indices()
        files = self._file_queue.files
        if self._resume_first_path in files:
            first = files.index(self._resume_first_path)
            if first not in indices and self._file_queue.statuses[first] == FileStatus.DEFERRED:
                indices.insert(0, first)
        if not indices:
            if self._file_queue.retry_indices():
                self._toast("Есть записи для повтора. Выберите, какие запустить снова")
            else:
                self._toast("Все файлы уже обработаны")
            return
        logger.info("Запуск очереди: файлов для обработки=%d", len(indices))
        self._queue_warnings.clear()
        self._queue_errors.clear()
        self._log_panel.clear()
        self._progress_card.reset()
        self._start_pass(indices, include_new=self._accept_new_files if self._queue_paused else True)

    def _start_pass(self, indices: list[int], *, include_new: bool = True):
        if self._queue_unsaved or self._worker is not None:
            return
        files = self._file_queue.files
        indices = [i for i in indices if 0 <= i < len(files)]
        if not indices:
            return

        self._stop_memory_resume()
        statuses = self._file_queue.statuses
        self._memory_deferrals = {files[i]: 0 for i in indices if statuses[i] == FileStatus.DEFERRED}
        self._preflight_wait_requested = False
        self._run_paths = {files[i] for i in indices}
        self._accept_new_files = include_new
        self._idle_timer.stop()
        self._pass_config = self._build_config()
        index = self._admit_next(indices, interactive=True)
        if index is None and not self._preflight_wait_requested:
            self._queue_paused = True
            self._progress_card.finish(ok=False, paused=not self._queue_unsaved,
                                       pause_reason="Проверка памяти или длительности")
            self._set_running(False)
            self._update_scheduling_controls()
            self._idle_timer.start(_IDLE_UNLOAD_MS)
            return

        self._resume_first_path = None
        self._run_output_dir = self._pass_config.output_dir.resolve()
        if not self._archive_mode.isChecked():
            try:
                self._run_output_dir.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                self._set_running(False)
                QMessageBox.critical(self, "Ошибка экспорта", str(exc))
                self._idle_timer.start(_IDLE_UNLOAD_MS)
                return
        if index is None:
            self._queue_paused = True
            self._set_running(False)
            self._update_scheduling_controls()
            self._begin_memory_resume("Ожидаю запас памяти")
            return
        self._queue_paused = False
        if self._active_result_index in indices and self._open_path not in self._current_results:
            self._show_file_status(self._file_queue.statuses[self._active_result_index])
        self._start_file(files[index])

    def _admit_next(self, indices: list[int], *, interactive: bool = False) -> int | None:
        index, deferred = self._memory_candidate(indices)
        if index is None and deferred and self._engine is not None:
            # With no usable candidate, release idle models before concluding
            # that the available memory won't cover the next file.
            self._unload_engine()
            index, deferred = self._memory_candidate(indices)
        if index is None and interactive and self._preflight_ok([indices[0]]):
            self._pass_config = self._build_config()
            return indices[0]
        if index is None:
            return None

        files = self._file_queue.files
        for skipped, reason in deferred:
            path = files[skipped]
            self._record_issue(skipped, reason, queue_state.file_fingerprint(path), deferred=True)
        if deferred and not self._save_queue():
            return None
        return index

    def _memory_candidate(self, indices: list[int], *, diarize_only: bool = False) -> tuple[int | None, list[tuple[int, str]]]:
        config = self._pass_config
        mem = get_memory_info(include_gpu=config.device == "cuda")
        resident_models = self._engine.cached_models(config) if self._engine is not None else frozenset()
        deferred = []
        for index in indices:
            duration, unknown = self._file_queue.duration_stats([index])
            rec = assess_config(self._memory_config(config, diarize_only=diarize_only), mem, longest_seconds=duration,
                                unknown_files=unknown, resident_models=resident_models, suggest=False)
            if rec.fits:
                self._memory_hint.setText(format_memory_summary(mem))
                self._memory_hint.setToolTip("\n".join(rec.reasons))
                self._memory_hint.setVisible(True)
                return index, deferred
            if not unknown:
                reason = "\n".join(rec.reasons)
                deferred.append((index, reason))

        reason = deferred[0][1] if deferred else "Длительность ожидающих записей пока неизвестна."
        self._memory_hint.setText(reason)
        self._memory_hint.setToolTip(reason)
        self._memory_hint.setVisible(True)
        return None, deferred

    def _start_file(self, path: Path, *, automatic: bool = False):
        # Choose one file on the UI thread. All notifications from this worker
        # belong to this path, even if a pending row moves during processing.
        config = self._pass_config
        self._active_path = path
        self._active_index = self._file_queue.files.index(path)
        self._active_source = queue_state.file_fingerprint(path)
        self._deferred_active_path = None
        self._low_ram_samples = 0
        self._worker = TranscribeWorker(self)
        speaker_job = self._speaker_jobs.pop(path) if self._speaker_jobs is not None else None
        archive = speaker_job is None and self._archive_mode.isChecked()
        self._worker.setup(
            [path], config, engine=self._ensure_engine(), wait_for_save=True,
            speaker_job=speaker_job, defer_speakers=archive,
            retry_smaller_batch=not automatic and _load_config().get("retry_smaller_batch") is True,
        )
        self._progress_card.start_run(speaker_only=speaker_job is not None, archive_mode=archive)
        self._set_running(True)
        self._update_scheduling_controls()
        self._worker.log_message.connect(self._log_panel.append_log)
        self._worker.progress.connect(self._on_progress)
        self._worker.file_started.connect(self._on_worker_started)
        self._worker.file_finished.connect(self._persist_worker_result)
        self._worker.file_error.connect(self._persist_worker_error)
        self._worker.file_memory_error.connect(self._persist_worker_memory_error)
        self._worker.finished.connect(self._on_queue_finished)
        self._memory_timer.start()
        if config.cpu_thread_limit is not None:
            self._worker.start(QThread.Priority.LowPriority)
        else:
            self._worker.start()

    def _waiting_indices(self) -> list[int]:
        eligible = (FileStatus.PENDING,)
        if self._run_paths is not None and not self._accept_new_files:
            eligible += _RETRY_STATUSES
        return [
            i for i, (path, status) in enumerate(zip(self._file_queue.files, self._file_queue.statuses))
            if status in eligible and path != self._active_path
            and (self._run_paths is None or path in self._run_paths)
        ]

    def _update_scheduling_controls(self):
        worker = self._worker
        forced_stop = worker is not None and worker.stop_requested and not worker.pause_after_current
        available = not (self._queue_unsaved or self._close_after_queue or forced_stop)
        files = self._file_queue.files
        candidates = [files[i] for i in self._waiting_indices()] if available and self._speaker_jobs is None else []
        self._file_queue.set_priority_candidates(candidates)
        self._progress_card.set_pause_control(
            available=available and worker is not None and self._speaker_jobs is None,
            requested=worker is not None and worker.pause_after_current,
        )

    def _on_process_next(self, path: Path):
        if self._queue_unsaved or self._close_after_queue or self._speaker_jobs is not None:
            return
        worker = self._worker
        if worker is not None and worker.stop_requested and not worker.pause_after_current:
            return
        waiting = self._waiting_indices()
        files = self._file_queue.files
        if not waiting or path not in files:
            return
        index = files.index(path)
        if index in waiting and self._file_queue.statuses[index] == FileStatus.PENDING:
            self._file_queue.move_before(path, files[waiting[0]])

    def _on_rediarize(self):
        self._start_speaker_pass()

    def _start_speaker_pass(self, *, single_speaker: bool = False):
        if self._worker is not None or self._queue_unsaved:
            return
        selected = self._selected_speaker_jobs()
        if not selected:
            self._toast("Выберите записи с готовым текстом")
            return
        indices = [i for i, path in enumerate(self._file_queue.files) if path in selected]
        self._cancel_memory_resume("Запущена разметка спикеров")
        self._idle_timer.stop()
        if not single_speaker and not self._preflight_ok(indices, diarize_only=True):
            self._idle_timer.start(_IDLE_UNLOAD_MS)
            return

        self._remember_open_result()
        self._speaker_jobs = {path: SpeakerJob(completion, single_speaker) for path, completion in selected.items()}
        self._speakers_saved = 0
        self._pass_config = self._build_config()
        self._queue_errors.clear()
        self._queue_warnings.clear()
        self._progress_card.reset()
        task = "Назначить одного спикера" if single_speaker else "Разделить по спикерам"
        logger.info("%s: выбранных записей с готовым текстом — %d", task, len(selected))
        self._start_file(next(iter(self._speaker_jobs)))

    def _checked_retry_indices(self) -> list[int]:
        marked = set(self._file_queue.checked_paths())
        return [i for i, (path, status) in enumerate(zip(self._file_queue.files, self._file_queue.statuses))
                if path in marked and status in (*_RETRY_STATUSES, FileStatus.PENDING)]

    def _on_retry_selected(self):
        self._retry_files(self._checked_retry_indices())

    def _on_retry_failed(self):
        self._retry_files(self._file_queue.retry_indices())

    def _retry_files(self, indices: list[int]):
        if self._worker is not None or not indices:
            return
        self._queue_errors.clear()
        self._queue_warnings.clear()
        self._log_panel.append_log(f"\nПовторная обработка: {len(indices)} записей")
        self._start_pass(indices, include_new=False)

    # ---------------------------------------------------------- pre-flight
    @staticmethod
    def _memory_config(config: TranscribeConfig, *, diarize_only: bool = False) -> dict:
        return {
            "model": config.model_name, "device": config.device,
            "compute_type": config.compute_type, "batch_size": config.batch_size,
            "diarize": config.diarize, "diarize_only": diarize_only,
        }

    def _preflight_ok(self, indices: list[int], *, diarize_only: bool = False) -> bool:
        """Check the effective config and longest input before every pass."""
        while True:
            config = self._build_config()
            longest, unknown = self._file_queue.duration_stats(indices)
            cfg = self._memory_config(config, diarize_only=diarize_only)
            mem = get_memory_info(include_gpu=config.device == "cuda")
            rec = assess_config(cfg, mem, longest_seconds=longest, unknown_files=unknown)
            budgets = [("RAM", rec.ram)]
            if rec.vram is not None:
                budgets.append(("VRAM", rec.vram))
            if self._engine is not None and any(
                b.usable_gb is not None and not b.fits for _, b in budgets
            ):
                # Cached models belong to this app. Release them before deciding
                # that another full model load would exceed the free budget.
                self._unload_engine()
                continue

            model = f"{config.device.upper()} / {config.compute_type.upper()} / {config.model_name}"
            if diarize_only:
                model = f"{config.device.upper()} / pyannote"
            figures = []
            for name, budget in budgets:
                free = "нет замера" if budget.free_gb is None else f"{budget.free_gb:.1f} ГБ"
                figures.append(f"{name}: свободно {free}, нужно ≈{budget.needed_gb:.1f} ГБ")
            self._memory_hint.setText("\n".join([model, *figures]))
            self._memory_hint.setVisible(True)
            longest_label = f"Самый длинный измеренный файл: {longest / 60:.1f} мин." if longest else ""
            self._memory_hint.setToolTip("\n".join(filter(None, [longest_label, *rec.reasons])))
            logger.info("Проверка памяти %s | %s | %s", model, " | ".join(figures),
                        format_memory_summary(mem))
            if rec.fits:
                return True

            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle("Проверка памяти")
            box.setTextFormat(Qt.TextFormat.PlainText)
            lines = [model, *figures, longest_label, *rec.reasons]
            suggestions = rec.suggestion or {}
            change_text = self._describe_overrides(suggestions)
            apply_btn = None
            if change_text:
                lines.append(f"Облегчённый профиль: {change_text}")
                apply_btn = box.addButton("Применить и перепроверить", QMessageBox.ButtonRole.AcceptRole)
            wait_btn = None
            if (not diarize_only and self._pass_config is not None and not unknown
                    and all(budget.free_gb is not None for _, budget in budgets)):
                wait_btn = box.addButton("Ждать освобождения памяти", QMessageBox.ButtonRole.ActionRole)
            run_btn = box.addButton("Запустить как есть", QMessageBox.ButtonRole.DestructiveRole)
            cancel_btn = box.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(cancel_btn)
            box.setEscapeButton(cancel_btn)
            box.setText("\n".join(filter(None, lines)))
            box.exec()

            clicked = box.clickedButton()
            if apply_btn is not None and clicked is apply_btn:
                self._apply_overrides(suggestions)
                continue
            if clicked is run_btn:
                logger.warning("Запуск по явному подтверждению: %s", " ".join(rec.reasons))
                return True
            if wait_btn is not None and clicked is wait_btn:
                self._pass_config = config
                self._preflight_wait_requested = True
            return False

    def _describe_overrides(self, overrides: dict) -> str:
        parts = []
        if "model" in overrides:
            parts.append(f"модель → {overrides['model']}")
        if "compute_type" in overrides:
            parts.append(_COMPUTE_RU.get(overrides["compute_type"],
                                         overrides["compute_type"]))
        if "batch_size" in overrides:
            parts.append(f"батч → {overrides['batch_size']}")
        if "device" in overrides:
            parts.append(f"устройство → {overrides['device']}")
        return ", ".join(parts)

    def _apply_overrides(self, overrides: dict):
        """Apply a confirmed config downgrade to the UI controls and config."""
        self._loading = True
        if "model" in overrides:
            idx = self._model.findData(overrides["model"])
            if idx >= 0:
                self._model.setCurrentIndex(idx)
        if "compute_type" in overrides:
            idx = self._compute.findText(overrides["compute_type"])
            if idx >= 0:
                self._compute.setCurrentIndex(idx)
        if "batch_size" in overrides:
            self._batch.setValue(int(overrides["batch_size"]))
        if "device" in overrides:
            idx = self._device.findText(overrides["device"])
            if idx >= 0:
                self._device.setCurrentIndex(idx)
        self._loading = False
        self._persist_quick()
        logger.info("Применены безопасные настройки: %s",
                    self._describe_overrides(overrides))

    # ---------------------------------------------------------- engine lifecycle
    def _ensure_engine(self) -> TranscribeEngine:
        if self._engine is None:
            self._engine = TranscribeEngine()
        return self._engine

    def _unload_engine(self):
        if self._engine is not None:
            logger.info("Простой — выгружаю модели и освобождаю память")
            try:
                self._engine.unload()
            except Exception as exc:
                logger.debug("Ошибка при выгрузке движка: %s", exc)
            self._engine = None

    def _check_running_memory(self):
        worker = self._worker
        if worker is None or not worker.isRunning() or (worker.stop_requested and not worker.pause_after_current):
            return
        mem = get_memory_info(include_gpu=False)
        reserve = ram_reserve_gb(mem.ram_total_gb)
        if mem.ram_free_gb is None or mem.ram_free_gb >= reserve:
            self._low_ram_samples = 0
            return
        self._low_ram_samples += 1
        if self._low_ram_samples == 2:
            reason = f"Свободно {mem.ram_free_gb:.2f} ГБ ОЗУ при системном резерве {reserve:.2f} ГБ."
            logger.warning("Остановка файла из-за памяти: %s", reason)
            worker.request_memory_stop(reason)
            self._progress_card.set_stopping(memory=True)

    def _memory_resume_indices(self) -> list[int]:
        indices = set(self._waiting_indices())
        files = self._file_queue.files
        for index, (path, status) in enumerate(zip(files, self._file_queue.statuses)):
            attempts = self._memory_deferrals.get(path)
            if (status != FileStatus.DEFERRED or attempts is None
                    or attempts >= _MAX_MEMORY_FAILURES_PER_PASS):
                continue
            issue = self._queue_entries[path].issue
            if issue is not None and issue.is_current(path):
                indices.add(index)
        return sorted(indices, key=lambda index: (files[index] != self._resume_first_path, index))

    def _begin_memory_resume(self, reason: str):
        self._progress_card.finish(ok=False, paused=True)
        self._progress_card.wait_for_memory(reason)
        self._memory_resume_timer.start()
        self._idle_timer.start(_IDLE_UNLOAD_MS)

    def _stop_memory_resume(self):
        self._memory_resume_timer.stop()
        self._memory_resume_candidate = None
        self._memory_resume_samples = 0

    def _cancel_memory_resume(self, reason: str):
        if self._memory_resume_timer.isActive():
            self._stop_memory_resume()
            self._progress_card.finish(ok=False, paused=True, pause_reason=reason)

    def _check_memory_resume(self):
        if (not self._memory_resume_timer.isActive() or self._worker is not None
                or self._close_after_queue or self._queue_unsaved):
            return
        if QApplication.activeModalWidget() is not None:
            self._memory_resume_candidate = None
            self._memory_resume_samples = 0
            return
        indices = self._memory_resume_indices()
        if not indices:
            self._stop_memory_resume()
            self._queue_paused = False
            self._run_paths = None
            self._pass_config = None
            self._resume_first_path = None
            self._progress_card.finish(ok=False, completion_note="Нет записей для автоматического продолжения")
            self._update_start_btn()
            return
        index, deferred = self._memory_candidate(indices)
        if index is None:
            self._memory_resume_candidate = None
            self._memory_resume_samples = 0
            probes_running = getattr(self._file_queue, "duration_probes_running", None)
            if not deferred and probes_running is not None and not probes_running():
                self._cancel_memory_resume("Длительность не определена. Продолжите вручную")
                return
            reason = "Ожидаю запас памяти" if deferred else "Ожидаю измерения длительности"
            self._progress_card.wait_for_memory(reason)
            return
        path = self._file_queue.files[index]
        if path != self._memory_resume_candidate:
            self._memory_resume_candidate = path
            self._memory_resume_samples = 0
        self._memory_resume_samples += 1
        self._progress_card.wait_for_memory("Проверяю, что запас памяти сохраняется")
        if self._memory_resume_samples < _MEMORY_RESUME_SAMPLES:
            return
        # A separate reading just before launch closes the gap between gradual
        # recovery and admission. No overrides or confirmation dialogs here.
        if self._memory_candidate([index])[0] is None:
            self._memory_resume_candidate = None
            self._memory_resume_samples = 0
            return
        self._stop_memory_resume()
        self._idle_timer.stop()
        self._queue_paused = False
        self._resume_first_path = None
        self._run_paths.add(path)
        logger.info("Запас памяти восстановился. Продолжаем: %s", path.name)
        self._start_file(path, automatic=True)

    def _on_stop(self):
        if self._worker:
            self._worker.request_stop()
            self._progress_card.set_stopping()
            self._update_scheduling_controls()
        else:
            if self._memory_resume_timer.isActive():
                logger.info("Автоматическое продолжение отменено пользователем")
            self._cancel_memory_resume("Автоматическое ожидание остановлено")

    def _on_pause_after_current(self, requested: bool):
        if self._worker is not None and not self._queue_unsaved and not self._close_after_queue:
            self._worker.set_pause_after_current(requested)
            self._update_scheduling_controls()

    def _on_stop_after_current(self):
        if self._worker:
            self._worker.request_stop_after_current()
            self._progress_card.set_stopping(after_file=True)
            self._update_scheduling_controls()

    def _on_progress(self, step_name: str, progress: float, msg: str):
        if self._speaker_jobs is not None:
            overall = progress if step_name == "diarize" else 0.0
        else:
            overall = overall_progress(step_name, progress)
            if self._archive_mode.isChecked():
                overall = min(1.0, overall / overall_progress("align", 1.0))
        eta = None
        if step_name != "diarize" and self._speaker_jobs is None and overall > 0.02:
            elapsed = time.time() - self._file_start_time
            eta = max(0.0, elapsed / overall - elapsed)
        self._progress_card.set_overall(int(overall * 100), eta)
        label = (msg or None) if step_name == "diarize" else _STEP_LABELS.get(step_name, msg)
        self._progress_card.set_stage(step_name, label)
        if self._active_index >= 0:
            self._file_queue.set_progress(self._active_index, overall)

    def _on_worker_started(self, _worker_index: int, filename: str):
        self._on_file_started(self._active_index, filename)

    def _on_file_started(self, index: int, filename: str):
        self._active_index = index
        self._file_start_time = time.time()
        self._set_file_status(index, FileStatus.PROCESSING)
        total = len(self._file_queue.files)
        self._progress_card.set_file(filename, index, total)

    def _persist_worker_result(self, _worker_index: int, result: TranscribeResult,
                               source_before: queue_state.FileFingerprint | None):
        worker = self._worker
        try:
            if self._speaker_jobs is not None:
                self._on_speakers_finished(self._active_index, result, source_before)
            else:
                self._on_file_finished(self._active_index, result, source_before)
        finally:
            if worker is not None:
                worker.acknowledge_result()

    def _on_file_finished(self, index: int, result: TranscribeResult,
                          source_before: queue_state.FileFingerprint | None):
        path = self._file_queue.files[index]
        self._queue_warnings.extend(result.warnings)
        if source_before is not None and path not in self._dirty_paths:
            self._result_sources[path] = source_before
        try:
            if source_before is None or queue_state.file_fingerprint(path) != source_before:
                raise OSError("Исходный файл изменился во время обработки.")
            archive = self._archive_mode.isChecked()
            if archive:
                result, canonical = self._save_archive_text(path, source_before, result)
                outputs = {"json": canonical}
            else:
                outputs = export_all(result, self._run_output_dir,
                                     self._output_stem(path, self._run_output_dir), source_path=path)
            completion = queue_state.record_completion(
                path, source_before, outputs, no_speech=result.no_speech,
            )
        except Exception as exc:
            logger.warning("Не удалось сохранить результат для %s: %s", path.name, exc)
            self._on_file_error(index, f"Не удалось сохранить результат: {exc}")
            self._accept_finished_result(index, path, result, saved=False)
            return
        if self._open_path == path:
            self._result_editor.flush_edit()
        edited = None if archive else self._saved_editor_result(path, source_before)
        self._accept_finished_result(index, path, edited or result, saved=True)
        queued = self._record_saved_result(index, path, completion)
        if self._open_path == path:
            self._save_result_btn.setEnabled(path in self._dirty_paths)
        message = self._file_queue.statuses[index] if queued else "Экспорт сохранён, очередь не записана"
        self._log_panel.append_log(f"  {message}. Файл: {completion.json_path}")

    def _accept_finished_result(self, index: int, path: Path, result: TranscribeResult,
                                *, saved: bool):
        if self._open_path == path:
            self._result_editor.flush_edit()
        if path in self._dirty_paths:
            return
        if not saved or not self._background_cpu or self._open_path == path:
            self._current_results[path] = result
        else:
            # Background processing keeps the new archive on disk until opened.
            self._current_results.pop(path, None)
        if self._open_path == path:
            self._show_result(path, result)
        elif self._open_path is None and not self._background_cpu:
            self._file_queue.select_file(index)

    def _save_archive_text(self, path: Path, stamp: queue_state.FileFingerprint,
                           result: TranscribeResult) -> tuple[TranscribeResult, Path]:
        canonical = queue_state.saved_result_path(path, stamp)
        # A retry may finish after the editor saved newer text for this source.
        saved = self._saved_editor_result(path, stamp)
        if saved is not None:
            result = saved
        if saved is None or not canonical.is_file():
            export_json(result, canonical, source_path=path)
        try:
            portable = self._run_output_dir / f"{self._output_stem(path, self._run_output_dir)}.json"
            export_json(result, portable, source_path=path)
        except (OSError, ValueError, TypeError) as exc:
            self._queue_warnings.append(
                f"{path.name}: текст сохранён в редакторе. Не удалось записать JSON в папку вывода: {exc}"
            )
        else:
            logger.info("Архивный JSON: %s", portable)
        return result, canonical

    @staticmethod
    def _apply_speaker_labels(text: TranscribeResult, labels: TranscribeResult) -> TranscribeResult:
        # JSON stores timecodes to the millisecond. Live editor values can have
        # more precision. Match in sequence so duplicate timecodes stay distinct.
        segments = list(text.segments)
        for index, (segment, label) in enumerate(zip(text.segments, labels.segments)):
            if (round(segment.start, 3), round(segment.end, 3)) == (round(label.start, 3), round(label.end, 3)):
                segments[index] = replace(segment, speaker=label.speaker)
        return replace(text, segments=segments, diarization_pending=labels.diarization_pending)

    def _on_speakers_finished(self, index: int, labels: TranscribeResult,
                               stamp: queue_state.FileFingerprint | None):
        path = self._file_queue.files[index]
        try:
            if stamp is None or queue_state.file_fingerprint(path) != stamp:
                raise OSError("Исходный файл изменился во время разметки.")
            destination = queue_state.saved_result_path(path, stamp)
            try:
                # The editor may have saved newer text during this job.
                saved = load_json_result(queue_state.existing_saved_result_path(path, stamp))
            except FileNotFoundError:
                result = labels
            else:
                result = self._apply_speaker_labels(saved, labels)
            export_json(result, destination, source_path=path)
            completion = queue_state.record_completion(path, stamp, {"json": destination}, no_speech=result.no_speech)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Не удалось сохранить метки для %s: %s", path.name, exc)
            self._on_speaker_error(index, f"Не удалось сохранить метки спикеров: {exc}")
            return

        if self._open_path == path:
            self._remember_open_result()
        if path in self._dirty_paths:
            draft = self._current_results[path]
            result = self._apply_speaker_labels(draft, labels)
        if path in self._current_results or self._open_path == path:
            self._current_results[path] = result
        self._result_sources[path] = stamp
        if self._open_path == path:
            self._show_result(path, result)
        self._record_saved_result(index, path, completion)
        self._speakers_saved += 1
        logger.info("Метки спикеров сохранены в редакторе: %s", path.name)

    def _show_result(self, path: Path, result: TranscribeResult):
        self._result_editor.load_result(
            result, source_path=path, dirty=path in self._dirty_paths,
            cell=self._editor_cells.get(path),
        )
        self._export_all_btn.setEnabled(True)
        self._save_result_btn.setEnabled(path in self._dirty_paths or self._queue_entries[path].completion is None)
        self._copy_btn.setEnabled(not result.no_speech)

    def _show_file_status(self, status: str):
        filename = self._open_path.name if self._open_path else ""
        self._result_editor.set_file_status(filename, status)
        self._export_all_btn.setEnabled(False)
        self._save_result_btn.setEnabled(False)
        self._copy_btn.setEnabled(False)

    def _set_file_status(self, index: int, status: str, *, reason: str = ""):
        self._file_queue.set_status(index, status, reason=reason)
        path = self._file_queue.files[index]
        if self._open_path == path and path not in self._current_results:
            self._show_file_status(status)

    def _on_result_edited(self):
        if self._open_path is not None:
            self._dirty_paths.add(self._open_path)
            self._save_result_btn.setEnabled(True)

    def _remember_open_result(self):
        path = self._open_path
        if path not in self._current_results:
            return
        self._result_editor.flush_edit()
        cell = self._result_editor.current_cell()
        if cell is not None:
            self._editor_cells[path] = cell
        if path in self._dirty_paths:
            self._current_results[path] = self._result_editor.get_edited_result()

    def _confirm_discard(self, paths: list[Path], action: str) -> bool:
        self._result_editor.flush_edit()
        affected = [path for path in paths if path in self._dirty_paths]
        if not affected:
            return True
        box = QMessageBox(self)
        box.setWindowTitle("Несохранённые правки")
        box.setIcon(QMessageBox.Icon.Warning)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText("Будут потеряны правки в следующих записях:")
        box.setInformativeText("\n".join(str(path) for path in affected))
        back = box.addButton("Вернуться", QMessageBox.ButtonRole.RejectRole)
        discard = box.addButton(action, QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(back)
        box.setEscapeButton(back)
        box.exec()
        return box.clickedButton() is discard

    def _output_stem(self, path: Path, output_dir: Path) -> str:
        completion = self._queue_entries[path].completion
        if (completion is not None and completion.json_path.parent == output_dir
                and completion.is_current(path)):
            return completion.json_path.stem

        def belongs_to_source(stem: str) -> bool:
            marker = output_dir / f"{stem}.json"
            try:
                data = json.loads(marker.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return False
            return isinstance(data, dict) and data.get("source_path") == str(path)

        def available(stem: str) -> bool:
            return not any((output_dir / f"{stem}.{fmt}").exists() for fmt in _EXPORT_FUNCS)

        duplicate = any(other != path and other.stem.casefold() == path.stem.casefold()
                        for other in self._queue_entries)
        if belongs_to_source(path.stem) or (not duplicate and available(path.stem)):
            return path.stem
        suffix = hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:12]
        base = f"{path.stem}.{suffix}"
        for attempt in count(1):
            candidate = base if attempt == 1 else f"{base}-{attempt}"
            if belongs_to_source(candidate) or available(candidate):
                return candidate

    def _on_file_selected(self, index: int):
        path = self._file_queue.files[index]
        if self._open_path == path:
            return
        self._remember_open_result()
        self._open_path = path
        self._audio.set_source(path)
        result = self._current_results.get(path)
        entry = self._queue_entries.get(path)
        completion = entry.completion if entry is not None else None
        if result is None and completion is not None:
            try:
                if not completion.is_current(path):
                    raise OSError("Исходник или экспорт изменился.")
                result = self._saved_editor_result(path, completion.source)
                if result is None:
                    result = load_json_result(completion.json_path)
                self._current_results[path] = result
                self._result_sources[path] = completion.source
            except (OSError, ValueError, TypeError, KeyError) as exc:
                logger.warning("Не удалось открыть сохранённый результат для %s: %s", path.name, exc)
                self._queue_entries[path] = queue_state.QueueEntry(path)
                self._save_queue()
                self._file_queue.set_status(index, FileStatus.PENDING)
        if result is not None:
            self._show_result(path, result)
        else:
            self._show_file_status(self._file_queue.statuses[index])

    def _persist_worker_error(self, _worker_index: int, error: str):
        worker = self._worker
        try:
            if self._speaker_jobs is not None:
                self._on_speaker_error(self._active_index, error)
            else:
                self._on_file_error(self._active_index, error)
        finally:
            if worker is not None:
                worker.acknowledge_result()

    def _persist_worker_memory_error(self, _worker_index: int, reason: str,
                                     source_before: queue_state.FileFingerprint | None):
        worker = self._worker
        try:
            if self._speaker_jobs is not None:
                self._on_speaker_error(self._active_index, reason)
            else:
                path = self._active_path
                self._deferred_active_path = path
                self._record_issue(self._active_index, reason, source_before, deferred=True)
                if path in self._memory_deferrals:
                    self._memory_deferrals[path] += 1
                self._save_queue()
        finally:
            if worker is not None:
                worker.acknowledge_result()

    def _on_file_error(self, index: int, error: str):
        path = self._file_queue.files[index]
        stamp = self._active_source if path == self._active_path else queue_state.file_fingerprint(path)
        self._record_issue(index, error, stamp)
        self._save_queue()
        self._queue_errors.append(f"«{path.name}»:\n{error}")

    def _record_issue(self, index: int, reason: str, stamp: queue_state.FileFingerprint | None,
                      *, deferred: bool = False):
        path = self._file_queue.files[index]
        issue = queue_state.QueueIssue(stamp, reason, deferred)
        current = issue.is_current(path)
        self._pending_completions.discard(path)
        if self._run_paths is not None:
            if current and deferred and path in self._run_paths:
                self._memory_deferrals.setdefault(path, 0)
            self._run_paths.discard(path)
        if current:
            self._queue_entries[path] = queue_state.QueueEntry(path, issue=issue)
            self._set_file_status(index, FileStatus.DEFERRED if deferred else FileStatus.ERROR, reason=reason)
        else:
            self._queue_entries[path] = queue_state.QueueEntry(path)
            self._set_file_status(index, FileStatus.PENDING)
        if deferred:
            logger.info("Отложен «%s»: %s", path.name, reason)

    def _restore_speaker_status(self, index: int):
        path = self._file_queue.files[index]
        completion = self._queue_entries[path].completion
        if completion is not None:
            self._set_file_status(index, self._completed_status(path, completion))

    def _on_speaker_error(self, index: int, error: str):
        self._restore_speaker_status(index)
        name = self._file_queue.files[index].name
        self._queue_errors.append(f"«{name}»:\n{error}")

    def _on_queue_finished(self):
        self._memory_timer.stop()
        worker = self._worker
        stopped = worker is not None and worker.stop_requested
        pause_requested = worker is not None and worker.pause_after_current
        self._worker = None
        if worker is not None:
            worker.deleteLater()
        if self._speaker_jobs is not None:
            self._on_speaker_pass_finished(stopped, pause_requested)
            return
        if self._active_path is not None:
            status = self._file_queue.statuses[self._active_index]
            if stopped and status == FileStatus.PROCESSING:
                self._set_file_status(self._active_index, FileStatus.PENDING)
            elif status not in (FileStatus.PENDING, FileStatus.UNSAVED):
                self._run_paths.discard(self._active_path)
        self._active_path = None
        self._active_index = -1
        self._active_source = None
        remaining = self._waiting_indices()
        memory_pause = False
        if not (stopped or self._queue_unsaved or self._close_after_queue):
            if remaining:
                index = self._admit_next(remaining)
                if index is not None:
                    self._start_file(self._file_queue.files[index])
                    return
            self._resume_first_path = self._deferred_active_path
            waiting_for_memory = self._memory_resume_indices()
            memory_pause = bool(waiting_for_memory) and not self._queue_unsaved
            if memory_pause:
                self._resume_first_path = self._file_queue.files[waiting_for_memory[0]]

        self._queue_paused = memory_pause or (bool(remaining) and stopped)
        if not self._queue_paused:
            self._run_paths = None
            self._resume_first_path = None
        if not memory_pause:
            self._pass_config = None
        self._set_running(False)
        self._update_scheduling_controls()

        statuses = self._file_queue.statuses
        total = len(statuses)
        done = statuses.count(FileStatus.DONE)
        text_ready = statuses.count(FileStatus.TEXT_READY)
        no_speech = statuses.count(FileStatus.NO_SPEECH)
        errors = statuses.count(FileStatus.ERROR)
        deferred = statuses.count(FileStatus.DEFERRED)
        paused = (pause_requested or memory_pause) and self._queue_paused and not self._queue_unsaved
        ok = ((not stopped or pause_requested and not remaining) and not self._queue_unsaved
              and errors == 0 and deferred == 0)
        notes = ""
        if not paused and not remaining and not stopped and not self._queue_unsaved:
            if deferred and errors:
                notes = "Обработка завершена · есть сбои и отложенные файлы"
            elif deferred:
                notes = "Обработка завершена · есть отложенные файлы"
            elif errors:
                notes = "Обработка завершена · есть ошибки"
        if memory_pause:
            self._begin_memory_resume("Ожидаю проверки памяти и длительности")
        else:
            self._progress_card.finish(ok=ok, paused=paused, completion_note=notes)

        summary = f"Итог: {done + text_ready + no_speech} из {total} обработано"
        if text_ready:
            summary += f", текст готов: {text_ready}"
        if no_speech:
            summary += f", речь не обнаружена: {no_speech}"
        if errors:
            summary += f", ошибок: {errors}"
        if deferred:
            summary += f", отложено: {deferred}"
        if self._queue_unsaved:
            summary += ", очередь не сохранена"
        if memory_pause:
            summary += f" · Автоматическое ожидание: {len(waiting_for_memory)}"
        elif paused:
            summary += f" · На паузе, ожидают: {len(remaining)}"
        elif stopped and not pause_requested:
            summary += " (остановлено)"
        self._log_panel.append_log("\n" + summary)
        self._toast(summary)
        logger.info(summary)

        if not memory_pause:
            self._after_pass()

    def _on_speaker_pass_finished(self, stopped: bool, pause_requested: bool):
        if self._file_queue.statuses[self._active_index] == FileStatus.PROCESSING:
            self._restore_speaker_status(self._active_index)
        self._active_path = None
        self._active_index = -1
        self._active_source = None
        remaining = len(self._speaker_jobs)
        if remaining and not (stopped or self._queue_unsaved or self._close_after_queue):
            next_path = next(iter(self._speaker_jobs))
            if self._speaker_jobs[next_path].single_speaker:
                self._start_file(next_path)
                return
            files = self._file_queue.files
            indices = [i for i, path in enumerate(files) if path in self._speaker_jobs]
            index, deferred = self._memory_candidate(indices, diarize_only=True)
            if index is not None:
                for skipped, reason in deferred:
                    path = files[skipped]
                    self._speaker_jobs.pop(path, None)
                    self._queue_errors.append(f"«{path.name}» · разметка отложена:\n{reason}")
                self._start_file(files[index])
                return
            self._queue_warnings.append(
                "Проверка памяти или длительности остановила дальнейшую разметку. "
                "Готовый текст сохранён. Выберите оставшиеся записи и повторите разметку."
            )
            stopped = True

        self._speaker_jobs = None
        self._pass_config = None
        self._set_running(False)
        self._update_scheduling_controls()
        completed = not stopped or pause_requested and not remaining
        self._progress_card.finish(ok=completed and not self._queue_unsaved and not self._queue_errors)
        summary = f"Разметка спикеров сохранена: {self._speakers_saved}"
        if self._queue_errors:
            summary += f", ошибок: {len(self._queue_errors)}"
        if stopped and not completed:
            summary += " · остановлено"
        self._toast(summary)
        logger.info(summary)
        self._after_pass(speaker_only=True)

    def _after_pass(self, *, speaker_only: bool = False):
        if self._close_after_queue:
            self._close_after_queue = False
            QTimer.singleShot(0, self.close)
            return

        if self._queue_errors:
            retry_hint = ("Повторите разметку для нужных записей. Готовый текст сохранён." if speaker_only else
                          "Можно выбрать записи флажками или нажать «Повторить все сбои».")
            unique = list(dict.fromkeys(self._queue_errors))
            QMessageBox.critical(
                self, "Не удалось обработать",
                "\n\n".join(unique)
                + "\n\nПодробности — в «Журнале» внизу окна.\n" + retry_hint,
            )
            self._queue_errors.clear()

        if self._queue_warnings:
            unique = list(dict.fromkeys(self._queue_warnings))
            QMessageBox.warning(self, "Предупреждение", "\n".join(unique))
            self._queue_warnings.clear()

        self._update_retry_btn()
        # Release the cached models after a period of inactivity.
        self._idle_timer.start(_IDLE_UNLOAD_MS)

    # ---------------------------------------------------------------- export
    def _selected_formats(self) -> list[str]:
        return [fmt for fmt, cb in self._format_checks.items() if cb.isChecked()]

    def _on_save_result(self):
        self._result_editor.flush_edit()
        path = self._open_path
        result = self._result_editor.get_edited_result()
        if path not in self._queue_entries or result is None:
            return
        stamp = self._result_sources.get(path)
        try:
            if stamp is None or queue_state.file_fingerprint(path) != stamp:
                raise OSError("Исходный файл изменился. Правки остались в редакторе и доступны для экспорта.")
            destination = queue_state.saved_result_path(path, stamp)
            export_json(result, destination, source_path=path)
            completion = self._queue_entries[path].completion
            needs_receipt = (completion is None or completion.json_path == destination
                             or not completion.is_current(path))
            if needs_receipt:
                completion = queue_state.record_completion(
                    path, stamp, {"json": destination}, no_speech=result.no_speech,
                )
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.critical(self, "Не удалось сохранить правки", str(exc))
            return
        self._current_results[path] = result
        self._dirty_paths.discard(path)
        self._result_editor.set_dirty(False)
        self._save_result_btn.setEnabled(False)
        index = self._active_result_index
        if needs_receipt:
            self._record_saved_result(index, path, completion)
        elif path not in self._pending_completions:
            self._set_file_status(index, self._completed_status(path, completion))
        self._toast("Правки сохранены в редакторе")

    def _on_export_all(self):
        self._result_editor.flush_edit()
        result = self._result_editor.get_edited_result()
        path = self._open_path
        if result is None or path not in self._queue_entries:
            return

        formats = self._selected_formats()
        if not formats:
            self._toast("Выберите хотя бы один формат")
            return

        cfg = _load_config()
        output_dir = Path(cfg.get("output_dir", str(DEFAULTS["output_dir"]))).resolve()
        stem = self._output_stem(path, output_dir)
        completion = self._queue_entries[path].completion
        refresh_receipt = (completion is not None and completion.json_path.parent == output_dir
                           and completion.is_current(path))
        logger.info("Экспорт «%s»: форматы=%s -> %s", stem, ", ".join(formats), output_dir)

        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            for fmt in formats:
                destination = output_dir / f"{stem}.{fmt}"
                if fmt == "json":
                    if path in self._dirty_paths and completion is not None and destination == completion.json_path:
                        # Portable export must leave the canonical result untouched.
                        for attempt in count(1):
                            candidate = output_dir / f"{stem}.export-{attempt}.json"
                            if not candidate.exists():
                                destination = candidate
                                self._log_panel.append_log(f"JSON экспортирован отдельно: {candidate.name}")
                                break
                    export_json(result, destination, source_path=path)
                else:
                    _EXPORT_FUNCS[fmt](result, destination)
            if refresh_receipt:
                outputs = {key: value[0] for key, value in completion.outputs.items()}
                no_speech = (result.no_speech if "json" in formats and path not in self._dirty_paths
                             else completion.no_speech)
                refreshed = queue_state.record_completion(
                    path, completion.source, outputs, no_speech=no_speech,
                )
                self._record_saved_result(self._active_result_index, path, refreshed)
            self._current_results[path] = result
            self._success_toast.show_message(
                "Экспортировано",
                f"{', '.join(f.upper() for f in formats)}\n→ {output_dir}",
            )
            self._export_status.setText(f"Сохранено в {output_dir}")
            QTimer.singleShot(4000, lambda: self._export_status.setText(""))
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка экспорта", str(exc))

    def _on_copy(self):
        text = self._result_editor.as_plain_text()
        if text:
            QApplication.clipboard().setText(text)
            self._toast("Транскрипт скопирован в буфер обмена")

    def _on_open_output_dir(self):
        cfg = _load_config()
        output_dir = Path(cfg.get("output_dir", str(DEFAULTS["output_dir"])))
        output_dir.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(output_dir)))

    def _on_collect_diagnostics(self):
        logger.info("Сбор диагностики по запросу пользователя")
        cfg = _load_config()
        out_dir = Path(cfg.get("output_dir", str(DEFAULTS["output_dir"])))
        default_path = str(out_dir / diagnostics.default_zip_name())
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить диагностику", default_path, "Zip (*.zip)"
        )
        if not path:
            return
        try:
            dest = diagnostics.build_diagnostics_zip(Path(path))
            self._success_toast.show_message("Диагностика собрана", f"→ {dest}")
            logger.info("Диагностика сохранена: %s", dest)
        except Exception as exc:
            logger.error("Не удалось собрать диагностику: %s", exc, exc_info=True)
            QMessageBox.critical(
                self, "Ошибка", f"Не удалось собрать диагностику:\n{exc}"
            )

    def _toast(self, text: str):
        self._export_status.setText(text)
        QTimer.singleShot(4000, lambda: self._export_status.setText(""))

    # -------------------------------------------------------------- run state
    def _set_running(self, running: bool):
        self._start_btn.setEnabled(not running)
        self._retry_btn.setEnabled(not running)
        self._retry_selected_btn.setEnabled(not running)
        self._file_queue.set_enabled(not running)
        for w in (self._model, self._lang, self._batch, self._archive_mode, self._settings_btn):
            w.setEnabled(not running)
        self._device.setEnabled(not running and not self._background_cpu)
        self._compute.setEnabled(not running and not self._background_cpu)
        self._update_speaker_enabled()
        self._update_speaker_controls()
        self._update_retry_btn()
        if not running:
            self._update_start_btn()

    def _update_start_btn(self):
        self._start_btn.setEnabled(bool(self._file_queue.files) and self._worker is None
                                   and not self._queue_unsaved)
        has_completed = any(status in _FINISHED_STATUSES for status in self._file_queue.statuses)
        self._start_btn.setText("Продолжить" if has_completed or self._queue_paused else "Запустить очередь")
        self._start_btn.setToolTip("Обработать ожидающие записи в очереди")

    def _update_retry_btn(self):
        available = self._worker is None and not self._queue_unsaved
        retry = len(self._file_queue.retry_indices())
        marked = len(self._checked_retry_indices())
        self._retry_btn.setText(f"Повторить сбои ({retry})")
        self._retry_selected_btn.setText(f"Запустить отмеченные ({marked})")
        self._retry_btn.setVisible(available and retry > 0)
        self._retry_selected_btn.setVisible(available and marked > 0)

    def closeEvent(self, event):
        if self._worker is not None:
            event.ignore()
            if self._close_after_queue:
                return
            reply = QMessageBox.question(
                self, "Идёт обработка",
                "Дождаться завершения и сохранения текущего файла, затем закрыть Стенограф?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                if self._worker is not None:
                    self._close_after_queue = True
                    if not self._worker.stop_requested or self._worker.pause_after_current:
                        self._on_stop_after_current()
                else:
                    QTimer.singleShot(0, self.close)
            return
        if not self._confirm_discard(self._file_queue.files, "Выйти"):
            event.ignore()
            return
        if self._queue_unsaved and not self._save_queue():
            reply = QMessageBox.question(
                self, "Очередь не сохранена",
                "Готовые файлы экспорта останутся на диске. Выйти без сохранения очереди?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        self._stop_memory_resume()
        self._idle_timer.stop()
        self._save_splitter_state()
        self._audio.stop()
        self._unload_engine()
        event.accept()

    def _layout_splitters(self):
        return (
            ("workspace_splitter_state", self._workspace_splitter),
            ("queue_splitter_state", self._queue_splitter),
            ("media_splitter_state", getattr(self, "_media_splitter", None)),
        )

    def _restore_splitter_state(self):
        cfg = _load_config()
        for key, splitter in self._layout_splitters():
            state = cfg.get(key)
            if splitter is not None and isinstance(state, str):
                try:
                    splitter.restoreState(QByteArray.fromBase64(state.encode("ascii")))
                except UnicodeEncodeError:
                    logger.debug("Не удалось восстановить размеры панели: %s", key)
        self._queue_toggle.setChecked(cfg.get("queue_panel_visible") is not False)

    def _save_splitter_state(self):
        cfg = _load_config()
        for key, splitter in self._layout_splitters():
            if splitter is not None:
                cfg[key] = bytes(splitter.saveState().toBase64()).decode("ascii")
        cfg["queue_panel_visible"] = self._queue_toggle.isChecked()
        _save_config(cfg)
