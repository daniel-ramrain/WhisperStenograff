"""Main application window."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl, QByteArray
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QApplication,
    QPushButton, QMessageBox, QLabel, QSpinBox, QCheckBox, QComboBox, QFrame,
    QScrollArea, QSplitter, QFileDialog,
)

from transcribe import TranscribeConfig, TranscribeResult, TranscribeEngine, overall_progress
from ui.file_queue import FileQueuePanel, FileStatus
from ui.log_panel import LogPanel
from ui.collapsible import CollapsibleSection
from ui.progress_card import ProgressCard
from ui.audio_player import AudioPlayer
from ui.result_editor import ResultEditor
from ui.settings_dialog import (
    SettingsDialog, CONFIG_PATH, DEFAULTS, MODEL_CHOICES,
)
from ui.worker import TranscribeWorker
from ui.exporters import (
    export_all, export_txt, export_srt, export_docx, export_json,
)
from ui import queue_state
from ui import diagnostics
from ui.hardware import get_memory_info, assess_config, format_memory_summary
from ui.toast import SuccessToast

logger = logging.getLogger(__name__)

# Free the cached models after this much idle time so an open-but-unused window
# does not keep several GB of VRAM/RAM reserved.
_IDLE_UNLOAD_MS = 5 * 60 * 1000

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
        self._current_results: dict[int, TranscribeResult] = {}
        self._active_result_index: int = -1
        self._queue_warnings: list[str] = []
        self._queue_errors: list[str] = []
        self._file_start_time: float = 0.0
        self._active_index: int = -1
        self._loading: bool = False

        # Idle timer that frees the cached models after inactivity.
        self._idle_timer = QTimer(self)
        self._idle_timer.setSingleShot(True)
        self._idle_timer.timeout.connect(self._unload_engine)

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        root.addWidget(self._build_left_panel())
        root.addWidget(self._build_right_panel(), stretch=1)

        root_logger = logging.getLogger()
        root_logger.addHandler(self._log_panel.log_handler)
        root_logger.setLevel(logging.INFO)

        self._file_queue.files_changed.connect(self._update_start_btn)
        self._file_queue.files_changed.connect(self._on_files_changed)
        self._file_queue.file_selected.connect(self._on_file_selected)
        self._result_editor.seek_requested.connect(self._audio.play_from)
        self._audio.position_changed.connect(self._result_editor.highlight_at)
        self._progress_card.cancel_requested.connect(self._on_stop)

        self._update_start_btn()
        self._apply_saved_config()
        # The queue is intentionally NOT restored between sessions — the app
        # always starts with an empty queue. Drop any leftover saved state.
        queue_state.clear_queue()

        self._success_toast = SuccessToast(self)

    def _on_files_changed(self):
        self._update_retry_btn()

    # ------------------------------------------------------------- UI build
    def _build_left_panel(self) -> QWidget:
        left = QWidget()
        left.setFixedWidth(360)
        layout = QVBoxLayout(left)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        self._file_queue = FileQueuePanel()
        layout.addWidget(self._file_queue, stretch=1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(self._build_settings_panel())
        layout.addWidget(scroll, stretch=1)

        settings_btn = QPushButton("Дополнительно (токен, папка вывода)")
        settings_btn.clicked.connect(self._on_open_settings)
        layout.addWidget(settings_btn)

        self._start_btn = QPushButton("Запустить")
        self._start_btn.setObjectName("startBtn")
        self._start_btn.clicked.connect(self._on_start)
        layout.addWidget(self._start_btn)

        self._retry_btn = QPushButton("Повторить ошибки")
        self._retry_btn.clicked.connect(self._on_retry_failed)
        self._retry_btn.setVisible(False)
        layout.addWidget(self._retry_btn)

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

        # --- Model ---
        self._model = QComboBox()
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
        self._lang = QComboBox()
        self._lang.addItems(["ru", "en", "de", "fr", "es", "zh", "ja", "ko", "uk", "ar"])
        self._lang.setEditable(True)
        self._lang.currentTextChanged.connect(self._persist_quick)
        self._add_field(
            col, "Язык речи",
            self._lang,
            "Язык в файле (код: ru, en, de…). Можно вписать свой.",
        )

        # --- Device ---
        self._device = QComboBox()
        self._device.addItems(["cuda", "cpu"])
        self._device.currentTextChanged.connect(self._persist_quick)
        self._add_field(
            col, "Устройство",
            self._device,
            "cuda — видеокарта NVIDIA (быстро, нужна поддержка CUDA). "
            "cpu — без GPU: работает везде, но в разы медленнее.",
        )

        # --- Precision ---
        self._compute = QComboBox()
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
        self._batch = QSpinBox()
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

        sp_row = QHBoxLayout()
        sp_row.setContentsMargins(0, 0, 0, 0)
        sp_row.addWidget(QLabel("Спикеры:"))
        self._auto_speakers = QCheckBox("Авто")
        self._auto_speakers.setChecked(True)
        self._auto_speakers.toggled.connect(self._on_auto_speakers)
        sp_row.addWidget(self._auto_speakers)
        self._q_speakers = QSpinBox()
        self._q_speakers.setRange(1, 20)
        self._q_speakers.setValue(2)
        self._q_speakers.setEnabled(False)
        self._q_speakers.valueChanged.connect(self._persist_quick)
        sp_row.addWidget(self._q_speakers)
        sp_row.addStretch()
        col.addLayout(sp_row)

        diar_hint = QLabel(
            "Кто что сказал. Нужен бесплатный токен Hugging Face "
            "(вкладка «Дополнительно»). «Авто» — определить число спикеров само, "
            "или задайте точное число."
        )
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
            self._media_splitter.setStyleSheet(
                "QSplitter::handle { background-color: #313244; border-radius: 3px; }"
                "QSplitter::handle:hover { background-color: #585b70; }"
            )
            self._restore_splitter_state()
            layout.addWidget(self._media_splitter, stretch=1)
        else:
            layout.addWidget(self._result_editor, stretch=1)

        layout.addWidget(self._build_export_bar())

        self._log_panel = LogPanel()
        self._log_section = CollapsibleSection("Журнал", self._log_panel, collapsed=True)
        layout.addWidget(self._log_section)

        return right

    def _build_export_bar(self) -> QWidget:
        bar = QFrame()
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self._format_checks: dict[str, QCheckBox] = {}
        for fmt in ("txt", "srt", "docx", "json"):
            cb = QCheckBox(fmt.upper())
            cb.setChecked(True)
            self._format_checks[fmt] = cb
            layout.addWidget(cb)

        self._export_status = QLabel("")
        self._export_status.setObjectName("subtext")
        layout.addWidget(self._export_status, stretch=1)

        self._copy_btn = QPushButton("Копировать")
        self._copy_btn.setEnabled(False)
        self._copy_btn.clicked.connect(self._on_copy)
        layout.addWidget(self._copy_btn)

        self._diag_btn = QPushButton("Диагностика")
        self._diag_btn.setToolTip("Собрать логи и сведения о системе в zip "
                                  "для отчёта о проблеме")
        self._diag_btn.clicked.connect(self._on_collect_diagnostics)
        layout.addWidget(self._diag_btn)

        self._open_dir_btn = QPushButton("Открыть папку")
        self._open_dir_btn.clicked.connect(self._on_open_output_dir)
        layout.addWidget(self._open_dir_btn)

        self._export_all_btn = QPushButton("Экспортировать")
        self._export_all_btn.setObjectName("exportBtn")
        self._export_all_btn.setEnabled(False)
        self._export_all_btn.clicked.connect(self._on_export_all)
        layout.addWidget(self._export_all_btn)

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
        speakers = cfg.get("speakers", 0)
        if speakers and speakers > 0:
            self._auto_speakers.setChecked(False)
            self._q_speakers.setValue(speakers)
        else:
            self._auto_speakers.setChecked(True)
        self._loading = False
        self._update_speaker_enabled()

    def _persist_quick(self, *_):
        if getattr(self, "_loading", False):
            return
        cfg = _load_config()
        cfg["model"] = self._model.currentData()
        cfg["language"] = self._lang.currentText().strip() or "ru"
        cfg["device"] = self._device.currentText()
        cfg["compute_type"] = self._compute.currentText()
        cfg["batch_size"] = self._batch.value()
        cfg["diarize"] = self._diarize_check.isChecked()
        cfg["speakers"] = (
            0 if self._auto_speakers.isChecked() else self._q_speakers.value()
        )
        _save_config(cfg)

    def _on_diarize_toggled(self, _checked: bool):
        self._update_speaker_enabled()
        self._persist_quick()

    def _on_auto_speakers(self, _checked: bool):
        self._update_speaker_enabled()
        self._persist_quick()

    def _update_speaker_enabled(self):
        on = self._diarize_check.isChecked()
        self._auto_speakers.setEnabled(on)
        self._q_speakers.setEnabled(on and not self._auto_speakers.isChecked())

    def _build_config(self) -> TranscribeConfig:
        cfg = _load_config()  # hf_token and output_dir still live in the dialog
        num_speakers = None if self._auto_speakers.isChecked() else self._q_speakers.value()
        return TranscribeConfig(
            model_name=self._model.currentData(),
            language=self._lang.currentText().strip() or "ru",
            device=self._device.currentText(),
            compute_type=self._compute.currentText(),
            batch_size=self._batch.value(),
            num_speakers=num_speakers,
            diarize=self._diarize_check.isChecked(),
            hf_token=cfg.get("hf_token") or None,
            output_dir=Path(cfg.get("output_dir", str(DEFAULTS["output_dir"]))),
        )

    def _on_open_settings(self):
        dlg = SettingsDialog(self)
        if dlg.exec():
            self._apply_saved_config()

    # --------------------------------------------------------------- run flow
    def _on_start(self):
        files = self._file_queue.files
        if not files:
            return
        logger.info("Пользователь нажал «Запустить»: файлов в очереди=%d", len(files))
        if not self._preflight_ok():
            logger.info("Запуск отменён на pre-flight проверке памяти")
            return

        self._current_results.clear()
        self._queue_warnings.clear()
        self._queue_errors.clear()
        self._active_result_index = -1
        self._result_editor.clear()
        self._log_panel.clear()
        self._audio.set_source(None)
        self._file_queue.set_all_pending()
        self._progress_card.reset()

        self._start_pass(self._file_queue.pending_indices())

    def _start_pass(self, indices: list[int]):
        """Process the given file indices with the shared, persistent engine."""
        indices = [i for i in indices if 0 <= i < len(self._file_queue.files)]
        if not indices:
            return

        self._idle_timer.stop()
        config = self._build_config()
        config.output_dir.mkdir(parents=True, exist_ok=True)
        self._file_queue.reset_to_pending(indices)
        self._retry_btn.setVisible(False)
        self._progress_card.start_run()
        self._set_running(True)

        engine = self._ensure_engine()
        self._worker = TranscribeWorker(self)
        self._worker.setup(self._file_queue.files, config,
                           indices=indices, engine=engine)
        self._worker.log_message.connect(self._log_panel.append_log)
        self._worker.progress.connect(self._on_progress)
        self._worker.file_started.connect(self._on_file_started)
        self._worker.file_finished.connect(self._on_file_finished)
        self._worker.file_error.connect(self._on_file_error)
        self._worker.queue_finished.connect(self._on_queue_finished)
        self._worker.start()

    def _on_retry_failed(self):
        failed = self._file_queue.failed_indices()
        if not failed:
            return
        self._queue_errors.clear()
        self._log_panel.append_log(
            f"\nПовтор только упавших файлов: {len(failed)} шт."
        )
        self._start_pass(failed)

    # ---------------------------------------------------------- pre-flight
    def _preflight_ok(self) -> bool:
        """Warn (and offer a safer config) if the run is likely to run OOM.

        Returns True if the run should proceed. A quality-reducing downgrade is
        applied only when the user explicitly confirms it here.
        """
        cfg = _load_config()
        mem = get_memory_info()
        logger.info("Оборудование: %s", format_memory_summary(mem))
        rec = assess_config(cfg, mem)
        if rec.fits:
            return True

        lines = ["Похоже, выбранных настроек не хватит для этого запуска:\n"]
        lines += [f"  • {r}" for r in rec.reasons]

        sugg = rec.suggestion or {}
        change_text = self._describe_overrides(sugg)
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Может не хватить памяти")
        if change_text:
            lines.append("\nРекомендуемые изменения (понизят нагрузку):")
            lines.append(f"  → {change_text}")
            apply_btn = box.addButton("Применить рекомендованное",
                                      QMessageBox.ButtonRole.AcceptRole)
        else:
            apply_btn = None
        run_btn = box.addButton("Запустить как есть",
                                QMessageBox.ButtonRole.DestructiveRole)
        cancel_btn = box.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
        box.setText("\n".join(lines))
        box.exec()

        clicked = box.clickedButton()
        if clicked is cancel_btn:
            return False
        if apply_btn is not None and clicked is apply_btn:
            self._apply_overrides(sugg)
            return True
        # "Run as is" — respect the user's explicit choice.
        logger.info("Пользователь запустил с настройками, превышающими бюджет "
                    "памяти (~%.1f ГБ нужно, ~%.1f ГБ доступно)",
                    rec.needed_gb, rec.budget_gb)
        return True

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

    def _on_stop(self):
        if self._worker:
            self._worker.request_stop()
            self._progress_card.set_stopping()

    def _on_progress(self, step_name: str, progress: float, msg: str):
        overall = overall_progress(step_name, progress)
        eta = None
        if overall > 0.02:
            elapsed = time.time() - self._file_start_time
            eta = max(0.0, elapsed / overall - elapsed)
        self._progress_card.set_overall(int(overall * 100), eta)
        self._progress_card.set_stage(step_name, _STEP_LABELS.get(step_name, msg))
        if self._active_index >= 0:
            self._file_queue.set_progress(self._active_index, overall)

    def _on_file_started(self, index: int, filename: str):
        self._active_index = index
        self._file_start_time = time.time()
        self._file_queue.set_status(index, FileStatus.PROCESSING)
        total = len(self._file_queue.files)
        self._progress_card.set_file(filename, index, total)

    def _on_file_finished(self, index: int, result: TranscribeResult):
        self._file_queue.set_status(index, FileStatus.DONE)
        self._file_queue.set_progress(index, 1.0)
        self._current_results[index] = result
        self._show_result(index, result)
        if result.warnings:
            self._queue_warnings.extend(result.warnings)
        self._auto_export(index, result)

    def _show_result(self, index: int, result: TranscribeResult):
        self._active_result_index = index
        self._result_editor.load_result(result)
        files = self._file_queue.files
        if 0 <= index < len(files):
            self._audio.set_source(files[index])
        self._export_all_btn.setEnabled(True)
        self._copy_btn.setEnabled(True)

    def _auto_export(self, index: int, result: TranscribeResult):
        files = self._file_queue.files
        if index >= len(files):
            return
        cfg = _load_config()
        output_dir = Path(cfg.get("output_dir", str(DEFAULTS["output_dir"])))
        stem = files[index].stem
        try:
            export_all(result, output_dir, stem)
            self._log_panel.append_log(f"  Сохранено: {output_dir / stem}.*")
        except Exception as exc:
            self._log_panel.append_log(f"  Не удалось сохранить {stem}: {exc}")

    def _on_file_selected(self, index: int):
        result = self._current_results.get(index)
        if result is not None:
            self._show_result(index, result)
            return
        # No transcript yet — still let the user preview/scrub the media
        # (handy for checking video files before or during transcription).
        files = self._file_queue.files
        if 0 <= index < len(files):
            self._audio.set_source(files[index])

    def _on_file_error(self, index: int, error: str):
        self._file_queue.set_status(index, FileStatus.ERROR)
        files = self._file_queue.files
        name = files[index].name if 0 <= index < len(files) else f"#{index + 1}"
        self._queue_errors.append(f"«{name}»:\n{error}")

    def _on_queue_finished(self):
        stopped = self._worker is not None and self._worker._stop_requested

        # Files added to the queue while this pass was running are still PENDING.
        # Drain them in a follow-up pass so "add files during work" actually does
        # something useful.
        if not stopped:
            remaining = self._file_queue.pending_indices()
            if remaining:
                self._log_panel.append_log(
                    f"\nВ очереди появились новые файлы ({len(remaining)}) — "
                    "продолжаю обработку."
                )
                self._start_pass(remaining)
                return

        self._set_running(False)

        statuses = self._file_queue.statuses
        total = len(statuses)
        done = sum(1 for s in statuses if s == FileStatus.DONE)
        errors = sum(1 for s in statuses if s == FileStatus.ERROR)
        ok = not stopped and errors == 0
        self._progress_card.finish(ok=ok)

        summary = f"Итог: {done} из {total} готово"
        if errors:
            summary += f", ошибок: {errors}"
        if stopped:
            summary += " (остановлено)"
        self._log_panel.append_log("\n" + summary)
        self._toast(summary)
        logger.info(summary)

        if self._queue_errors:
            unique = list(dict.fromkeys(self._queue_errors))
            QMessageBox.critical(
                self, "Не удалось обработать",
                "\n\n".join(unique)
                + "\n\nПодробности — в «Журнале» внизу окна.\n"
                "Можно повторить только упавшие файлы кнопкой "
                "«Повторить ошибки».",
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

    def _on_export_all(self):
        result = self._result_editor.get_edited_result()
        if not result or self._active_result_index < 0:
            return
        files = self._file_queue.files
        if self._active_result_index >= len(files):
            return

        formats = self._selected_formats()
        if not formats:
            self._toast("Выберите хотя бы один формат")
            return

        stem = files[self._active_result_index].stem
        cfg = _load_config()
        output_dir = Path(cfg.get("output_dir", str(DEFAULTS["output_dir"])))
        output_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Экспорт «%s»: форматы=%s -> %s", stem,
                    ", ".join(formats), output_dir)

        try:
            for fmt in formats:
                ext = "docx" if fmt == "docx" else fmt
                _EXPORT_FUNCS[fmt](result, output_dir / f"{stem}.{ext}")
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
        self._file_queue.set_enabled(not running)
        for w in (self._model, self._lang, self._device, self._compute,
                  self._batch, self._diarize_check):
            w.setEnabled(not running)
        if running:
            self._auto_speakers.setEnabled(False)
            self._q_speakers.setEnabled(False)
            self._retry_btn.setVisible(False)
        else:
            self._update_speaker_enabled()

    def _update_start_btn(self):
        running = self._worker is not None and self._worker.isRunning()
        self._start_btn.setEnabled(len(self._file_queue.files) > 0 and not running)

    def _update_retry_btn(self):
        running = self._worker is not None and self._worker.isRunning()
        has_failures = bool(self._file_queue.failed_indices())
        self._retry_btn.setVisible(has_failures and not running)

    def closeEvent(self, event):
        if self._worker and self._worker.isRunning():
            reply = QMessageBox.question(
                self, "Идёт обработка",
                "Транскрибация ещё выполняется. Прервать и выйти?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self._worker.request_stop()
            if not self._worker.wait(10000):
                self._worker.terminate()
                self._worker.wait(2000)
        # Free all models/memory on close (queue is not persisted).
        self._idle_timer.stop()
        self._save_splitter_state()
        self._audio.stop()
        self._unload_engine()
        event.accept()

    def _restore_splitter_state(self):
        """Re-apply the transcript/video divider position from last session."""
        state = _load_config().get("media_splitter_state")
        if not state:
            return
        try:
            self._media_splitter.restoreState(
                QByteArray.fromBase64(state.encode("ascii"))
            )
        except Exception as exc:
            logger.debug("Не удалось восстановить размеры панелей: %s", exc)

    def _save_splitter_state(self):
        if not hasattr(self, "_media_splitter"):
            return
        try:
            state = bytes(
                self._media_splitter.saveState().toBase64()
            ).decode("ascii")
            cfg = _load_config()
            cfg["media_splitter_state"] = state
            _save_config(cfg)
        except Exception as exc:
            logger.debug("Не удалось сохранить размеры панелей: %s", exc)
