"""Main application window."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QApplication,
    QPushButton, QMessageBox, QLabel, QSpinBox, QCheckBox, QButtonGroup, QFrame,
)

from transcribe import TranscribeConfig, TranscribeResult, overall_progress
from ui.file_queue import FileQueuePanel, FileStatus
from ui.log_panel import LogPanel
from ui.collapsible import CollapsibleSection
from ui.progress_card import ProgressCard
from ui.audio_player import AudioPlayer
from ui.result_editor import ResultEditor
from ui.settings_dialog import (
    SettingsDialog, CONFIG_PATH, DEFAULTS, PRESETS, PRESET_LABELS, PRESET_ORDER,
    preset_from_config,
)
from ui.worker import TranscribeWorker
from ui.exporters import (
    export_all, export_txt, export_srt, export_docx, export_json,
)

logger = logging.getLogger(__name__)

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
        self._current_results: dict[int, TranscribeResult] = {}
        self._active_result_index: int = -1
        self._queue_warnings: list[str] = []
        self._queue_errors: list[str] = []
        self._file_start_time: float = 0.0
        self._active_index: int = -1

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
        self._file_queue.file_selected.connect(self._on_file_selected)
        self._result_editor.seek_requested.connect(self._audio.play_from)
        self._audio.position_changed.connect(self._result_editor.highlight_at)
        self._progress_card.cancel_requested.connect(self._on_stop)

        self._update_start_btn()
        self._apply_saved_config()

    # ------------------------------------------------------------- UI build
    def _build_left_panel(self) -> QWidget:
        left = QWidget()
        left.setFixedWidth(320)
        layout = QVBoxLayout(left)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        self._file_queue = FileQueuePanel()
        layout.addWidget(self._file_queue, stretch=1)

        quick = QWidget()
        ql = QVBoxLayout(quick)
        ql.setContentsMargins(0, 0, 0, 0)
        ql.setSpacing(8)

        ql.addWidget(QLabel("Быстрые настройки"))

        # Presets (segmented, exclusive).
        preset_row = QHBoxLayout()
        preset_row.setSpacing(4)
        self._preset_group = QButtonGroup(self)
        self._preset_group.setExclusive(True)
        self._preset_buttons: dict[str, QPushButton] = {}
        for key in PRESET_ORDER:
            btn = QPushButton(PRESET_LABELS[key])
            btn.setObjectName("presetBtn")
            btn.setCheckable(True)
            btn.clicked.connect(lambda _=False, k=key: self._on_preset_selected(k))
            self._preset_group.addButton(btn)
            self._preset_buttons[key] = btn
            preset_row.addWidget(btn)
        ql.addLayout(preset_row)

        self._preset_hint = QLabel("")
        self._preset_hint.setObjectName("subtext")
        ql.addWidget(self._preset_hint)

        # Speakers.
        sp_row = QHBoxLayout()
        sp_row.addWidget(QLabel("Спикеры:"))
        self._auto_speakers = QCheckBox("Авто")
        self._auto_speakers.setChecked(True)
        self._auto_speakers.toggled.connect(self._on_auto_speakers)
        sp_row.addWidget(self._auto_speakers)
        self._q_speakers = QSpinBox()
        self._q_speakers.setRange(1, 20)
        self._q_speakers.setValue(2)
        self._q_speakers.setEnabled(False)
        sp_row.addWidget(self._q_speakers)
        sp_row.addStretch()
        ql.addLayout(sp_row)

        layout.addWidget(quick)

        settings_btn = QPushButton("Настройки")
        settings_btn.clicked.connect(self._on_open_settings)
        layout.addWidget(settings_btn)

        self._start_btn = QPushButton("Запустить")
        self._start_btn.setObjectName("startBtn")
        self._start_btn.clicked.connect(self._on_start)
        layout.addWidget(self._start_btn)

        return left

    def _build_right_panel(self) -> QWidget:
        right = QWidget()
        layout = QVBoxLayout(right)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        self._progress_card = ProgressCard()
        layout.addWidget(self._progress_card)

        self._result_editor = ResultEditor()
        layout.addWidget(self._result_editor, stretch=1)

        self._audio = AudioPlayer()
        if self._audio.available:
            layout.addWidget(self._audio)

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
        active = preset_from_config(cfg)
        for key, btn in self._preset_buttons.items():
            btn.setChecked(key == active)
        self._preset_hint.setText(
            "" if active else "Свои настройки (заданы в «Настройках»)"
        )
        speakers = cfg.get("speakers", 0)
        if speakers and speakers > 0:
            self._auto_speakers.setChecked(False)
            self._q_speakers.setValue(speakers)
        else:
            self._auto_speakers.setChecked(True)

    def _on_preset_selected(self, key: str):
        cfg = _load_config()
        cfg.update(PRESETS[key])
        cfg["preset"] = key
        _save_config(cfg)
        self._preset_hint.setText("")

    def _on_auto_speakers(self, checked: bool):
        self._q_speakers.setEnabled(not checked)

    def _build_config(self) -> TranscribeConfig:
        cfg = _load_config()
        num_speakers = None if self._auto_speakers.isChecked() else self._q_speakers.value()
        return TranscribeConfig(
            model_name=cfg.get("model", "large-v3"),
            language=cfg.get("language", "ru"),
            device=cfg.get("device", "cuda"),
            compute_type=cfg.get("compute_type", "float16"),
            batch_size=cfg.get("batch_size", 4),
            num_speakers=num_speakers,
            diarize=cfg.get("diarize", True),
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

        config = self._build_config()
        config.output_dir.mkdir(parents=True, exist_ok=True)

        self._current_results.clear()
        self._queue_warnings.clear()
        self._queue_errors.clear()
        self._active_result_index = -1
        self._result_editor.clear()
        self._log_panel.clear()
        self._audio.set_source(None)
        self._file_queue.set_all_pending()
        self._progress_card.reset()
        self._progress_card.start_run()
        self._set_running(True)

        self._worker = TranscribeWorker(self)
        self._worker.setup(files, config)
        self._worker.log_message.connect(self._log_panel.append_log)
        self._worker.progress.connect(self._on_progress)
        self._worker.file_started.connect(self._on_file_started)
        self._worker.file_finished.connect(self._on_file_finished)
        self._worker.file_error.connect(self._on_file_error)
        self._worker.queue_finished.connect(self._on_queue_finished)
        self._worker.start()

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
        self._set_running(False)
        stopped = self._worker is not None and self._worker._stop_requested
        ok = not stopped and not self._queue_errors
        self._progress_card.finish(ok=ok)

        if self._queue_errors:
            unique = list(dict.fromkeys(self._queue_errors))
            QMessageBox.critical(
                self, "Не удалось обработать",
                "\n\n".join(unique)
                + "\n\nПодробности — в «Журнале» внизу окна.",
            )
            self._queue_errors.clear()

        if self._queue_warnings:
            unique = list(dict.fromkeys(self._queue_warnings))
            QMessageBox.warning(self, "Предупреждение", "\n".join(unique))
            self._queue_warnings.clear()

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

        try:
            for fmt in formats:
                ext = "docx" if fmt == "docx" else fmt
                _EXPORT_FUNCS[fmt](result, output_dir / f"{stem}.{ext}")
            self._toast(f"Сохранено в {output_dir} ({', '.join(f.upper() for f in formats)})")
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

    def _toast(self, text: str):
        self._export_status.setText(text)
        QTimer.singleShot(4000, lambda: self._export_status.setText(""))

    # -------------------------------------------------------------- run state
    def _set_running(self, running: bool):
        self._start_btn.setEnabled(not running)
        self._file_queue.set_enabled(not running)
        self._auto_speakers.setEnabled(not running)
        self._q_speakers.setEnabled(not running and not self._auto_speakers.isChecked())
        for btn in self._preset_buttons.values():
            btn.setEnabled(not running)

    def _update_start_btn(self):
        self._start_btn.setEnabled(len(self._file_queue.files) > 0)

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
        self._audio.stop()
        event.accept()
