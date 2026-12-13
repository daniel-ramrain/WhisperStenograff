"""Main application window."""

from __future__ import annotations

import hashlib
from collections import Counter
import json
import logging
import time
from dataclasses import replace
from uuid import uuid4
from itertools import count
from pathlib import Path

from PySide6.QtCore import Qt, QSignalBlocker, QThread, QTimer, QUrl, QByteArray
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QApplication,
    QPushButton, QMessageBox, QLabel, QCheckBox, QFrame,
    QMenu, QToolButton, QProgressDialog,
    QSplitter, QFileDialog, QInputDialog, QLineEdit, QSizePolicy, QStackedWidget, QTextEdit,
)

from transcribe import TranscribeConfig, TranscribeResult, TranscribeEngine, overall_progress
from ui.file_queue import FileQueuePanel, FileStatus
from ui.queue_commands import QueueCommands, choose_speaker_settings, recordings
from ui.log_panel import LogPanel
from ui.collapsible import CollapsibleSection
from ui.progress_card import ProgressCard
from ui.audio_player import AudioPlayer
from ui.result_editor import ResultEditor
from ui.intake import IntakePage, effective_intake_settings
from ui.queue_issue_panel import QueueIssuePanel
from ui.record_options import RecordOptions
from ui.version_viewer import RecordingVersionsDialog
from ui.recording_metadata import load_recording, save_recording, recordings_dir, relocate_entry
from ui.recording_rename import RecordingRenameError, rename_recording
from ui.app_logging import log_ui_action
from ui.settings_dialog import (
    SettingsDialog, CONFIG_PATH, DEFAULTS, normalize_cpu_threads,
)
from ui.worker import SpeakerJob, TranscribeWorker
from ui.exporters import export_txt, export_srt, export_docx, export_json, load_json_result, save_editor_json
from ui import queue_state
from ui import result_versions
from ui import diagnostics
from ui.hardware import (get_memory_info, memory_for_display, assess_config, format_memory_summary, ram_reserve_gb,
                         RecordingPlan, plan_recording, whisper_size_gb)
from ui.toast import SuccessToast

logger = logging.getLogger(__name__)

# Free the cached models after this much idle time so an open-but-unused window
# does not keep several GB of VRAM/RAM reserved.
_IDLE_UNLOAD_MS = 5 * 60 * 1000
_MEMORY_RESUME_INTERVAL_MS = 2500
_MEMORY_RESUME_SAMPLES = 3
_MAX_MEMORY_FAILURES_PER_PASS = 2
_MIN_MEMORY_RECOVERY_GB = 0.25
_ALIGNMENT_GROUP_SIZE = 4
_GPU_PROBE_WAIT = "Ожидаю связи с видеокартой для проверки памяти"
_FINISHED_STATUSES = (FileStatus.DONE, FileStatus.TEXT_READY, FileStatus.NO_SPEECH)
_RETRY_STATUSES = (FileStatus.ERROR, FileStatus.DEFERRED)
_SPLITTER_STYLE = (
    "QSplitter::handle { background-color: #313244; border-radius: 3px; }"
    "QSplitter::handle:hover { background-color: #585b70; }"
)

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


def _save_config(data: dict) -> bool:
    try:
        queue_state.atomic_write_json(CONFIG_PATH, data, indent=2)
        return True
    except OSError as exc:
        logger.warning("Не удалось сохранить параметры приложения: %s", exc)
        return False


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Stenograff")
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
        self._speaker_stages: dict[Path, str] = {}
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
        # Scheduler work is consumed as it finishes; these sets keep the original
        # objectives visible through pauses, deferred speaker passes and completion.
        self._batch_text: set[Path] = set()
        self._batch_speakers: set[Path] = set()
        self._batch_labelled: set[Path] = set()
        self._accept_new_files = True
        self._active_source: queue_state.FileFingerprint | None = None
        self._deferred_active_path: Path | None = None
        self._resume_first_path: Path | None = None
        self._low_ram_samples = 0
        self._memory_deferrals: dict[Path, int] = {}
        self._lost_checkpoints: set[Path] = set()
        self._oom_baselines: dict[Path, dict[str, float | None]] = {}
        self._last_running_memory = None
        self._memory_resume_candidate: Path | None = None
        self._memory_resume_samples = 0
        self._preflight_wait_requested = False
        self._queue_paused = False
        self._close_after_queue = False
        self._defaults = _load_config()
        self._metadata = {}
        self._metadata_stamps = {}
        self._file_estimates = {}
        self._intake_scope: Path | None = None
        self._restored_paths: set[Path] = set()
        self._preview: tuple[Path, TranscribeResult] | None = None
        self._force_once: Path | None = None
        self._admitted_plans: dict[Path, RecordingPlan] = {}
        self._last_resource_phase: str | None = None
        self._priority_path: Path | None = None
        self._active_step: str | None = None
        self._auto_speaker_active = False
        self._active_text_first = False
        self._active_defer_allowed = False
        self._active_archive = False
        self._active_config = None
        self._active_wants_speakers = False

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
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 12, 12, 12)

        self._workspace_splitter = QSplitter(Qt.Orientation.Horizontal)
        self._workspace_splitter.setObjectName("workspaceSplitter")
        self._workspace_splitter.setHandleWidth(8)
        self._workspace_splitter.setChildrenCollapsible(False)
        self._workspace_splitter.setStyleSheet(_SPLITTER_STYLE)
        self._queue_panel = self._build_left_panel()
        self._workspace_splitter.addWidget(self._queue_panel)
        self._pages = QStackedWidget()
        self._workspace_page = self._build_right_panel()
        self._intake = IntakePage()
        self._pages.addWidget(self._workspace_page)
        self._pages.addWidget(self._intake)
        self._workspace_splitter.addWidget(self._pages)
        self._workspace_splitter.setStretchFactor(1, 1)
        self._workspace_splitter.setSizes([380, 880])
        root.addWidget(self._workspace_tools)
        root.addWidget(self._commands)
        root.addWidget(self._workspace_splitter, stretch=1)
        root.addWidget(self._log_section)
        self._restore_splitter_state()

        root_logger = logging.getLogger()
        self._gui_log_handler = self._log_panel.log_handler
        root_logger.addHandler(self._gui_log_handler)
        root_logger.setLevel(logging.INFO)

        self._file_queue.files_changed.connect(self._on_files_changed)
        self._file_queue.file_selected.connect(self._on_file_selected)
        self._file_queue.selection_changed.connect(self._update_speaker_controls)
        self._file_queue.checked_changed.connect(self._on_checked_scope)
        self._file_queue.filter_changed.connect(self._on_filtered_scope)
        self._file_queue.priority_requested.connect(self._on_process_next)
        self._file_queue.confirm_removal = self._can_remove_queue_entries
        self._file_queue.rename_blocker = self._rename_blocker
        self._file_queue.rename_requested.connect(self._rename_queue_recording)
        self._file_queue.prune_requested.connect(self._prune_ready)
        self._result_editor.edited.connect(self._on_result_edited)
        self._result_editor.seek_requested.connect(self._audio.play_from)
        self._audio.position_changed.connect(self._result_editor.highlight_at)
        self._progress_card.cancel_requested.connect(self._on_stop)
        self._progress_card.pause_after_requested.connect(self._on_pause_after_current)
        self._intake.scope_requested.connect(self._open_scope)
        self._intake.files_requested.connect(self._file_queue._on_add_files)
        self._intake.files_dropped.connect(self._add_intake_files)
        self._intake.close_requested.connect(self._show_workspace)
        self._intake.toggle_queue_requested.connect(self._queue_toggle.toggle)
        self._intake.start_requested.connect(self._start_from_intake)
        self._intake.settings_changed.connect(self._change_settings)
        self._intake.note_changed.connect(self._save_note)
        self._intake.token_requested.connect(lambda: self._on_open_settings(focus_token=True))
        self._intake.application_settings_requested.connect(self._on_open_settings)
        self._intake.note_location_requested.connect(self._open_notes_folder)
        self._file_queue.durations_changed.connect(self._refresh_durations)
        self._file_queue.row_activated.connect(self._activate_queue_row)

        self._update_start_btn()
        self._update_scheduling_controls()
        self._apply_saved_config()
        self._success_toast = SuccessToast(self)
        entries = queue_state.load_queue()
        self._unindexed_speakers = [entry.path.resolve() for entry in entries if entry.completion
                                    and not entry.completion.no_speech and entry.completion.has_speaker_labels is None]
        self._speaker_index_timer = QTimer(self)
        self._speaker_index_timer.setInterval(0)
        self._speaker_index_timer.timeout.connect(self._index_legacy_speakers)
        self._queue_entries = {entry.path.resolve(): entry for entry in entries}
        if entries:
            self._file_queue.add_paths([entry.path for entry in entries], animate=False)
            self._refresh_completed()
            self._update_queue_summary()
            self._restored_paths.update(self._file_queue.files)
        self._open_intake(None)
        if self._unindexed_speakers:
            self._speaker_index_timer.start()
        if not entries:
            self._queue_toggle.setChecked(False)

    @property
    def _active_result_index(self) -> int:
        files = self._file_queue.files
        return files.index(self._open_path) if self._open_path in files else -1

    def _on_files_changed(self, *, persist: bool = True):
        files = self._file_queue.files
        added = set(files).difference(self._queue_entries)
        log_ui_action("queue.updated", queue_size=len(files))
        if self._run_paths is not None:
            if self._accept_new_files:
                self._run_paths.update(path for path in files if path not in self._queue_entries)
            self._run_paths.intersection_update(files)
        self._queue_entries = {
            path: self._queue_entries.get(path, queue_state.QueueEntry(path)) for path in files
        }
        for cache in (self._metadata, self._metadata_stamps, self._file_estimates, self._speaker_stages):
            for path in cache.keys() - self._queue_entries.keys():
                del cache[path]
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
        if self._priority_path not in self._queue_entries:
            self._priority_path = None
        if self._open_path is not None and self._open_path not in self._queue_entries:
            self._open_path = None
            self._audio.set_source(None)
            self._show_file_status("")
        if added:
            self._refresh_completed(added, persist=False)
        for tracked in (self._batch_text, self._batch_speakers, self._batch_labelled):
            tracked.intersection_update(files)
        if self._run_paths is not None and self._accept_new_files:
            self._track_batch(added)
        if not files:
            self._stop_memory_resume()
            self._memory_deferrals.clear()
            self._oom_baselines.clear()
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
        if persist:
            self._save_queue()
        self._update_start_btn()
        self._update_retry_btn()
        self._sync_intake()
        self._update_record_actions()
        self._update_queue_summary()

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
                    entry = self._queue_entries[path]
                    completion = entry.completion
                    if completion is not None and not entry.recognition_attempt:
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
        entry = self._queue_entries.get(path)
        return FileStatus.TEXT_READY if effective.diarization_pending or (entry and entry.requested_speakers) else FileStatus.DONE

    def _record_saved_result(self, index: int, path: Path, completion: queue_state.QueueCompletion,
                             *, auto_speakers: bool | None = None, preserve_attempt: bool = False) -> bool:
        previous = self._queue_entries.get(path)
        if auto_speakers is None:
            auto_speakers = bool(previous and previous.auto_speakers and previous.completion
                                 and previous.completion.source == completion.source)
        auto_speakers = auto_speakers and completion.diarization_pending and not completion.no_speech
        attempt = previous.recognition_attempt if preserve_attempt and previous else None
        if attempt:
            self._queue_entries[path] = replace(previous, completion=completion, auto_speakers=auto_speakers)
        else:
            requested = bool(preserve_attempt and previous and previous.requested_speakers and not completion.no_speech)
            self._queue_entries[path] = queue_state.QueueEntry(path, completion, auto_speakers=auto_speakers,
                                                                requested_speakers=requested)
        self._set_speaker_stage(path, "queued" if self._needs_speaker_pass(path) else None)
        self._pending_completions.add(path)
        if not attempt:
            self._set_file_status(index, FileStatus.UNSAVED)
        return self._save_queue()

    def _refresh_completed(self, paths: set[Path] | None = None, *, persist: bool = True):
        changed = False
        for index, path in enumerate(self._file_queue.files):
            if paths is not None and path not in paths:
                continue
            entry = self._queue_entries[path]
            completion = entry.completion
            if path in self._pending_completions:
                continue
            if entry.align_checkpoint:
                # The marker includes intent written before recognition. Only a
                # matching checkpoint on disk makes this an alignment job.
                self._refresh_stage_label(path, index)
            if completion is not None and not path.exists():
                self._set_file_status(index, FileStatus.ERROR, reason="Исходный файл перемещён или недоступен.")
                continue
            if completion is not None and completion.has_current_transcript(path):
                if entry.recognition_attempt:
                    if self._active_path != path:
                        reason = entry.issue.reason if entry.issue else ""
                        self._set_file_status(index, FileStatus.DEFERRED if reason else FileStatus.PENDING,
                                              reason=reason)
                    continue
                canonical = queue_state.saved_result_path(path, completion.source)
                if (completion.json_path != canonical
                        and queue_state.existing_saved_result_path(path, completion.source) != canonical):
                    edited = self._saved_editor_result(path, completion.source)
                    if edited is not None:
                        try:
                            save_editor_json(edited, canonical, source_path=path, auto_speakers=entry.auto_speakers)
                        except (OSError, ValueError, TypeError) as exc:
                            logger.warning("Не удалось перенести сохранённые правки %s: %s", path.name, exc)
                self._file_queue.set_status(index, self._completed_status(path, completion))
                if self._needs_speaker_pass(path):
                    self._set_speaker_stage(path, self._speaker_stages.get(path, "queued"))
                continue
            stamp = queue_state.file_fingerprint(path)
            edited = self._saved_editor_result(path, stamp)
            if edited is not None:
                try:
                    canonical = queue_state.saved_result_path(path, stamp)
                    if not canonical.is_file():
                        save_editor_json(edited, canonical, source_path=path, auto_speakers=entry.auto_speakers)
                    recovered, intent = queue_state.inspect_saved_result(
                        path, stamp, {"json": canonical}, no_speech=edited.no_speech,
                    )
                except (OSError, ValueError) as exc:
                    logger.warning("Не удалось восстановить результат для %s: %s", path.name, exc)
                else:
                    if intent is None:
                        intent = bool(entry.auto_speakers and completion and completion.source == stamp)
                    auto = recovered.diarization_pending and intent
                    requested = bool(entry.requested_speakers and completion and completion.source == stamp
                                     and not recovered.no_speech and not recovered.has_speaker_labels)
                    self._queue_entries[path] = queue_state.QueueEntry(path, recovered, auto_speakers=auto,
                                                                        requested_speakers=requested)
                    self._set_speaker_stage(path, "queued" if auto or requested else None)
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
            self._set_speaker_stage(path, None)
            if self._open_path == path:
                self._result_editor.flush_edit()
            if path not in self._dirty_paths:
                self._current_results.pop(path, None)
                self._editor_cells.pop(path, None)
            self._set_file_status(index, FileStatus.PENDING)
            changed = True
        if changed and persist:
            self._save_queue()
        self._update_start_btn()
        self._update_retry_btn()
        self._update_speaker_controls()

    def _awaits_alignment(self, path: Path, config: TranscribeConfig | None = None) -> bool:
        entry = self._queue_entries.get(path)
        if not entry or not entry.align_checkpoint or entry.align_source != queue_state.file_fingerprint(path):
            return False
        location = TranscribeEngine._checkpoint_location(path, config or self._build_config(path))
        return bool(location and location[0].name == entry.align_checkpoint and location[0].is_file())

    def _refresh_stage_label(self, path: Path, index: int):
        labels = {"queued": "спикеры в очереди", "waiting": "спикеры ждут памяти",
                  "running": "идёт разметка спикеров", "retry": "разметку можно повторить"}
        label = labels.get(self._speaker_stages.get(path), "")
        entry = self._queue_entries.get(path)
        if not label and entry and entry.completion and self._file_queue.statuses[index] == FileStatus.DONE:
            label = "спикеры размечены" if entry.completion.has_speaker_labels else "без разметки спикеров"

        if not label and self._awaits_alignment(path):
            label = "речь распознана · ждёт выравнивания"
        self._file_queue.set_stage_label(index, label)

    def _set_speaker_stage(self, path: Path, stage: str | None):
        changed = self._speaker_stages.get(path) != stage
        if stage is None:
            self._speaker_stages.pop(path, None)
        else:
            self._speaker_stages[path] = stage
        files = self._file_queue.files
        if path in files:
            self._refresh_stage_label(path, files.index(path))
            if changed:
                self._update_queue_summary()

    def _can_remove_queue_entries(self, paths: list[Path]) -> bool:
        if not self._confirm_discard(paths, "Убрать из очереди"):
            return False
        # Older installations may keep the only transcript in a portable export.
        # Migrate it before forgetting its location, including when the media is offline.
        try:
            for path in paths:
                receipt = self._queue_entries[path].completion
                if receipt is None:
                    continue
                target = queue_state.saved_result_path(path, receipt.source)
                if target.is_file():
                    continue
                source = queue_state.existing_saved_result_path(path, receipt.source)
                if not source.is_file():
                    source, stamp = receipt.outputs["json"]
                    if queue_state.file_fingerprint(source) != stamp:
                        raise OSError(f"Недоступна сохранённая расшифровка «{path.name}».")
                save_editor_json(load_json_result(source), target, source_path=path,
                                 auto_speakers=self._queue_entries[path].auto_speakers)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            logger.warning("Не удалось сохранить расшифровку перед очисткой очереди: %s", exc)
            self.statusBar().showMessage(f"Записи оставлены в очереди. {exc}", 12000)
            return False
        return True

    def _prune_ready(self, checked_only: bool):
        self._result_editor.flush_edit()
        marked = set(self._file_queue.checked_paths())
        indices = []
        for i, (path, status) in enumerate(zip(self._file_queue.files, self._file_queue.statuses)):
            entry = self._queue_entries[path]
            if (status in _FINISHED_STATUSES and entry.completion and not self._needs_speaker_pass(path) and not entry.recognition_attempt
                    and path != self._active_path and path not in self._dirty_paths
                    and path not in (self._speaker_jobs or {}) and (not checked_only or path in marked)):
                indices.append(i)
        if not indices:
            self._toast("Нет готовых записей для очистки. Записи с правками или ожидающие разметки остаются в очереди.")
            return
        before = len(self._file_queue.files)
        self._file_queue._remove(indices)
        removed = before - len(self._file_queue.files)
        if removed:
            self._toast(f"Убрано из очереди: {removed}. Расшифровки сохранены.")
            log_ui_action("queue.clear_finished", count=removed)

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
        self._file_queue.setMinimumWidth(255)
        layout.addWidget(self._file_queue, stretch=1)
        self._locate_btn = QPushButton("Указать новое расположение файла…")
        self._locate_btn.clicked.connect(self._locate_recording)
        self._locate_btn.hide()
        layout.addWidget(self._locate_btn)

        self._retry_queue_save_btn = QPushButton("Повторить сохранение очереди")
        self._retry_queue_save_btn.clicked.connect(self._save_queue)
        self._retry_queue_save_btn.setVisible(False)
        layout.addWidget(self._retry_queue_save_btn)

        return left

    def _build_right_panel(self) -> QWidget:
        right = QWidget()
        layout = QVBoxLayout(right)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        self._queue_toggle = QPushButton("Скрыть очередь")
        self._queue_toggle.setCheckable(True)
        self._queue_toggle.setChecked(True)
        self._queue_toggle.toggled.connect(self._set_queue_panel_visible)
        self._workspace_tools = QWidget()
        toolbar = QHBoxLayout(self._workspace_tools)
        toolbar.setContentsMargins(0, 0, 0, 0)
        toolbar.addWidget(self._queue_toggle)
        add = QPushButton("Добавить записи…")
        add.clicked.connect(self._add_from_workspace)
        toolbar.addWidget(add)
        self._queue_settings_btn = QPushButton("Параметры очереди")
        self._queue_settings_btn.clicked.connect(lambda: self._open_intake(None))
        toolbar.addWidget(self._queue_settings_btn)
        self._resume_btn = QPushButton("Продолжить очередь")
        self._resume_btn.clicked.connect(self._on_start)
        self._resume_btn.hide()

        toolbar.addStretch()
        self._settings_btn = QPushButton("Настройки приложения")
        self._settings_btn.clicked.connect(self._on_open_settings)
        toolbar.addWidget(self._settings_btn)

        self._commands = QueueCommands()
        self._commands.scope.currentIndexChanged.connect(self._refresh_commands)
        self._commands.text_only.triggered.connect(lambda: self._set_command_result(False))
        self._commands.with_speakers.triggered.connect(lambda: self._set_command_result(True))
        self._commands.edit_speakers.triggered.connect(self._open_speaker_options)
        self._commands.one_speaker.triggered.connect(lambda: self._run_scoped_speakers(single_speaker=True))
        self._start_btn = self._commands.transcribe
        self._start_btn.clicked.connect(self._transcribe_scope)
        self._rediarize_btn = self._commands.speakers
        self._rediarize_btn.clicked.connect(self._run_scoped_speakers)
        self._retry_btn = QPushButton()
        self._retry_btn.clicked.connect(self._retry_manual_errors)
        self._progress_card = ProgressCard()
        live_controls = QHBoxLayout()
        live_controls.addWidget(self._progress_card._after_file_btn)
        live_controls.addWidget(self._progress_card._cancel_btn)
        self._progress_card.set_external_controls(True)
        live_controls.addWidget(self._resume_btn)
        self._commands.controls.addLayout(live_controls)
        self._commands.controls.addWidget(self._retry_btn, alignment=Qt.AlignmentFlag.AlignLeft)
        self._commands.controls.addStretch()
        layout.addWidget(self._progress_card)
        actions = QHBoxLayout()
        self._params_btn = QPushButton("Параметры записи")
        self._params_btn.setCheckable(True)
        self._params_btn.clicked.connect(self._update_record_actions)
        self._note_btn = QPushButton("Добавить примечание")
        self._note_btn.setCheckable(True)
        self._note_btn.clicked.connect(self._open_recording_note)
        self._record_caption = QLabel("Открытая запись")
        self._record_caption.setTextFormat(Qt.TextFormat.PlainText)
        self._record_caption.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._record_caption.setObjectName("heading")
        actions.addWidget(self._record_caption, stretch=1)
        actions.addWidget(self._params_btn)
        layout.addLayout(actions)
        self._result_editor = ResultEditor()
        self._audio = AudioPlayer()
        self._record_stack = QStackedWidget()

        if self._audio.available:
            # Draggable divider between the transcript and the video/player so
            # the user can give more room to whichever they are focused on.
            self._media_splitter = QSplitter(Qt.Orientation.Horizontal)
            self._media_splitter.setObjectName("mediaSplitter")
            self._media_splitter.setHandleWidth(8)
            self._media_splitter.setChildrenCollapsible(False)
            self._media_splitter.addWidget(self._result_editor)
            self._media_splitter.addWidget(self._audio)
            self._media_splitter.setStretchFactor(0, 3)
            self._media_splitter.setStretchFactor(1, 2)
            self._media_splitter.setSizes([560, 320])
            self._media_splitter.setStyleSheet(_SPLITTER_STYLE)
            self._record_stack.addWidget(self._media_splitter)
            note_layout = self._audio.layout()
        else:
            editor_page = QWidget()
            note_layout = QVBoxLayout(editor_page)
            note_layout.setContentsMargins(0, 0, 0, 0)
            note_layout.addWidget(self._result_editor, stretch=1)
            self._record_stack.addWidget(editor_page)

        self._note_preview = QWidget()
        preview_layout = QVBoxLayout(self._note_preview)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_layout.setSpacing(2)
        note_layout.addWidget(self._note_btn)
        self._record_detail = QTextEdit()
        self._record_detail.setPlaceholderText("Примечание к этой записи")
        self._record_detail.setAcceptRichText(False)
        self._record_detail.setAccessibleName("Примечание к записи")
        self._record_detail.setFixedHeight(64)
        self._record_detail.textChanged.connect(self._note_edited)
        self._note_timer = QTimer(self)
        self._note_timer.setSingleShot(True)
        self._note_timer.setInterval(450)
        self._note_timer.timeout.connect(self._flush_workspace_note)
        self._pending_note = None
        self._shown_note = (None, "")
        preview_layout.addWidget(self._record_detail)
        self._note_preview.hide()
        note_layout.addWidget(self._note_preview)

        self._issue_panel = QueueIssuePanel()
        self._issue_panel.settings_requested.connect(lambda: self._open_intake(self._open_path))
        self._issue_panel.retry_requested.connect(self._retry_open)
        self._issue_panel.force_requested.connect(self._force_open_once)
        self._issue_panel.options_changed.connect(self._edit_record_options)
        self._record_stack.addWidget(self._issue_panel)
        self._quick_options = RecordOptions()
        self._quick_options.edited.connect(self._edit_record_options)
        self._quick_options.all_requested.connect(lambda: self._open_intake(self._open_path))
        self._quick_options.retranscribe_requested.connect(lambda: self._on_retranscribe())
        self._quick_options.versions_requested.connect(self._on_open_versions)
        options_page = QWidget()
        options_layout = QVBoxLayout(options_page)
        options_layout.addWidget(self._quick_options)
        options_layout.addStretch()
        self._record_stack.addWidget(options_page)
        layout.addWidget(self._record_stack, stretch=1)

        self._export_bar = self._build_export_bar()
        layout.addWidget(self._export_bar)

        self._log_panel = LogPanel()
        self._log_section = CollapsibleSection("Журнал", self._log_panel, collapsed=True)
        clear_log = QPushButton("Очистить")
        clear_log.setStyleSheet("padding: 2px 6px; font-size: 11px;")
        clear_log.setToolTip("Скрыть прежние строки. Диагностика на диске и готовые расшифровки сохранятся.")
        clear_log.clicked.connect(self._log_panel.clear)
        self._log_section.add_header_action(clear_log)
        self._log_section.add_header_action(self._diag_btn)

        return right

    def _set_queue_panel_visible(self, visible: bool):
        self._queue_panel.setVisible(visible)
        self._queue_toggle.setText("Скрыть очередь" if visible else "Показать очередь")
        if hasattr(self, "_intake") and self._pages.currentWidget() is self._intake:
            self._sync_intake()
        log_ui_action("queue.visibility", visible=visible)

    def _build_export_bar(self) -> QWidget:
        bar = QFrame()
        bar_layout = QVBoxLayout(bar)
        bar_layout.setContentsMargins(0, 0, 0, 0)
        bar_layout.setSpacing(4)
        formats = QHBoxLayout()
        formats.setSpacing(8)
        bar_layout.addLayout(formats)
        layout = formats

        self._format_checks: dict[str, QCheckBox] = {}
        for fmt in ("txt", "srt", "docx", "json"):
            cb = QCheckBox(fmt.upper())
            cb.setChecked(True)
            self._format_checks[fmt] = cb
            formats.addWidget(cb)

        self._include_note = QCheckBox("Включить примечания")
        self._include_note.toggled.connect(self._update_record_actions)
        self._include_note.setToolTip("Добавить примечание каждой экспортируемой записи в её TXT, DOCX и JSON")
        formats.addWidget(self._include_note)
        formats.addStretch(1)
        editor_actions = QHBoxLayout()
        editor_actions.addWidget(QLabel("Текст записи"))
        self._copy_btn = QPushButton("Копировать текст")
        self._copy_btn.setEnabled(False)
        self._copy_btn.clicked.connect(self._on_copy)
        editor_actions.addWidget(self._copy_btn)
        editor_actions.addStretch()

        self._diag_btn = QPushButton("Диагностика")
        self._diag_btn.setToolTip("Собрать логи и сведения о системе в zip "
                                  "для отчёта о проблеме")
        self._diag_btn.clicked.connect(self._on_collect_diagnostics)

        self._open_dir_btn = QPushButton("Открыть папку")
        self._open_dir_btn.clicked.connect(self._on_open_output_dir)
        layout.addWidget(self._open_dir_btn)

        self._save_result_btn = QPushButton("Сохранить правки")
        self._save_result_btn.setEnabled(False)
        self._save_result_btn.clicked.connect(self._on_save_result)
        editor_actions.addWidget(self._save_result_btn)
        self._result_editor.layout().insertLayout(0, editor_actions)

        self._editor_exportable = False
        self._batch_export = None
        self._batch_timer = QTimer(self)
        self._batch_timer.setInterval(1)
        self._batch_timer.timeout.connect(self._advance_batch_export)
        self._export_all_btn = QToolButton()
        self._export_all_btn.setText("Экспортировать")
        self._export_all_btn.setObjectName("exportBtn")
        self._export_all_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self._export_all_btn.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        menu = QMenu(self._export_all_btn)
        self._export_current_action = menu.addAction("Экспортировать эту запись", self._on_export_all)
        self._export_ready_action = menu.addAction("Экспортировать все готовые", self._on_export_ready)
        self._export_all_btn.setMenu(menu)
        self._export_all_btn.setEnabled(False)
        self._export_all_btn.clicked.connect(self._export_default)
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
        self._defaults = _load_config()
        self._background_cpu = self._defaults.get("background_cpu") is True

    def _metadata_for(self, path: Path):
        stamp = queue_state.file_fingerprint(path)
        if path not in self._metadata or self._metadata_stamps.get(path) != stamp:
            self._metadata[path] = load_recording(path)
            self._metadata_stamps[path] = stamp
        return self._metadata[path]

    def _effective_settings(self, path: Path | None = None) -> dict:
        overrides = self._metadata_for(path).overrides if path is not None else None
        return effective_intake_settings(self._defaults, overrides)

    def _refresh_durations(self):
        if self._pages.currentWidget() is self._intake:
            self._intake.set_durations(self._file_queue.known_durations())

    def _sync_intake(self):
        if self._pages.currentWidget() is not self._intake:
            return
        scope = self._intake_scope
        if scope not in self._queue_entries:
            scope = self._intake_scope = None
        try:
            card = self._metadata_for(scope) if scope is not None else None
        except (OSError, ValueError) as exc:
            scope = self._intake_scope = None
            card = None
            self.statusBar().showMessage(f"Не удалось прочитать карточку записи: {exc}")
        self._restored_paths.intersection_update(self._queue_entries)
        entry = self._queue_entries.get(scope)
        self._intake.set_context(
            self._file_queue.files, self._defaults, selected=scope,
            overrides=card.overrides if card else {}, note=card.user_note if card else "",
            durations=self._file_queue.known_durations(), queue_visible=self._queue_toggle.isChecked(),
            running=self._worker is not None, restored_count=len(self._restored_paths),
            text_ready=entry is not None and entry.completion is not None,
            speakers_pending=scope is not None and self._needs_speaker_pass(scope),
            recognition_pending=bool(entry and entry.recognition_attempt),
            alignment_pending=bool(entry and self._awaits_alignment(scope)),
            start_count=sum(1 for path, status in zip(self._file_queue.files, self._file_queue.statuses)
                            if status in (FileStatus.PENDING, FileStatus.DEFERRED) or self._needs_speaker_pass(path)),
        )

    def _open_intake(self, path: Path | None):
        self._flush_workspace_note()
        self._remember_open_result()
        self._pages.setCurrentWidget(self._intake)
        self._workspace_tools.hide()
        self._commands.hide()
        self._log_section.show()
        self._open_scope(path)
        self._update_start_btn()
        self._update_retry_btn()
        log_ui_action("intake.open", scope="file" if path else "queue")

    def _open_scope(self, path: Path | None):
        self._intake.flush_note()
        self._intake_scope = path
        if path in self._queue_entries and self._file_queue.selected_path != path:
            self._file_queue.select_file(self._file_queue.files.index(path))
        self._sync_intake()

    def _activate_queue_row(self, index: int):
        if self._pages.currentWidget() is not self._intake:
            self._commands.scope.setCurrentIndex(self._commands.scope.findData("open"))
        else:
            path = self._file_queue.files[index]
            if self._intake_scope != path:
                self._open_scope(path)

    def _add_intake_files(self, paths):
        self._file_queue.add_drop_urls([QUrl.fromLocalFile(str(path)) for path in paths])

    def _add_from_workspace(self):
        self._open_intake(None)
        self._file_queue._on_add_files()

    def _show_workspace(self):
        self._intake.flush_note()
        self._restored_paths.clear()
        self._pages.setCurrentWidget(self._workspace_page)
        self._workspace_tools.show()
        self._commands.show()
        self._log_section.show()
        self._update_start_btn()
        self._update_retry_btn()
        self._update_record_actions()
        log_ui_action("workspace.open")

    def _save_note(self, path: Path, text: str):
        try:
            self._metadata[path] = save_recording(path, user_note=text)
        except (OSError, ValueError) as exc:
            self._intake.set_saved(False)
            self.statusBar().showMessage(f"Примечание не сохранено: {exc}")
            logger.warning("Не удалось сохранить примечание записи: %s", exc)
            return
        self._intake.set_saved(True)
        log_ui_action("record.note_saved", record_id=self._metadata[path].recording_id)
        self._update_record_actions()

    def _change_settings(self, path: Path | None, changes: dict):
        try:
            if path is None:
                cfg = {**_load_config(), **changes}
                if "auto_batch" in changes:
                    cfg["retry_smaller_batch"] = changes["auto_batch"]
                if not _save_config(cfg):
                    raise OSError("Не удалось записать config.json")
                self._apply_saved_config()
            else:
                self._metadata[path] = save_recording(path, overrides=changes)
        except (OSError, ValueError) as exc:
            self._sync_intake()
            self._intake.set_saved(False)
            self.statusBar().showMessage(f"Параметры не сохранены: {exc}")
            logger.warning("Не удалось сохранить параметры записи или очереди: %s", exc)
            return
        self._intake.set_saved(True)
        analytics = {key: changes[key] for key in ("device", "model", "language", "batch_size",
                     "cpu_threads", "diarize", "archive_mode", "auto_batch", "defer_speakers_on_memory") if key in changes}
        analytics["precision"] = changes.get("compute_type")
        log_ui_action("settings.changed", scope="file" if path else "queue", count=len(changes), **analytics)
        self._memory_resume_samples = 0
        if path is None:
            self._file_estimates.clear()
            self._oom_baselines.clear()
        else:
            self._file_estimates.pop(path, None)
            self._oom_baselines.pop(path, None)
        for index, file in enumerate(self._file_queue.files):
            if (path is None or file == path) and self._queue_entries[file].align_checkpoint:
                self._refresh_stage_label(file, index)

    def _open_notes_folder(self):
        folder = recordings_dir()
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self.statusBar().showMessage(str(exc))
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _open_recording_note(self):
        self._note_preview.setVisible(self._include_note.isChecked() and self._note_btn.isChecked())
        if self._note_preview.isVisible():
            self._record_detail.setFocus()

    def _note_edited(self):
        if self._open_path is not None:
            self._pending_note = (self._open_path, self._record_detail.toPlainText())
            self._note_timer.start()

    def _flush_workspace_note(self):
        self._note_timer.stop()
        if self._pending_note is not None:
            path, note = self._pending_note
            self._pending_note = None
            self._save_note(path, note)

    def _on_open_versions(self):
        path = self._open_path
        entry = self._queue_entries.get(path)
        if not entry or not entry.completion:
            return
        try:
            dialog = RecordingVersionsDialog(path, entry.completion.source, self)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Предыдущие версии", f"Не удалось открыть историю записи: {exc}")
            return
        dialog.exec()
        dialog.deleteLater()

    def _update_record_actions(self):
        path = self._open_path
        entry = self._queue_entries.get(path)
        self._params_btn.setEnabled(entry is not None)
        self._note_btn.setEnabled(entry is not None)
        issue = entry.issue if entry and self._file_queue.statuses[self._active_result_index] in _RETRY_STATUSES else None
        show_options = entry is not None and self._params_btn.isChecked()
        self._params_btn.setText("Вернуться к записи" if show_options else "Параметры записи")
        if show_options:
            self._record_caption.setText(path.name)
        elif issue:
            self._record_caption.setText("Ожидание памяти" if issue.deferred else "Параметры для повтора")
        elif self._preview and self._preview[0] == path:
            self._record_caption.setText("Текст и таймкоды готовы · определяем спикеров")
        else:
            self._record_caption.setText(path.name if path else "Открытая запись")
        self._record_stack.setCurrentIndex(2 if show_options else 1 if issue else 0)
        editor_visible = not issue and not show_options
        ready_count = self._update_export_controls()
        self._export_bar.setVisible(editor_visible or bool(ready_count))
        self._copy_btn.setVisible(editor_visible)
        self._save_result_btn.setVisible(editor_visible)

        try:
            settings = self._effective_settings(path) if path else {}
        except (ValueError, OSError):
            settings = {}
        if show_options:
            self._quick_options.setEnabled(bool(settings))
            self._quick_options.set_result_actions(
                bool(entry.completion), can_rerun=(self._worker is None and path.is_file()
                                                    and not self._queue_unsaved and not entry.recognition_attempt),
            )
            if settings:
                self._quick_options.load(settings)
        if issue:
            estimate, size, profile = self._file_estimates.get(path, (None, None, {}))
            self._issue_panel.set_issue(
                path, issue.reason, deferred=issue.deferred, recommendation=estimate,
                model_size=size, settings=settings, auto_batch=bool(settings.get("auto_batch")),
                admission_profile=profile,
                waiting=self._memory_resume_timer.isActive() or self._worker is not None,
            )
        self._locate_btn.setVisible(bool(entry and not path.is_file() and self._worker is None))
        detail = ""
        if entry:
            try:
                detail = self._metadata_for(path).user_note
            except (OSError, ValueError):
                detail = "Не удалось прочитать карточку записи."
        if self._shown_note != (path, detail):
            if self._shown_note[0] != path:
                self._note_btn.setChecked(False)
            self._shown_note = (path, detail)
            if self._pending_note is None and self._record_detail.toPlainText() != detail:
                with QSignalBlocker(self._record_detail):
                    self._record_detail.setPlainText(detail)
        self._note_btn.setText("Примечание ▾" if detail or self._note_btn.isChecked() else "Добавить примечание")
        show_note = bool(entry and editor_visible and self._include_note.isChecked())
        self._note_btn.setVisible(show_note)
        self._note_preview.setVisible(show_note and self._note_btn.isChecked())
        self._include_note.setEnabled(entry is not None or bool(ready_count))

    def _edit_record_options(self, changes: dict):
        path = self._open_path
        if path is None:
            return
        try:
            overrides = self._metadata_for(path).overrides
            self._change_settings(path, {**overrides, **changes})
        except (OSError, ValueError) as exc:
            self.statusBar().showMessage(f"Не удалось сохранить параметры записи: {exc}")
        self._file_estimates.pop(path, None)
        self._update_record_actions()

    def _rename_blocker(self, path: Path) -> str:
        if self._worker is not None or self._active_path is not None:
            return "Поставьте очередь на паузу после текущего файла."
        if self._batch_export is not None:
            return "Дождитесь завершения экспорта очереди."
        if self._queue_unsaved:
            return "Сначала сохраните очередь."
        if path not in self._queue_entries or not path.is_file():
            return "Сначала укажите расположение исходного файла."
        return ""

    def _rename_queue_recording(self, old: Path):
        if reason := self._rename_blocker(old):
            self._toast(reason)
            return
        label = "Новое имя файла"
        if old.suffix:
            label += f" без расширения {old.suffix}"
        new_name, accepted = QInputDialog.getText(
            self, "Переименовать файл", label, QLineEdit.EchoMode.Normal, old.stem,
        )
        if not accepted or new_name == old.stem:
            return
        # A memory retry can start while the modal dialog is open.
        if reason := self._rename_blocker(old):
            self._toast(reason)
            return
        self._flush_workspace_note()
        self._intake.flush_note()
        self._remember_open_result()
        is_open = self._open_path == old
        if is_open:
            self._audio.set_source(None)
        index = self._file_queue.files.index(old)
        entry = self._queue_entries[old]
        try:
            updated = rename_recording(
                entry, new_name, list(self._queue_entries.values()),
                known_source=self._result_sources.get(old),
                edited=self._current_results.get(old) if old in self._dirty_paths else None,
                checkpoint_config=self._build_config(old) if entry.align_checkpoint else None,
            )
        except (RecordingRenameError, OSError, ValueError) as exc:
            if is_open:
                self._audio.set_source(old)
            QMessageBox.warning(self, "Не удалось переименовать файл", str(exc))
            return
        new = updated.path
        if str(new) == str(old):
            if is_open:
                self._audio.set_source(old)
            return
        self._apply_recording_rename(old, new, updated, index)
        self._toast("Файл переименован")
        log_ui_action("queue.rename_recording", index=index)

    def _apply_recording_rename(self, old: Path, new: Path, updated: queue_state.QueueEntry, index: int):
        self._queue_entries.pop(old)
        self._queue_entries[new] = updated
        for data in (self._current_results, self._result_sources, self._editor_cells, self._metadata,
                     self._metadata_stamps, self._file_estimates, self._speaker_stages,
                     self._memory_deferrals, self._oom_baselines, self._admitted_plans):
            if old in data:
                data[new] = data.pop(old)
        for paths in (self._run_paths, self._batch_text, self._batch_speakers, self._batch_labelled,
                      self._lost_checkpoints, self._restored_paths):
            if paths is not None and old in paths:
                paths.remove(old)
                paths.add(new)
        self._dirty_paths.discard(old)
        self._unindexed_speakers = [new if path == old else path for path in self._unindexed_speakers]
        for attr in ("_priority_path", "_resume_first_path", "_memory_resume_candidate", "_force_once",
                     "_deferred_active_path", "_intake_scope"):
            if getattr(self, attr) == old:
                setattr(self, attr, new)
        if self._preview and self._preview[0] == old:
            self._preview = (new, self._preview[1])
        is_open = self._open_path == old
        if is_open:
            self._open_path = new
            if self._shown_note[0] == old:
                self._shown_note = (new, self._shown_note[1])
        self._file_queue.replace_renamed_path(index, new)
        if is_open:
            self._audio.set_source(new)
            if new in self._current_results or (self._preview and self._preview[0] == new):
                self._result_editor.rename_source(new)
                self._save_result_btn.setEnabled(updated.completion is None and self._preview is None)
            else:
                self._show_file_status(self._file_queue.statuses[index])
        self._on_files_changed(persist=False)

    def _locate_recording(self):
        old = self._open_path
        if old is None or old.exists() or self._worker is not None:
            return
        name, _ = QFileDialog.getOpenFileName(self, "Укажите новое расположение записи", str(old.parent))
        if not name:
            return
        new = Path(name).resolve()
        if new in self._file_queue.files:
            self._toast("Файл уже есть в очереди")
            return
        self._remember_open_result()
        try:
            updated = relocate_entry(
                self._queue_entries[old], new, known_source=self._result_sources.get(old),
                edited=self._current_results.get(old) if old in self._dirty_paths else None,
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, "Не удалось привязать запись", str(exc))
            return
        index = self._file_queue.files.index(old)
        self._queue_entries[new] = updated
        self._metadata.pop(new, None)
        if self._run_paths is not None and old in self._run_paths:
            self._run_paths.add(new)
        for tracked in (self._batch_text, self._batch_speakers, self._batch_labelled):
            if old in tracked:
                tracked.remove(old)
                tracked.add(new)
        if old in self._memory_deferrals:
            self._memory_deferrals[new] = self._memory_deferrals.pop(old)
        if self._resume_first_path == old:
            self._resume_first_path = new
        self._file_queue.replace_missing_path(index, new)
        self._refresh_completed()
        self._on_file_selected(index)
        log_ui_action("queue.relink", index=index)

    def _retry_open(self):
        if self._active_result_index >= 0:
            self._retry_files([self._active_result_index])

    def _force_open_once(self):
        path = self._open_path
        if path is None or self._queue_unsaved or self._active_path == path:
            return
        if self._run_paths is None:
            self._start_from_intake(path, True)
            return
        self._force_once = path
        self._retry_open()
        if self._worker is None:
            self._on_start()

    def _start_from_intake(self, path: Path | None, force: bool):
        self._intake.flush_note()
        if path in self._queue_entries and not self._needs_speaker_pass(path):
            index = self._file_queue.files.index(path)
            entry = self._queue_entries[path]
            completion = entry.completion
            if completion and (not path.exists() or (
                    not entry.recognition_attempt and self._file_queue.statuses[index] in _FINISHED_STATUSES
                    and completion.has_current_transcript(path))):
                self._show_workspace()
                self._file_queue.select_file(index)
                return
        if self._worker or self._queue_unsaved:
            return
        self._refresh_completed()
        indices = ([self._file_queue.files.index(path)] if path in self._queue_entries else
                   [i for i, status in enumerate(self._file_queue.statuses)
                    if status in (FileStatus.PENDING, FileStatus.DEFERRED)
                    or self._needs_speaker_pass(self._file_queue.files[i])])
        if not indices and self._file_queue.retry_indices():
            self.statusBar().showMessage("Выберите запись с ошибкой или нажмите «Повторить ошибки и отложенные».", 8000)
            self._show_workspace()
            return
        if not indices or (path is not None and self._file_queue.statuses[indices[0]] in _FINISHED_STATUSES
                           and not self._needs_speaker_pass(path)):
            self.statusBar().showMessage("Готовые записи уже сохранены", 5000)
            return
        self._show_workspace()
        self._force_once = self._file_queue.files[indices[0]] if force else None
        self._start_pass(indices, include_new=path is None)

    def _index_legacy_speakers(self):
        # Older receipts don't say whether the editor has any named speakers.
        # Read one transcript per event-loop turn, without retaining its segments.
        path = self._unindexed_speakers.pop()
        entry = self._queue_entries.get(path)
        receipt = entry.completion if entry else None
        if receipt and receipt.has_speaker_labels is None and receipt.has_current_transcript(path):
            canonical = queue_state.existing_saved_result_path(path, receipt.source)
            source = canonical if canonical.is_file() else receipt.json_path
            try:
                has_labels = queue_state.read_speaker_labels(source)
            except (OSError, ValueError) as exc:
                logger.warning("Не удалось проверить метки спикеров %s: %s", path.name, exc)
            else:
                self._queue_entries[path] = replace(entry, completion=replace(receipt, has_speaker_labels=has_labels))
        if not self._unindexed_speakers:
            self._speaker_index_timer.stop()
            self._save_queue()

    def _selected_speaker_jobs(self, paths: list[Path] | None = None) -> dict[Path, queue_state.QueueCompletion]:
        if paths is None:
            paths = self._file_queue.selected_paths()
            if not paths and self._open_path is not None:
                paths = [self._open_path]
        selected = set(paths)
        return {
            path: entry.completion for path, entry in self._queue_entries.items()
            if path in selected and entry.completion is not None and not entry.completion.no_speech
            and not entry.recognition_attempt
        }

    def _update_speaker_controls(self):
        eligible = set()
        for path, status in zip(self._file_queue.files, self._file_queue.statuses):
            entry = self._queue_entries.get(path)
            receipt = entry.completion if entry else None
            if (status in (FileStatus.DONE, FileStatus.TEXT_READY) and receipt and not receipt.no_speech
                    and not entry.recognition_attempt and (receipt.diarization_pending or receipt.has_speaker_labels is False)):
                eligible.add(path)
        scheduled = {path for path in self._run_paths or () if self._needs_speaker_pass(path)}
        self._file_queue.set_speaker_candidates(eligible, scheduled)
        self._refresh_commands()

    def _speaker_request_block(self) -> str:
        if self._queue_unsaved:
            return "Сначала повторите сохранение очереди"
        if self._close_after_queue:
            return "Приложение завершает работу"
        if self._speaker_jobs is not None:
            return "Доступно после текущего отдельного прохода разметки"
        if self._worker and self._worker.stop_requested and not self._worker.pause_after_current:
            return "Доступно после остановки текущей записи"
        return ""

    def _start_visible_speakers(self, paths: list[Path]):
        if self._speaker_request_block():
            return
        jobs = self._selected_speaker_jobs(paths)
        if not jobs:
            return
        log_ui_action("queue.recognize_speakers", scope="selected", count=len(jobs))
        self._show_workspace()
        self._remember_open_result()
        indices = []
        for index, path in enumerate(self._file_queue.files):
            receipt = jobs.get(path)
            if not receipt or not receipt.has_current_transcript(path):
                continue
            entry = self._queue_entries[path]
            self._queue_entries[path] = replace(entry, requested_speakers=True)
            self._set_speaker_stage(path, "queued")
            self._set_file_status(index, FileStatus.TEXT_READY)
            indices.append(index)
        if not indices:
            self._toast("Исходники или готовые расшифровки недоступны")
            return
        if not self._save_queue():
            return
        if self._run_paths is not None and (self._worker is not None or self._queue_paused):
            self._run_paths.update(self._file_queue.files[i] for i in indices)
            self._track_batch((self._file_queue.files[i] for i in indices), speakers_only=True)
            self._update_queue_summary()
            self._update_speaker_controls()
            self._toast(f"Разметка добавлена в текущую очередь: {len(indices)}")
            return
        self._queue_errors.clear()
        self._queue_warnings.clear()
        self._start_pass(indices, include_new=False)

    def _build_config(self, path: Path | None = None, *, settings: dict | None = None) -> TranscribeConfig:
        cfg = self._effective_settings(path) if settings is None else settings
        entry = self._queue_entries.get(path)
        cpu = cfg.get("background_cpu") or cfg["device"] == "cpu"
        return TranscribeConfig(
            model_name=cfg["model"], language=cfg["language"],
            device="cpu" if cpu else "cuda",
            compute_type="int8" if cfg.get("background_cpu") else cfg["compute_type"],
            cpu_threads=normalize_cpu_threads(cfg.get("cpu_threads")) if cpu else None,
            batch_size=cfg["batch_size"], num_speakers=cfg.get("speakers") or None,
            min_speakers=cfg.get("min_speakers"), max_speakers=cfg.get("max_speakers"),
            diarize=cfg.get("diarize", True) and not cfg.get("archive_mode"),
            hf_token=cfg.get("hf_token") or None,
            recognition_attempt=entry.recognition_attempt if entry else None,
            output_dir=Path(cfg.get("output_dir") or DEFAULTS["output_dir"]),
        )

    def _on_open_settings(self, *, focus_token: bool = False):
        dlg = SettingsDialog(self)
        if focus_token:
            dlg.focus_token()
        if dlg.exec():
            self._apply_saved_config()
            self._file_estimates.clear()
            self._oom_baselines.clear()
            self._sync_intake()
            self._update_record_actions()
            log_ui_action("settings.saved", scope="queue")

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
        self._start_pass(indices, include_new=self._accept_new_files if self._queue_paused else True,
                         resume=self._queue_paused)

    def _start_pass(self, indices: list[int], *, include_new: bool = True, resume: bool = False):
        if self._queue_unsaved or self._worker is not None:
            return
        files = self._file_queue.files
        indices = [i for i in indices if 0 <= i < len(files)]
        if not indices:
            return

        self._stop_memory_resume()
        statuses = self._file_queue.statuses
        self._lost_checkpoints.clear()
        self._last_resource_phase = None
        self._admitted_plans.clear()
        self._memory_deferrals = {files[i]: 0 for i in indices if statuses[i] == FileStatus.DEFERRED}
        self._oom_baselines.clear()
        self._preflight_wait_requested = False
        self._run_paths = {files[i] for i in indices}
        self._track_batch(self._run_paths, reset=not resume)
        self._update_queue_summary()
        log_ui_action("queue.start", count=len(indices), queue_size=len(files))
        self._accept_new_files = include_new
        self._idle_timer.stop()
        index = self._admit_next(indices, interactive=True)
        if index is None and not self._preflight_wait_requested:
            self._queue_paused = bool(self._waiting_indices()) and not self._queue_unsaved
            self._progress_card.finish(ok=False, paused=self._queue_paused,
                                       pause_reason="Проверка памяти или длительности",
                                       completion_note="Записи не удалось запустить · подробности в очереди")
            self._set_running(False)
            self._update_scheduling_controls()
            if not self._queue_paused:
                self._run_paths = None
                self._after_pass()
            self._idle_timer.start(_IDLE_UNLOAD_MS)
            return

        self._resume_first_path = None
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
        files = self._file_queue.files
        if self._force_once in files and files.index(self._force_once) in indices:
            index = files.index(self._force_once)
            self._force_once = None
            self._admitted_plans.pop(files[index], None)
            log_ui_action("memory.attempt_anyway", count=1)
            return index
        index, deferred = self._memory_candidate(indices)
        if index is None and deferred and self._engine is not None:
            self._unload_engine()
            index, deferred = self._memory_candidate(indices)
        counts = Counter()
        for skipped, reason in deferred:
            path = files[skipped]
            if self._needs_speaker_pass(path):
                self._set_speaker_stage(path, "waiting")
                counts[("Разметка спикеров", reason)] += 1
            else:
                self._record_issue(skipped, reason, queue_state.file_fingerprint(path), deferred=True,
                                   log_deferral=False)
                counts[("Распознавание", reason)] += 1
        for (stage, reason), count in counts.items():
            logger.info("%s: отложено записей — %d. %s", stage, count, reason)
        if deferred and not self._save_queue():
            return None
        if interactive and index is None:
            self._preflight_wait_requested = bool(self._memory_resume_indices())
        return index

    def _memory_candidate(self, indices: list[int], *, diarize_only: bool = False) -> tuple[int | None, list[tuple[int, str]]]:
        files = self._file_queue.files
        deferred = []
        errors = []
        admitted = None
        readings = {}
        previous_settings = None
        checkpoints = {files[i] for i in indices if self._queue_entries[files[i]].align_checkpoint}
        drain = len(checkpoints) >= _ALIGNMENT_GROUP_SIZE or self._last_resource_phase != "recognize"

        def order(index):
            path = files[index]
            if path == self._priority_path:
                return -1
            if self._needs_speaker_pass(path):
                return 2
            return 0 if (path in checkpoints) == drain else 1

        for index in sorted(indices, key=order):
            path = files[index]
            auto_job = self._needs_speaker_pass(path)
            speakers_only = diarize_only or auto_job
            try:
                settings = self._effective_settings(path)
                # Most recordings inherit the same profile. This config is only
                # used for estimating memory; _start_file builds the file's own
                # config (including its recognition attempt) at dispatch.
                attempt = self._queue_entries[path].recognition_attempt
                if attempt or settings != previous_settings:
                    config = self._build_config(path, settings=settings)
                    previous_settings = None if attempt else settings
            except (OSError, ValueError) as exc:
                reason = f"Невозможно прочитать параметры записи: {exc}"
                if auto_job and not diarize_only:
                    self._skip_auto_speakers(index, reason)
                elif diarize_only:
                    deferred.append((index, reason))
                else:
                    errors.append((index, reason))
                continue
            if speakers_only and config.num_speakers == 1:
                # The worker assigns one label to the saved segments without loading audio or models.
                self._file_estimates.pop(path, None)
                admitted = index
                break
            gpu = not settings.get("background_cpu") and settings["device"] == "cuda"
            phase = "speakers" if speakers_only else "align" if self._awaits_alignment(path, config) else None
            prepare = getattr(self._engine, "prepare_phase", None)
            if phase and prepare and prepare(phase):
                readings.clear()
            if gpu not in readings:
                readings[gpu] = get_memory_info(include_gpu=gpu)
            mem = readings[gpu]
            if gpu and not mem.cuda_available:
                # The driver may temporarily stop responding under pressure.
                # A failed poll must not convert the whole waiting GPU queue to errors.
                if self._memory_resume_timer.isActive():
                    self._file_estimates.pop(path, None)
                    deferred.append((index, _GPU_PROBE_WAIT))
                    continue
                reason = "Видеокарта CUDA недоступна. Выберите процессор в параметрах записи."
                if auto_job and not diarize_only:
                    self._skip_auto_speakers(index, reason)
                elif diarize_only:
                    deferred.append((index, reason))
                else:
                    errors.append((index, reason))
                continue
            plan, unknown = self._plan_file(index, path, config, settings, mem, speakers_only)
            if plan.settings.get("resource_phase") == "recognize" and prepare and prepare("recognize"):
                readings.clear()
                mem = readings[gpu] = get_memory_info(include_gpu=gpu)
                plan, unknown = self._plan_file(index, path, replace(config, resource_phase="recognize"),
                                                settings, mem, speakers_only)
            rec = plan.estimate
            self._admitted_plans.pop(path, None)
            if plan.batch is not None:
                self._admitted_plans[path] = plan
                admitted = index
                break
            if not unknown:
                reasons = []
                for title, budget in (("Оперативная память", rec.ram), ("Видеопамять", rec.vram)):
                    if budget is not None and not budget.fits and budget.usable_gb is not None:
                        reasons.append(f"{title}: нужно ещё ≈ {budget.shortfall_gb:.2f} ГБ. "
                                       f"Доступно с резервом {budget.usable_gb:.2f} ГБ, нужно ≈ {budget.needed_gb:.2f} ГБ.")
                deferred.append((index, "\n".join(reasons or rec.reasons)))
        for index, reason in errors:
            self._on_file_error(index, reason, save=False)
        if errors and not self._save_queue():
            return None, deferred
        return admitted, deferred

    def _plan_file(self, index, path, config, settings, memory, speakers_only):
        cfg = self._memory_config(config, diarize_only=speakers_only)
        if not speakers_only and self._awaits_alignment(path, config):
            cfg["resource_phase"] = "align"
        cfg["auto_batch"] = settings.get("auto_batch", settings.get("retry_smaller_batch", False))
        cfg["defer_speakers_on_memory"] = settings.get("defer_speakers_on_memory", True)
        resident = self._engine.cached_models(config) if self._engine is not None else frozenset()
        duration, unknown = self._file_queue.duration_stats([index])
        options = dict(longest_seconds=duration, unknown_files=unknown, resident_models=resident)
        plan = plan_recording(cfg, memory, **options)
        display = {**plan.settings, "_memory": memory}
        uses_whisper = not speakers_only and plan.settings.get("resource_phase") != "align"
        if not cfg["auto_batch"] and uses_whisper and cfg["batch_size"] > 1:
            display["_batch_one"] = assess_config({**plan.settings, "batch_size": 1}, memory,
                                                  suggest=False, **options)
        size = whisper_size_gb(cfg["model"], cfg["compute_type"]) if uses_whisper else None
        self._file_estimates[path] = (plan.estimate, size, display)
        if self._open_path == path:
            self._update_record_actions()
        return plan, unknown

    def _needs_speaker_pass(self, path: Path) -> bool:
        entry = self._queue_entries.get(path)
        return bool(entry and not entry.recognition_attempt and entry.completion and not entry.completion.no_speech
                    and (entry.requested_speakers or entry.auto_speakers and entry.completion.diarization_pending))

    def _skip_auto_speakers(self, index: int, reason: str):
        path = self._file_queue.files[index]
        if self._run_paths is not None:
            self._run_paths.discard(path)
        self._on_speaker_error(index, reason)
        logger.warning("Разметка спикеров для %s остановлена: %s", path.name, reason)

    def _start_file(self, path: Path, *, automatic: bool = False):
        # Choose one file on the UI thread. All notifications from this worker
        # belong to this path, even if a pending row moves during processing.
        requested = self._build_config(path)
        settings = self._effective_settings(path)
        speaker_job = self._speaker_jobs.get(path) if self._speaker_jobs is not None else None
        self._auto_speaker_active = self._speaker_jobs is None and self._needs_speaker_pass(path)
        if self._auto_speaker_active:
            speaker_job = SpeakerJob(self._queue_entries[path].completion, requested.num_speakers == 1)
        elif speaker_job and requested.num_speakers == 1:
            speaker_job = replace(speaker_job, single_speaker=True)
        if (settings["device"] == "cuda" and not settings.get("background_cpu") and requested.device != "cuda"
                and not (speaker_job and speaker_job.single_speaker)):
            self._active_index = self._file_queue.files.index(path)
            error = "CUDA недоступна. Выберите процессор для записи."
            if self._auto_speaker_active:
                self._skip_auto_speakers(self._active_index, error)
            elif speaker_job:
                del self._speaker_jobs[path]
                self._on_speaker_error(self._active_index, error)
            else:
                self._on_file_error(self._active_index, error)
            self._on_queue_finished()
            return
        plan = self._admitted_plans.pop(path, None)
        batch = plan.batch if plan and plan.batch is not None else requested.batch_size
        phase = plan.settings.get("resource_phase") if plan else None
        if speaker_job:
            phase = "speakers"
        elif not plan and self._awaits_alignment(path, requested):
            phase = "align"
        self._last_resource_phase = phase
        if self._priority_path == path:
            self._priority_path = None
        self._active_step = None
        self._active_wants_speakers = requested.diarize and not settings.get("archive_mode", False)
        if path in self._batch_text and not speaker_job:
            if self._active_wants_speakers:
                self._batch_speakers.add(path)
            else:
                self._batch_speakers.discard(path)
        self._active_defer_allowed = bool(requested.diarize and settings.get("defer_speakers_on_memory", True))
        self._active_text_first = bool(not speaker_job and phase != "recognize" and (
            plan.settings.get("speakers_deferred") if plan else
            phase == "align" and self._active_defer_allowed and requested.num_speakers != 1
        ))
        config = replace(requested, resource_phase=phase, batch_size=batch,
                         diarize=requested.diarize and not self._active_text_first)
        self._active_config = config
        self._active_archive = bool(settings.get("archive_mode"))
        self._run_output_dir = config.output_dir.resolve()
        self._active_path = path
        self._active_index = self._file_queue.files.index(path)
        self._active_source = queue_state.file_fingerprint(path)
        self._last_running_memory = None
        self._deferred_active_path = None
        self._low_ram_samples = 0
        if config.resource_phase == "recognize" and not self._arm_alignment_checkpoint(path, config):
            self._on_queue_finished()
            return
        self._worker = TranscribeWorker(self)
        if speaker_job and self._speaker_jobs is not None:
            del self._speaker_jobs[path]
        archive = speaker_job is None and (self._active_archive or self._active_text_first)
        if self._active_text_first:
            logger.info("Текст обрабатывается сейчас, спикеры поставлены на отдельный проход: %s", path.name)
        self._worker.setup(
            [path], config, engine=self._ensure_engine(), wait_for_save=True,
            speaker_job=speaker_job, defer_speakers=archive,
            retry_smaller_batch=settings.get("auto_batch", settings.get("retry_smaller_batch")) is True,
            preview_results=True,
        )
        self._progress_card.start_run(speaker_only=speaker_job is not None,
                                      archive_mode=archive or not config.diarize, resource_phase=phase)
        if phase in ("recognize", "align"):
            logger.info("Экономный проход · %s · %s",
                        "распознавание речи" if phase == "recognize" else "выравнивание сохранённой речи", path.name)
        log_ui_action("record.start", status="started", device=config.device, model=config.model_name,
                      precision=config.compute_type, requested_batch=requested.batch_size,
                      effective_batch=batch, resumed=automatic)
        self._update_queue_summary()
        if batch != requested.batch_size:
            self._progress_card.set_batch_notice(requested.batch_size, batch)
            logger.info("Для этой записи batch уменьшен с %d до %d", requested.batch_size, batch)
        self._set_running(True)
        self._update_scheduling_controls()
        self._worker.log_message.connect(self._log_panel.append_log)
        self._worker.progress.connect(self._on_progress)
        self._worker.file_started.connect(self._on_worker_started)
        self._worker.file_finished.connect(self._persist_worker_result)
        self._worker.checkpoint_ready.connect(self._on_checkpoint_ready)
        self._worker.checkpoint_unavailable.connect(self._on_checkpoint_unavailable)
        self._worker.partial_result.connect(self._on_partial_result)
        self._worker.batch_changed.connect(self._on_batch_changed)
        self._worker.file_error.connect(self._persist_worker_error)
        self._worker.file_memory_error.connect(self._persist_worker_memory_error)
        self._worker.finished.connect(self._on_queue_finished)
        self._memory_timer.start()
        if self._open_path is None:
            self._file_queue.select_file(self._active_index)
        if config.cpu_thread_limit is not None:
            self._worker.start(QThread.Priority.LowPriority)
        else:
            self._worker.start()

    def _waiting_indices(self) -> list[int]:
        eligible = (FileStatus.PENDING,)
        if self._run_paths is not None and not self._accept_new_files:
            eligible += _RETRY_STATUSES
        text = [
            i for i, (path, status) in enumerate(zip(self._file_queue.files, self._file_queue.statuses))
            if status in eligible and path != self._active_path
            and (self._run_paths is None or path in self._run_paths)
        ]
        speakers = [i for i, path in enumerate(self._file_queue.files)
                    if self._needs_speaker_pass(path) and path != self._active_path
                    and (self._run_paths is None or path in self._run_paths)
                    and (self._run_paths is None or path not in self._oom_baselines)]
        return text + speakers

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
            self._priority_path = path
            self._file_queue.move_before(path, files[waiting[0]])

    def _on_rediarize(self):
        self._start_speaker_pass()

    def _on_retranscribe(self):
        path = self._open_path
        entry = self._queue_entries.get(path)
        if not entry or not entry.completion or entry.recognition_attempt or self._worker or self._queue_unsaved:
            return
        choice = QMessageBox.question(
            self, "Распознать текст заново", f"Запустить Whisper ещё раз для «{path.name}»? "
            "Прежняя расшифровка с правками останется в «Предыдущих версиях».",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        )
        if choice != QMessageBox.StandardButton.Yes:
            return
        self._remember_open_result()
        if path in self._dirty_paths:
            self._on_save_result()
            if path in self._dirty_paths or self._queue_unsaved:
                return
        entry = self._queue_entries[path]
        receipt = entry.completion
        try:
            if not receipt or not receipt.has_current_transcript(path):
                raise OSError("Запись или сохранённая расшифровка изменилась. Откройте запись ещё раз.")
            previous = self._current_results.get(path) or self._saved_editor_result(path, receipt.source)
            result_versions.save_version(path, receipt.source, previous or load_json_result(receipt.json_path))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, "Не удалось сохранить прежнюю версию", str(exc))
            return
        index = self._file_queue.files.index(path)
        self._queue_entries[path] = replace(entry, issue=None, auto_speakers=False, requested_speakers=False,
                                            recognition_attempt=uuid4().hex)
        self._set_speaker_stage(path, None)
        self._set_file_status(index, FileStatus.PENDING)
        if self._save_queue():
            log_ui_action("record.retranscribe", index=index)
            self._params_btn.setChecked(False)
            if self._queue_paused and self._run_paths is not None:
                # An explicit additional job belongs to this pass. Keep the existing
                # memory recovery counters and respect a manually paused queue.
                self._run_paths.add(path)
                self._track_batch([path])
                self._update_start_btn()
                self._update_scheduling_controls()
                self._toast("Повторное распознавание добавлено в текущую очередь")
            else:
                self._queue_errors.clear()
                self._queue_warnings.clear()
                self._start_pass([index], include_new=False)

    def _start_speaker_pass(self, *, single_speaker: bool = False, paths: list[Path] | None = None):
        if self._speaker_request_block():
            return
        selected = self._selected_speaker_jobs(paths)
        if not selected:
            self._toast("Выберите записи с готовым текстом")
            return
        # A requested re-run is a speaker job even when the previous labels are
        # still present. Persist its intent before admission or a memory wait.
        if not single_speaker:
            self._start_visible_speakers(list(selected))
            return
        if self._worker is not None:
            return
        indices = [i for i, path in enumerate(self._file_queue.files) if path in selected]
        index = indices[0]

        # A manual, model-free assignment may finish while another file is waiting.
        # Its existing timer ignores the running worker and can resume the rest.
        self._idle_timer.stop()
        self._remember_open_result()
        self._speaker_jobs = {path: SpeakerJob(completion, single_speaker) for path, completion in selected.items()}
        self._track_batch(selected, speakers_only=True, reset=not self._queue_paused)
        self._speakers_saved = 0
        self._queue_errors.clear()
        self._queue_warnings.clear()
        self._progress_card.reset()
        logger.info("Назначить одного спикера: выбранных записей с готовым текстом — %d", len(selected))
        self._start_file(self._file_queue.files[index])

    def _checked_retry_indices(self) -> list[int]:
        marked = set(self._file_queue.checked_paths())
        return [i for i, (path, status) in enumerate(zip(self._file_queue.files, self._file_queue.statuses))
                if path in marked and status in (*_RETRY_STATUSES, FileStatus.PENDING)]

    def _on_retry_selected(self):
        self._retry_files(self._checked_retry_indices())

    def _on_retry_failed(self):
        self._retry_files(self._file_queue.retry_indices())

    def _retry_files(self, indices: list[int]):
        if self._queue_unsaved or not indices:
            return
        log_ui_action("queue.retry", count=len(indices), queue_size=len(self._file_queue.files))
        if self._worker is not None or self._queue_paused:
            files = self._file_queue.files
            statuses = self._file_queue.statuses
            waiting = set(self._memory_resume_indices()) if self._memory_resume_timer.isActive() else set()
            indices = [i for i in indices if i not in waiting and files[i] != self._active_path
                       and statuses[i] in (*_RETRY_STATUSES, FileStatus.PENDING)]
            if not indices:
                self._toast("Выбранные записи уже ожидают автоматического продолжения" if waiting else
                            "Нет записей для добавления в очередь")
                return
            for i in indices:
                path = files[i]
                entry = self._queue_entries[path]
                self._queue_entries[path] = (replace(entry, issue=None) if entry.recognition_attempt or entry.align_checkpoint
                                             else queue_state.QueueEntry(path))
                self._memory_deferrals.pop(path, None)
                self._oom_baselines.pop(path, None)
                if self._run_paths is not None:
                    self._run_paths.add(path)
            self._file_queue.reset_to_pending(indices)
            self._track_batch(files[i] for i in indices)
            self._update_queue_summary()
            self._save_queue()
            self._update_record_actions()
            self._toast(f"Поставлено в очередь: {len(indices)}")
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
            "diarize": config.diarize, "diarize_only": diarize_only, "num_speakers": config.num_speakers,
            "resource_phase": config.resource_phase,
        }

    def _next_speaker_file(self, indices: list[int]) -> int | None:
        index, deferred = self._memory_candidate(indices, diarize_only=True)
        if index is None:
            message = deferred[0][1] if deferred else "Данные о длительности или памяти ещё недоступны"
            self._toast(message)
            logger.info("Проверка разметки: %s", message)
            for skipped, reason in deferred:
                self._set_speaker_stage(self._file_queue.files[skipped], "retry")
                logger.info("Разметка отложена для %s: %s", self._file_queue.files[skipped].name, reason)
        return index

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
        active = self._active_config
        mem = get_memory_info(include_gpu=active is not None and active.device == "cuda")
        self._last_running_memory = mem
        if active is not None:
            self._display_memory(active, mem)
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
            if (self._needs_speaker_pass(path) and self._run_paths is not None
                    and path in self._run_paths and attempts is not None
                    and attempts < _MAX_MEMORY_FAILURES_PER_PASS):
                indices.add(index)
                continue
            if (status != FileStatus.DEFERRED or attempts is None
                    or attempts >= _MAX_MEMORY_FAILURES_PER_PASS):
                continue
            issue = self._queue_entries[path].issue
            if issue is not None and issue.is_current(path):
                indices.add(index)
        return sorted(indices, key=lambda index: (files[index] != self._resume_first_path, index))

    def _show_memory_wait(self, reason: str, indices=None):
        if indices is None:
            indices = self._memory_resume_indices()
        files = self._file_queue.files
        path = next((files[i] for i in indices if 0 <= i < len(files) and files[i] in self._file_estimates), None)
        estimate = self._file_estimates.get(path)
        self._progress_card.wait_for_memory(reason, filename=path.name if path else "", estimate=estimate)

    def _begin_memory_resume(self, reason: str):
        self._progress_card.finish(ok=False, paused=True)
        self._show_memory_wait(reason)
        self._memory_resume_timer.start()
        self._update_start_btn()
        self._update_record_actions()
        self._update_queue_summary()
        self._idle_timer.start(_IDLE_UNLOAD_MS)

    def _memory_recovered_indices(self, indices: list[int]) -> list[int]:
        files = self._file_queue.files
        if not any(files[i] in self._oom_baselines for i in indices):
            return indices
        gpu = any("видеопамяти" in self._oom_baselines.get(files[i], {})
                  or self._file_estimates.get(files[i], (None, None, {}))[2].get("device") == "cuda"
                  for i in indices)
        mem = get_memory_info(include_gpu=gpu)
        free = {"ОЗУ": mem.ram_free_gb, "видеопамяти": mem.vram_free_gb}
        ready = []
        for i in indices:
            floor = self._oom_baselines.get(files[i])
            if floor is None:
                ready.append(i)
                continue
            for label, baseline in floor.items():
                if baseline is None:
                    # The sensor may fail exactly when allocation fails. The
                    # first valid post-failure reading establishes the floor.
                    floor[label] = free[label]
            if any(base is not None and free[label] is not None and free[label] - base >= _MIN_MEMORY_RECOVERY_GB
                   for label, base in floor.items()):
                ready.append(i)
            else:
                # The recovery margin can block admission even when the estimate fits.
                # Refresh the visible budget with the same sample as the recovery guard.
                path = files[i]
                try:
                    settings = self._effective_settings(path)
                    self._plan_file(i, path, self._build_config(path, settings=settings), settings, mem,
                                    self._needs_speaker_pass(path))
                    profile = self._file_estimates[path][2]
                    profile["_retry_margin"] = [
                        (label, max(0.0, base + _MIN_MEMORY_RECOVERY_GB - free[label]))
                        for label, base in floor.items() if base is not None and free[label] is not None
                    ]
                except (OSError, ValueError) as exc:
                    logger.debug("Не удалось обновить оценку %s: %s", path.name, exc)
        return ready

    def _stop_memory_resume(self):
        self._memory_resume_timer.stop()
        self._memory_resume_candidate = None
        self._memory_resume_samples = 0

    def _cancel_memory_resume(self, reason: str):
        if self._memory_resume_timer.isActive():
            self._stop_memory_resume()
            self._progress_card.finish(ok=False, paused=True, pause_reason=reason)
            self._update_start_btn()
            self._update_record_actions()
            self._update_queue_summary()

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
            self._resume_first_path = None
            self._progress_card.finish(ok=False, completion_note="Нет записей для автоматического продолжения")
            self._update_start_btn()
            return
        recovered = self._memory_recovered_indices(indices)
        if not recovered:
            self._unload_engine()
            self._memory_resume_candidate = None
            self._memory_resume_samples = 0
            self._show_memory_wait("После ошибки ждём освобождения памяти · можно повторить вручную", indices)
            return
        if self._memory_resume_candidate is not None:
            files = self._file_queue.files
            # Keep checking the same eligible recording even if free memory
            # oscillates around the threshold of an earlier, larger recording.
            recovered.sort(key=lambda i: files[i] != self._memory_resume_candidate)
        index, deferred = self._memory_candidate(recovered)
        if index is None:
            # We can arrive here straight after the last runnable file with
            # only previously deferred items left. Release warm models promptly
            # once no work fits; the next poll takes a fresh cold measurement.
            if deferred:
                self._unload_engine()
            self._memory_resume_candidate = None
            self._memory_resume_samples = 0
            probes_running = getattr(self._file_queue, "duration_probes_running", None)
            if len(recovered) == len(indices) and not deferred and probes_running is not None and not probes_running():
                self._cancel_memory_resume("Длительность не определена. Продолжите вручную")
                return
            reason = "Ожидаю запас памяти" if deferred else "Ожидаю измерения длительности"
            if deferred and all(detail == _GPU_PROBE_WAIT for _, detail in deferred):
                reason = _GPU_PROBE_WAIT
            self._show_memory_wait(reason, recovered)
            return
        path = self._file_queue.files[index]
        if path != self._memory_resume_candidate:
            self._memory_resume_candidate = path
            self._memory_resume_samples = 0
        self._memory_resume_samples += 1
        self._show_memory_wait("Проверяю, что запас памяти сохраняется", [index])
        if self._memory_resume_samples < _MEMORY_RESUME_SAMPLES:
            return
        # A separate reading just before launch closes the gap between gradual
        # recovery and admission. No overrides or confirmation dialogs here.
        if not self._memory_recovered_indices([index]) or self._memory_candidate([index])[0] is None:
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
        log_ui_action("queue.stop", status="cancelled")
        if self._worker:
            self._worker.request_stop()
            self._progress_card.set_stopping()
            self._update_scheduling_controls()
        else:
            if self._memory_resume_timer.isActive():
                logger.info("Автоматическое продолжение отменено пользователем")
            self._cancel_memory_resume("Автоматическое ожидание остановлено")

    def _on_pause_after_current(self, requested: bool):
        log_ui_action("queue.pause_after_recording", enabled=requested)
        if self._worker is not None and not self._queue_unsaved and not self._close_after_queue:
            self._worker.set_pause_after_current(requested)
            self._update_scheduling_controls()

    def _on_stop_after_current(self):
        if self._worker:
            self._worker.request_stop_after_current()
            self._progress_card.set_stopping(after_file=True)
            self._update_scheduling_controls()

    def _display_memory(self, cfg, mem):
        values = self._memory_config(cfg, diarize_only=self._speaker_jobs is not None or self._auto_speaker_active)
        size = (None if values["diarize_only"] or cfg.resource_phase == "align"
                else whisper_size_gb(cfg.model_name, cfg.compute_type))
        duration, unknown = self._file_queue.duration_stats([self._active_index])
        resident = self._engine.cached_models(cfg) if self._engine is not None else frozenset()
        estimate = assess_config(values, mem, longest_seconds=duration, unknown_files=unknown,
                                 resident_models=resident, suggest=False)
        display = memory_for_display(mem) if cfg.device == "cpu" else mem
        initial = self._file_estimates.get(self._active_path)
        # A retry may have lowered the batch since admission.
        same_settings = initial and all(initial[2].get(k) == values.get(k)
                                        for k in ("batch_size", "model", "device", "compute_type",
                                                  "diarize_only", "resource_phase"))
        self._progress_card.set_profile(values, display, admission=initial[0] if same_settings else None)
        self._progress_card.set_memory(estimate, size, display, unknown_duration=bool(unknown))

    def _on_batch_changed(self, _index: int, old: int, new: int):
        self._progress_card.set_batch_notice(old, new)
        if self._active_config is not None:
            self._active_config = replace(self._active_config, batch_size=new)
        log_ui_action("memory.batch_changed", previous_batch=old, effective_batch=new)

    def _on_partial_result(self, _index: int, result, stamp):
        path = self._active_path
        if path is None or stamp is None or stamp != queue_state.file_fingerprint(path):
            return
        self._preview = (path, result)
        if path == self._open_path and path not in self._current_results:
            self._show_preview(path, result)

    def _show_preview(self, path, result):
        self._show_result(path, result)
        self._result_editor.set_preview(True)
        self._save_result_btn.setEnabled(False)
        self._record_caption.setText("Текст и таймкоды готовы · определяем спикеров")

    def _on_progress(self, step_name: str, progress: float, msg: str):
        if self._active_step != step_name and self._active_index >= 0:
            requested = self._active_wants_speakers
            self._file_queue.set_processing_step(self._active_index, step_name, requested)
        self._active_step = step_name
        if self._speaker_jobs is not None or self._auto_speaker_active:
            overall = progress if step_name == "diarize" else 0.0
        elif self._active_config:
            overall = overall_progress(step_name, progress, steps=self._progress_card.active_steps)
        else:
            overall = overall_progress(step_name, progress)
        eta = None
        if step_name != "diarize" and self._speaker_jobs is None and overall > 0.02:
            elapsed = time.time() - self._file_start_time
            eta = max(0.0, elapsed / overall - elapsed)
        self._progress_card.set_overall(int(overall * 100), eta)
        label = (msg or None) if step_name == "diarize" else _STEP_LABELS.get(step_name, msg)
        if self._active_config and step_name == "align" and self._active_config.resource_phase == "align":
            label = "Выравниваю таймкоды сохранённой речи"
        self._progress_card.set_stage(step_name, label)
        if self._active_index >= 0:
            self._file_queue.set_progress(self._active_index, overall)

    def _on_worker_started(self, _worker_index: int, filename: str):
        self._on_file_started(self._active_index, filename)

    def _on_file_started(self, index: int, filename: str):
        self._active_index = index
        self._file_start_time = time.time()
        if self._auto_speaker_active or self._speaker_jobs is not None:
            self._set_speaker_stage(self._active_path, "running")
        else:
            self._set_file_status(index, FileStatus.PROCESSING)
            if self._active_config and self._active_config.resource_phase == "align":
                self._file_queue.set_stage_label(index, "выравнивание таймкодов")
        total = len(self._file_queue.files)
        self._progress_card.set_file(filename, index, total)

    def _arm_alignment_checkpoint(self, path: Path, config: TranscribeConfig) -> bool:
        # Persist intent before starting ASR. A crash between the atomic
        # checkpoint write and its Qt signal can then resume directly at align.
        location = TranscribeEngine._checkpoint_location(path, config)
        stamp = self._active_source
        if stamp is None or location is None or location[1] != stamp[1] or queue_state.file_fingerprint(path) != stamp:
            self._on_file_error(self._active_index, "Исходная запись изменилась или недоступна.")
            return False
        entry = self._queue_entries[path]
        self._queue_entries[path] = replace(entry, align_checkpoint=location[0].name, align_source=stamp)
        return self._save_queue()

    def _on_checkpoint_ready(self, _worker_index: int, name: str, stamp: queue_state.FileFingerprint | None):
        worker = self._worker
        try:
            path = self._active_path
            entry = self._queue_entries[path]
            if (stamp is None or stamp != entry.align_source or entry.align_checkpoint != name
                    or not self._awaits_alignment(path, self._active_config)):
                self._on_file_error(self._active_index, "Не удалось подтвердить сохранение распознанной речи.")
                return
            self._queue_entries[path] = replace(entry, issue=None)
            self._memory_deferrals.pop(path, None)
            self._oom_baselines.pop(path, None)
            self._set_file_status(self._active_index, FileStatus.PENDING)
            self._refresh_stage_label(path, self._active_index)
            self._save_queue()
            logger.info("Речь распознана, осталось выравнивание: %s", path.name)
        finally:
            if worker is not None:
                worker.acknowledge_result()

    def _on_checkpoint_unavailable(self, _worker_index: int, reason: str, stamp: queue_state.FileFingerprint | None):
        worker = self._worker
        try:
            path = self._active_path
            entry = self._queue_entries[path]
            self._queue_entries[path] = replace(entry, issue=None, align_checkpoint=None, align_source=None)
            self._refresh_stage_label(path, self._active_index)
            if path in self._lost_checkpoints or stamp is None or queue_state.file_fingerprint(path) != stamp:
                self._on_file_error(self._active_index, reason)
                return
            self._lost_checkpoints.add(path)
            self._set_file_status(self._active_index, FileStatus.PENDING)
            self._save_queue()
            logger.warning("Нельзя продолжить выравнивание %s. Повторно проверим ресурсы для распознавания: %s",
                           path.name, reason)
        finally:
            if worker is not None:
                worker.acknowledge_result()

    def _persist_worker_result(self, _worker_index: int, result: TranscribeResult,
                               source_before: queue_state.FileFingerprint | None):
        worker = self._worker
        try:
            if self._speaker_jobs is not None or self._auto_speaker_active:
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
            archive = self._active_archive if self._active_config is not None else self._effective_settings(path).get("archive_mode")
            if self._queue_entries[path].recognition_attempt:
                if self._open_path == path:
                    self._remember_open_result()
                if path in self._dirty_paths:
                    result_versions.save_version(path, source_before, self._current_results[path])
                canonical = queue_state.saved_result_path(path, source_before)
                save_editor_json(result, canonical, source_path=path, auto_speakers=self._active_text_first)
            else:
                result, canonical = self._store_editor_result(path, source_before, result,
                                                              auto_speakers=self._active_text_first)
            completion = queue_state.record_completion(
                path, source_before, {"json": canonical}, no_speech=result.no_speech,
            )
        except Exception as exc:
            logger.warning("Не удалось сохранить результат для %s: %s", path.name, exc)
            replacing = bool(self._queue_entries[path].recognition_attempt)
            self._on_file_error(index, f"Не удалось сохранить результат: {exc}")
            if not replacing:
                self._accept_finished_result(index, path, result, saved=False)
            return
        if self._queue_entries[path].recognition_attempt:
            self._dirty_paths.discard(path)
            self._editor_cells.pop(path, None)
        if self._open_path == path:
            self._result_editor.flush_edit()
        self._accept_finished_result(index, path, result, saved=True)
        auto_speakers = self._active_text_first and completion.diarization_pending
        if completion.has_speaker_labels and not completion.diarization_pending and path in self._batch_speakers:
            self._batch_labelled.add(path)
        queued = self._record_saved_result(index, path, completion, auto_speakers=auto_speakers)
        if self._open_path == path:
            self._save_result_btn.setEnabled(path in self._dirty_paths)
        message = self._file_queue.statuses[index] if queued else "Расшифровка сохранена, очередь не записана"
        self._log_panel.append_log(f"  {message}. Файл: {completion.json_path}")
        if not auto_speakers:
            formats = ["json"] if archive else ["json", "txt", "srt", "docx"]
            self._export_finished_formats(path, result, canonical, formats)

    def _export_finished_formats(self, path: Path, result: TranscribeResult, canonical: Path, formats):
        try:
            stem = self._output_stem(path, self._run_output_dir)
            self._export_formats(result, path, self._run_output_dir, stem, formats, canonical=canonical)
        except (OSError, ValueError, TypeError) as exc:
            warning = f"{path.name}: расшифровка сохранена в {canonical}. Ошибка экспорта: {exc}"
            self._queue_warnings.append(warning)
            logger.warning("%s", warning)
            self.statusBar().showMessage(warning, 10000)

    def _accept_finished_result(self, index: int, path: Path, result: TranscribeResult,
                                *, saved: bool):
        if self._open_path == path:
            self._result_editor.flush_edit()
        if path in self._dirty_paths:
            return
        if not saved or self._open_path == path or self._open_path is None:
            self._current_results[path] = result
        else:
            # Background processing keeps the new archive on disk until opened.
            self._current_results.pop(path, None)
        if self._open_path == path:
            self._show_result(path, result)
        elif self._open_path is None and not self._background_cpu:
            self._file_queue.select_file(index)

    def _store_editor_result(self, path: Path, stamp: queue_state.FileFingerprint,
                            result: TranscribeResult, *, auto_speakers: bool | None = None) -> tuple[TranscribeResult, Path]:
        canonical = queue_state.saved_result_path(path, stamp)
        # A retry may finish after the editor saved newer text for this source.
        saved = self._saved_editor_result(path, stamp)
        if saved is not None:
            result = saved
        if saved is None or not canonical.is_file() or (auto_speakers is not None and result.diarization_pending):
            requested = self._queue_entries[path].auto_speakers if auto_speakers is None else auto_speakers
            save_editor_json(result, canonical, source_path=path, auto_speakers=requested)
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
            save_editor_json(result, destination, source_path=path, auto_speakers=False)
            completion = queue_state.record_completion(path, stamp, {"json": destination}, no_speech=result.no_speech)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Не удалось сохранить метки для %s: %s", path.name, exc)
            reason = f"Не удалось сохранить метки спикеров: {exc}"
            if self._auto_speaker_active:
                self._skip_auto_speakers(index, reason)
            else:
                self._on_speaker_error(index, reason)
            return

        if self._auto_speaker_active and self._queue_entries[path].auto_speakers:
            self._export_finished_formats(path, result, destination, ["json", "txt", "srt", "docx"])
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
        if completion.has_speaker_labels and path in self._batch_speakers:
            self._batch_labelled.add(path)
        self._record_saved_result(index, path, completion)
        self._speakers_saved += 1
        logger.info("Метки спикеров сохранены в редакторе: %s", path.name)

    def _show_result(self, path: Path, result: TranscribeResult):
        self._result_editor.set_preview(False)
        self._record_caption.setText(path.name)
        self._result_editor.load_result(
            result, source_path=path, dirty=path in self._dirty_paths,
            cell=self._editor_cells.get(path),
        )
        self._editor_exportable = True
        self._update_export_controls()
        self._save_result_btn.setEnabled(path in self._dirty_paths or self._queue_entries[path].completion is None)
        self._copy_btn.setEnabled(not result.no_speech)

    def _show_file_status(self, status: str):
        self._result_editor.set_preview(False)
        filename = self._open_path.name if self._open_path else ""
        self._result_editor.set_file_status(filename, status)
        self._editor_exportable = False
        self._update_export_controls()
        self._save_result_btn.setEnabled(False)
        self._copy_btn.setEnabled(False)

    def _set_file_status(self, index: int, status: str, *, reason: str = ""):
        self._file_queue.set_status(index, status, reason=reason)
        if status in _FINISHED_STATUSES:
            self._refresh_stage_label(self._file_queue.files[index], index)
        self._update_record_actions()
        self._update_queue_summary()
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

    def _output_stem(self, path: Path, output_dir: Path, *, partial: bool = False) -> str:
        completion = self._queue_entries[path].completion
        if (not partial and completion is not None and completion.json_path.parent == output_dir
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

        stem = f"{path.stem}.text" if partial else path.stem
        duplicate = any(other != path and other.stem.casefold() == stem.casefold()
                        for other in self._queue_entries)
        if belongs_to_source(stem) or (not duplicate and available(stem)):
            return stem
        suffix = hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:12]
        base = f"{stem}.{suffix}"
        for attempt in count(1):
            candidate = base if attempt == 1 else f"{base}-{attempt}"
            if belongs_to_source(candidate) or available(candidate):
                return candidate

    def _on_file_selected(self, index: int):
        self._flush_workspace_note()
        path = self._file_queue.files[index]
        if self._pages.currentWidget() is self._intake and self._intake_scope != path:
            self._intake.flush_note()
            self._intake_scope = path
            self._sync_intake()
        if self._open_path == path:
            return
        self._remember_open_result()
        self._open_path = path
        self._update_record_actions()
        log_ui_action("queue.open_recording", index=index)
        self._audio.set_source(path)
        result = self._current_results.get(path)
        entry = self._queue_entries.get(path)
        completion = entry.completion if entry is not None else None
        if result is None and completion is not None:
            try:
                offline = not path.exists()
                if not offline and not completion.has_current_transcript(path):
                    raise OSError("Исходник или экспорт изменился.")
                result = self._saved_editor_result(path, completion.source)
                if result is None:
                    old_json, stamp = completion.outputs["json"]
                    if offline and queue_state.file_fingerprint(old_json) != stamp:
                        raise OSError("Сохранённая расшифровка изменилась или недоступна.")
                    result = load_json_result(completion.json_path)
                self._current_results[path] = result
                self._result_sources[path] = completion.source
            except (OSError, ValueError, TypeError, KeyError) as exc:
                logger.warning("Не удалось открыть сохранённый результат для %s: %s", path.name, exc)
                if path.exists():
                    self._queue_entries[path] = queue_state.QueueEntry(path)
                    self._save_queue()
                    self._file_queue.set_status(index, FileStatus.PENDING)
        if result is not None:
            self._show_result(path, result)
        elif self._preview and self._preview[0] == path:
            self._show_preview(path, self._preview[1])
        else:
            self._show_file_status(self._file_queue.statuses[index])

    def _persist_worker_error(self, _worker_index: int, error: str):
        worker = self._worker
        try:
            if self._auto_speaker_active:
                self._skip_auto_speakers(self._active_index, error)
            elif self._speaker_jobs is not None:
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
                if self._auto_speaker_active:
                    self._memory_deferrals.setdefault(path, 0)
                    self._set_speaker_stage(path, "waiting")
                elif (self._active_defer_allowed and self._preview is not None and self._preview[0] == path
                      and self._active_source == source_before):
                    # The worker emits the aligned text before it enters the diarizer.
                    # Commit that text through the normal receipt/export path even on OOM.
                    self._active_text_first = True
                    self._on_file_finished(self._active_index, self._preview[1], source_before)
                    if self._needs_speaker_pass(path):
                        self._set_speaker_stage(path, "waiting")
                        self._memory_deferrals.setdefault(path, 0)
                elif self._recover_alignment_after_oom(path, source_before):
                    return
                else:
                    self._record_issue(self._active_index, reason, source_before, deferred=True)
                if path in self._memory_deferrals:
                    self._memory_deferrals[path] += 1
                    gpu = self._active_config is not None and self._active_config.device == "cuda"
                    mem = get_memory_info(include_gpu=gpu)
                    memory = reason.casefold()
                    baseline = {}
                    ram_error = "озу" in memory or "оперативной памяти" in memory
                    vram_error = "видеопамяти" in memory
                    if not gpu or ram_error or not vram_error:
                        baseline["ОЗУ"] = (mem.ram_free_gb if mem.ram_free_gb is not None else
                                           getattr(self._last_running_memory, "ram_free_gb", None))
                    if gpu and (vram_error or not ram_error):
                        baseline["видеопамяти"] = (mem.vram_free_gb if mem.vram_free_gb is not None else
                                                   getattr(self._last_running_memory, "vram_free_gb", None))
                    self._oom_baselines[path] = baseline
                    if self._needs_speaker_pass(path) and self._memory_deferrals[path] >= _MAX_MEMORY_FAILURES_PER_PASS:
                        self._skip_auto_speakers(self._active_index, f"{reason} Можно продолжить разметку вручную.")
                    logger.info("После освобождения моделей: %s. Автоповтор ждёт прироста %.2f ГБ.",
                                format_memory_summary(mem), _MIN_MEMORY_RECOVERY_GB)
                self._save_queue()
        finally:
            if worker is not None:
                worker.acknowledge_result()

    def _recover_alignment_after_oom(self, path, source_before) -> bool:
        # A combined run can run out of memory after it has already committed
        # ASR. Give the cheaper alignment pass an independent memory check.
        config = self._active_config
        if (self._active_step != "align" or config is None or config.resource_phase is not None
                or source_before is None or queue_state.file_fingerprint(path) != source_before
                or path in self._lost_checkpoints):
            return False
        location = TranscribeEngine._checkpoint_location(path, config)
        if location is None or not location[0].is_file():
            return False
        self._queue_entries[path] = replace(self._queue_entries[path], align_checkpoint=location[0].name,
                                            align_source=source_before, issue=None)
        self._memory_deferrals.pop(path, None)
        self._oom_baselines.pop(path, None)
        self._set_file_status(self._active_index, FileStatus.PENDING)
        self._refresh_stage_label(path, self._active_index)
        self._save_queue()
        logger.info("После нехватки памяти продолжим с выравнивания сохранённой речи: %s", path.name)
        return True

    def _on_file_error(self, index: int, error: str, *, save: bool = True):
        path = self._file_queue.files[index]
        stamp = self._active_source if path == self._active_path else queue_state.file_fingerprint(path)
        self._record_issue(index, error, stamp)
        if save:
            self._save_queue()
        self._queue_errors.append(f"«{path.name}»:\n{error}")

    def _record_issue(self, index: int, reason: str, stamp: queue_state.FileFingerprint | None,
                      *, deferred: bool = False, log_deferral: bool = True):
        path = self._file_queue.files[index]
        issue = queue_state.QueueIssue(stamp, reason, deferred)
        current = issue.is_current(path)
        self._pending_completions.discard(path)
        if self._run_paths is not None:
            if current and deferred and path in self._run_paths:
                self._memory_deferrals.setdefault(path, 0)
            self._run_paths.discard(path)
        if current:
            entry = self._queue_entries[path]
            if entry.recognition_attempt and entry.completion and entry.completion.has_current_transcript(path):
                self._queue_entries[path] = replace(entry, issue=issue if deferred else None,
                                                    recognition_attempt=entry.recognition_attempt if deferred else None,
                                                    align_checkpoint=entry.align_checkpoint if deferred else None,
                                                    align_source=entry.align_source if deferred else None)
                status = FileStatus.DEFERRED if deferred else self._completed_status(path, entry.completion)
                if not deferred:
                    logger.warning("Повторное распознавание остановлено. Предыдущий текст сохранён: %s", reason)
            else:
                self._queue_entries[path] = queue_state.QueueEntry(
                    path, issue=issue, align_checkpoint=entry.align_checkpoint if entry.align_source == stamp else None,
                    align_source=entry.align_source if entry.align_source == stamp else None,
                )
                status = FileStatus.DEFERRED if deferred else FileStatus.ERROR
            self._set_file_status(index, status, reason=reason)
        else:
            self._queue_entries[path] = queue_state.QueueEntry(path)
            self._set_file_status(index, FileStatus.PENDING)
        self._refresh_stage_label(path, index)
        if deferred and log_deferral:
            logger.info("Отложен «%s»: %s", path.name, reason)

    def _restore_speaker_status(self, index: int):
        path = self._file_queue.files[index]
        completion = self._queue_entries[path].completion
        if completion is not None:
            self._set_file_status(index, self._completed_status(path, completion))
            if self._speaker_stages.get(path) == "retry":
                return
            if not self._needs_speaker_pass(path):
                self._set_speaker_stage(path, None)
            else:
                self._set_speaker_stage(path, "queued")

    def _on_speaker_error(self, index: int, error: str):
        path = self._file_queue.files[index]
        self._set_speaker_stage(path, "retry")
        self._restore_speaker_status(index)
        self._queue_errors.append(f"«{path.name}»:\n{error}")

    def _on_queue_finished(self):
        self._memory_timer.stop()
        self._preview = None
        self._active_config = None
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
            if (self._auto_speaker_active and stopped and self._needs_speaker_pass(self._active_path)
                    and self._speaker_stages.get(self._active_path) != "retry"):
                self._set_speaker_stage(self._active_path, "queued")
            elif stopped and status == FileStatus.PROCESSING:
                self._set_file_status(self._active_index, FileStatus.PENDING)
                self._refresh_stage_label(self._active_path, self._active_index)
            elif not self._needs_speaker_pass(self._active_path) and status not in (FileStatus.PENDING, FileStatus.UNSAVED):
                self._run_paths.discard(self._active_path)
        self._auto_speaker_active = False
        self._active_text_first = False
        self._active_defer_allowed = False
        self._active_path = None
        self._active_index = -1
        self._active_source = None
        remaining = self._waiting_indices()
        memory_pause = False
        if not (stopped or self._queue_unsaved or self._close_after_queue):
            if remaining:
                # Reconsider texts skipped by preflight before starting extra speaker work.
                # Native OOM failures still go through the stable recovery guard.
                files = self._file_queue.files
                if all(self._needs_speaker_pass(files[i]) for i in remaining):
                    remaining = [i for i in self._memory_resume_indices() if
                                 self._memory_deferrals.get(files[i]) == 0 and
                                 self._file_queue.statuses[i] == FileStatus.DEFERRED] + remaining
                index = self._admit_next(remaining)
                if index is not None:
                    self._run_paths.add(files[index])
                    self._start_file(files[index])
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
        self._set_running(False)
        self._update_scheduling_controls()

        statuses = list(self._batch_statuses().values())
        total = len(statuses)
        done = statuses.count(FileStatus.DONE)
        text_ready = statuses.count(FileStatus.TEXT_READY)
        no_speech = statuses.count(FileStatus.NO_SPEECH)
        errors = statuses.count(FileStatus.ERROR)
        deferred = statuses.count(FileStatus.DEFERRED)
        paused = (pause_requested or memory_pause) and self._queue_paused and not self._queue_unsaved
        pending_speakers, retry_speakers = self._unfinished_speaker_counts()
        ok = ((not stopped or pause_requested and not remaining) and not self._queue_unsaved
              and errors == 0 and deferred == 0 and not self._queue_errors and not retry_speakers)
        notes = ""
        if not paused and not remaining and not stopped and not self._queue_unsaved:
            if deferred and errors:
                notes = "Обработка завершена · есть сбои и отложенные файлы"
            elif deferred:
                notes = "Обработка завершена · есть отложенные файлы"
            elif errors:
                notes = "Обработка завершена · есть ошибки"
            elif retry_speakers:
                notes = "Текст готов · разметку спикеров можно повторить"
        if memory_pause:
            self._begin_memory_resume("Ожидаю проверки памяти и длительности")
        else:
            self._progress_card.finish(ok=ok, paused=paused, completion_note=notes)
        self._update_queue_summary()

        finished = done + text_ready + no_speech - pending_speakers - retry_speakers
        summary = f"Итог: полностью обработано {finished} из {total}"
        if text_ready:
            summary += f", текст готов: {text_ready}"
        if pending_speakers:
            summary += f", ожидают разметки: {pending_speakers}"
        if retry_speakers:
            summary += f", повторить разметку: {retry_speakers}"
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
        if self._active_index >= 0:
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
            index = self._next_speaker_file(indices)
            if index is not None:
                self._start_file(files[index])
                return
            self._queue_warnings.append(
                "Проверка памяти или длительности остановила дальнейшую разметку. "
                "Готовый текст сохранён. Выберите оставшиеся записи и повторите разметку."
            )
            stopped = True

        self._speaker_jobs = None
        self._set_running(False)
        self._update_scheduling_controls()
        completed = not stopped or pause_requested and not remaining
        self._progress_card.finish(ok=completed and not self._queue_unsaved and not self._queue_errors)
        self._update_queue_summary()
        summary = f"Разметка спикеров сохранена: {self._speakers_saved}"
        if self._queue_errors:
            summary += f", ошибок: {len(self._queue_errors)}"
        if stopped and not completed:
            summary += " · остановлено"
        self._toast(summary)
        logger.info(summary)
        self._after_pass(speaker_only=True)
        if self._memory_resume_timer.isActive():
            if self._memory_resume_indices():
                self._show_memory_wait("Ожидаем освобождения памяти")
            else:
                self._stop_memory_resume()
                self._queue_paused = False
                self._run_paths = None
                self._resume_first_path = None
                self._update_start_btn()

    def _after_pass(self, *, speaker_only: bool = False):
        if self._close_after_queue:
            self._close_after_queue = False
            QTimer.singleShot(0, self.close)
            return

        for problem in dict.fromkeys(self._queue_errors + self._queue_warnings):
            logger.warning("%s", problem)
        if self._queue_errors or self._queue_warnings:
            hint = ("Готовые расшифровки доступны. Подробности разметки — в журнале."
                    if speaker_only else "Подробности обработки — в журнале. Ошибочные записи можно повторить.")
            self.statusBar().showMessage(hint, 12000)
        self._queue_errors.clear()
        self._queue_warnings.clear()

        self._update_retry_btn()
        # Release the cached models after a period of inactivity.
        self._idle_timer.start(_IDLE_UNLOAD_MS)

    # ---------------------------------------------------------------- export
    def _ready_export_paths(self):
        return {path: entry.completion.source for path, entry in self._queue_entries.items()
                if entry.completion and not entry.recognition_attempt}

    def _update_export_controls(self):
        ready = len(self._ready_export_paths())
        current = self._editor_exportable and self._record_stack.currentIndex() == 0
        available = self._batch_export is None
        self._export_current_action.setEnabled(available and current)
        self._export_ready_action.setText(f"Экспортировать все готовые ({ready})")
        self._export_ready_action.setEnabled(available and bool(ready))
        self._export_all_btn.setEnabled(available and (current or bool(ready)))
        self._export_all_btn.setText("Экспортировать" if current or not ready else f"Экспортировать готовые ({ready})")
        self._export_all_btn.setToolTip("Экспортировать открытую запись. В меню доступны все готовые."
                                        if current else "Экспортировать готовые результаты очереди")
        return ready

    def _export_default(self):
        if self._export_current_action.isEnabled():
            self._on_export_all()
        elif self._export_ready_action.isEnabled():
            self._on_export_ready()

    def _selected_formats(self) -> list[str]:
        return [fmt for fmt, cb in self._format_checks.items() if cb.isChecked()]

    def _export_formats(self, result, path, output_dir, stem, formats, *, canonical, note=None):
        output_dir.mkdir(parents=True, exist_ok=True)
        errors = []
        for fmt in formats:
            destination = output_dir / f"{stem}.{fmt}"
            if destination == canonical:
                # The user can set the output directory to result-state itself.
                for number in count(1):
                    destination = output_dir / f"{stem}.export-{number}.{fmt}"
                    if not destination.exists():
                        break
            try:
                if fmt == "json":
                    export_json(result, destination, source_path=path, user_note=note)
                elif note and fmt in ("txt", "docx"):
                    _EXPORT_FUNCS[fmt](result, destination, user_note=note)
                else:
                    _EXPORT_FUNCS[fmt](result, destination)
            except Exception as exc:
                errors.append(f"{destination.name}: {exc}")
                log_ui_action("export.format", format=fmt, success=False)
            else:
                log_ui_action("export.format", format=fmt, success=True,
                              included_note=bool(note) and fmt != "srt")
        if errors:
            raise OSError("\n".join(errors))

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
            if self._queue_entries[path].recognition_attempt:
                result_versions.save_version(path, stamp, result)
            save_editor_json(result, destination, source_path=path, auto_speakers=self._queue_entries[path].auto_speakers)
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
        self._record_saved_result(index, path, completion, preserve_attempt=True)
        self._toast("Правки сохранены в редакторе")

    def _export_recording(self, path, result, output_dir, formats, include_note, *, partial=False):
        stem = self._output_stem(path, output_dir, partial=partial)
        completion = self._queue_entries[path].completion
        canonical = None
        if completion is not None:
            canonical = queue_state.saved_result_path(path, completion.source)
            if completion.json_path != canonical and completion.has_current_transcript(path):
                # Legacy installations may keep the only clean copy in the export directory.
                original = load_json_result(completion.json_path)
                original, canonical = self._store_editor_result(path, completion.source, original)
                receipt = queue_state.record_completion(path, completion.source, {"json": canonical},
                                                        no_speech=original.no_speech)
                if not self._record_saved_result(self._file_queue.files.index(path), path, receipt,
                                                 preserve_attempt=True):
                    raise OSError("Не удалось сохранить очередь перед экспортом.")
            elif completion.json_path != canonical:
                canonical = completion.json_path
        note = self._metadata_for(path).user_note if include_note else None
        self._export_formats(result, path, output_dir, stem, formats, canonical=canonical, note=note)

    def _on_export_all(self):
        self._flush_workspace_note()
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
        partial = self._preview is not None and self._preview[0] == path and path not in self._current_results
        logger.info("Экспорт «%s»: форматы=%s -> %s", path.name, ", ".join(formats), output_dir)

        try:
            self._export_recording(path, result, output_dir, formats, self._include_note.isChecked(), partial=partial)
            if not partial:
                self._current_results[path] = result
            self._success_toast.show_message(
                "Экспортировано",
                f"{', '.join(f.upper() for f in formats)}\n→ {output_dir}",
            )
            self._export_status.setText(f"Сохранено в {output_dir}")
            QTimer.singleShot(4000, lambda: self._export_status.setText(""))
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка экспорта", str(exc))

    def _on_export_ready(self):
        self._flush_workspace_note()
        if self._batch_export is not None:
            return
        records = self._ready_export_paths()
        formats = self._selected_formats()
        if not records or not formats:
            self._toast("Выберите хотя бы один формат" if not formats else "В очереди пока нет готовых результатов")
            return
        output_dir = Path(_load_config().get("output_dir") or DEFAULTS["output_dir"]).resolve()
        self._batch_export = self._export_ready_records(records, output_dir, formats, self._include_note.isChecked())
        self._update_export_controls()
        log_ui_action("export.ready", scope="queue", count=len(records))
        self._batch_timer.start()

    def _advance_batch_export(self):
        # Back off between files so worker signals, memory checks and edits can be handled.
        if self._batch_export is None:
            return
        try:
            if next(self._batch_export, False):
                return
        except Exception as exc:
            logger.exception("Пакетный экспорт прерван")
            self.statusBar().showMessage(f"Экспорт прерван: {exc}", 10000)
        self._batch_timer.stop()
        self._batch_export = None
        self._update_export_controls()

    def _read_ready_result(self, path, stamp):
        entry = self._queue_entries.get(path)
        if not entry or not entry.completion or entry.completion.source != stamp or entry.recognition_attempt:
            raise ValueError("Запись изменилась в очереди.")
        observed = queue_state.file_fingerprint(path)
        if observed is not None and observed != stamp:
            raise ValueError("Исходный файл изменился.")
        if self._open_path == path:
            self._remember_open_result()
        if path in self._dirty_paths and self._result_sources.get(path) == stamp:
            return self._current_results[path]
        receipt_path, receipt_stamp = entry.completion.outputs["json"]
        if queue_state.file_fingerprint(receipt_path) != receipt_stamp:
            raise ValueError("Сохранённая расшифровка изменилась или недоступна.")
        saved = queue_state.existing_saved_result_path(path, stamp)
        return load_json_result(saved if saved.is_file() else receipt_path)

    def _export_ready_records(self, records, output_dir, formats, include_note):
        total = len(records)
        progress = QProgressDialog("", "Остановить экспорт", 0, total, self)
        progress.setWindowTitle("Экспорт готовых записей")
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setMinimumDuration(700)
        progress.setValue(0)
        done = errors = 0
        try:
            for i, (path, stamp) in enumerate(records.items(), 1):
                if progress.wasCanceled():
                    break
                progress.setLabelText(f"Запись {i} из {total} · {path.name}")
                try:
                    self._export_recording(path, self._read_ready_result(path, stamp),
                                           output_dir, formats, include_note)
                except Exception as exc:
                    errors += 1
                    logger.warning("Ошибка экспорта «%s»: %s", path.name, exc)
                else:
                    done += 1
                progress.setValue(i)
                yield True
            summary = f"Экспортировано записей: {done} из {total}"
            if progress.wasCanceled():
                summary += " · экспорт остановлен"
            if errors:
                summary += f" · ошибок: {errors}. Подробности в журнале."
            self._export_status.setText(f"{summary}\n{output_dir}")
            self.statusBar().showMessage(summary, 10000)
            logger.info("%s", summary)
        finally:
            progress.hide()
            progress.deleteLater()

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
        self._sync_intake()
        self._update_record_actions()
        self._update_speaker_controls()
        self._update_retry_btn()
        self._update_start_btn()

    def _update_start_btn(self):
        self._resume_btn.setVisible(self._queue_paused and self._worker is None
                                    and not self._memory_resume_timer.isActive())
        self._refresh_commands()

    def _update_retry_btn(self):
        errors = self._file_queue.failed_indices()
        self._retry_btn.setText(f"Повторить ошибки ({len(errors)})")
        self._retry_btn.setVisible(bool(errors))
        self._retry_btn.setEnabled(not self._queue_unsaved)
        self._refresh_commands()

    def _retry_manual_errors(self):
        self._retry_files(self._file_queue.failed_indices())

    def _on_checked_scope(self):
        self._commands.scope.setCurrentIndex(self._commands.scope.findData("marked"))
        self._refresh_commands()

    def _on_filtered_scope(self):
        if self._commands.scope.currentData() != "marked":
            self._commands.scope.setCurrentIndex(self._commands.scope.findData("visible"))
        self._refresh_commands()

    def _command_paths(self):
        scope = self._commands.scope.currentData()
        if scope == "marked":
            checked = set(self._file_queue.checked_paths())
            return [p for p in self._file_queue.visible_paths() if p in checked]
        if scope == "visible":
            return self._file_queue.visible_paths()
        if scope == "all":
            return self._file_queue.files
        return [self._open_path] if self._open_path is not None else []

    def _transcription_targets(self, paths):
        selected = set(paths)
        running = self._worker is not None or self._queue_paused
        scheduled = (self._run_paths or set()) if running else set()
        return [i for i, (path, status) in enumerate(zip(self._file_queue.files, self._file_queue.statuses))
                if path in selected and path not in scheduled and status in (FileStatus.PENDING, FileStatus.DEFERRED)
                and not self._needs_speaker_pass(path)]

    def _speaker_targets(self, paths):
        jobs = self._selected_speaker_jobs(paths)
        scheduled = {p for p in self._run_paths or () if self._needs_speaker_pass(p)}
        missing = [p for p, job in jobs.items() if not job.has_speaker_labels and p not in scheduled]
        if missing:
            return missing, False
        return [p for p, job in jobs.items() if job.has_speaker_labels and p not in scheduled], True

    def _refresh_commands(self, *_):
        if not hasattr(self, "_intake"):
            return
        paths = self._command_paths()
        indices = self._transcription_targets(paths)
        files = self._file_queue.files
        count = len(indices)
        settings = []
        for i in indices:
            try:
                path = files[i]
                card = self._metadata.get(path)
                settings.append(effective_intake_settings(self._defaults, card.overrides)
                                if card is not None else self._effective_settings(path))
            except (OSError, ValueError):
                continue
        results = {bool(cfg["diarize"] and not cfg["archive_mode"]) for cfg in settings}
        result = "По параметрам записей" if len(results) != 1 else (
            "Текст с разделением на спикеров" if True in results else "Только текст")
        c = self._commands
        jobs = self._selected_speaker_jobs(paths)
        if count:
            c.result.setText("Результат: " + result)
        elif jobs:
            c.result.setText("Текст уже готов")
        else:
            c.result.setText("Нет новых записей в выборе")
        c.result.setToolTip(c.result.text())
        c.result.setEnabled(bool(count))
        c.with_speakers.setChecked(results == {True})
        c.text_only.setChecked(results == {False})
        deferral = {cfg.get("defer_speakers_on_memory", True) for cfg in settings}
        c.deferral_hint.setText("При нехватке памяти разметка начнётся позже автоматически."
                                if deferral == {True} else "Порядок при нехватке памяти задаётся в параметрах записи.")
        self._start_btn.setText(f"Транскрибировать {count} {recordings(count)}" if count else "Транскрибировать запись")
        self._start_btn.setEnabled(bool(count) and not self._speaker_request_block())
        targets, repeat = self._speaker_targets(paths)
        can_run = not self._speaker_request_block() and (not repeat or self._worker is None)
        caption = "Разметить спикеров"
        if targets and repeat:
            caption += " заново"
        elif len(paths) > 1 and targets:
            count_targets = len(targets)
            unit = "записи" if count_targets % 10 == 1 and count_targets % 100 != 11 else "записях"
            caption += f" в {count_targets} {unit}"
        self._rediarize_btn.setText(caption)
        self._rediarize_btn.setEnabled(bool(targets) and can_run)
        c.speaker_options.setEnabled(bool(jobs) and not self._queue_unsaved)
        c.one_speaker.setEnabled(bool(jobs) and self._worker is None and not self._speaker_request_block())
        if jobs and not targets:
            c.speaker_options.setText("Разметка уже в очереди")
        elif len(jobs) == 1:
            try:
                speaker_count = self._effective_settings(next(iter(jobs))).get("speakers") or "авто"
            except (OSError, ValueError):
                speaker_count = "по записи"
            c.speaker_options.setText(f"Число спикеров: {speaker_count}")
        else:
            c.speaker_options.setText("Число спикеров: по записям")
        c.scope_detail.setText(paths[0].name if len(paths)==1 else f"Выбрано записей: {len(paths)}")
        c.scope_detail.setToolTip(c.scope_detail.text())

    def _set_command_result(self, speakers):
        for i in self._transcription_targets(self._command_paths()):
            path = self._file_queue.files[i]
            if not self._edit_scoped_settings(path, {"diarize": speakers, "archive_mode": False}):
                break
        log_ui_action("queue.result_mode", diarize=speakers)
        self._refresh_commands()

    def _transcribe_scope(self):
        indices = self._transcription_targets(self._command_paths())
        if indices and not self._speaker_request_block():
            if self._worker is not None or self._queue_paused:
                self._retry_files(indices)
            else:
                self._queue_errors.clear()
                self._queue_warnings.clear()
                self._start_pass(indices, include_new=False)

    def _open_speaker_options(self):
        paths = list(self._selected_speaker_jobs(self._command_paths()))
        if not paths:
            return
        changes = choose_speaker_settings(self, len(paths), self._effective_settings(paths[0]))
        if changes is not None:
            for path in paths:
                if not self._edit_scoped_settings(path, changes):
                    break
            self._refresh_commands()

    def _edit_scoped_settings(self, path, changes):
        try:
            overrides = {**self._metadata_for(path).overrides, **changes}
            self._metadata[path] = save_recording(path, overrides=overrides)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Параметры записи", f"{path.name}: {exc}")
            return False
        self._file_estimates.pop(path, None)
        self._oom_baselines.pop(path, None)
        self._memory_resume_samples = 0
        return True

    def _run_scoped_speakers(self, *_args, single_speaker=False):
        paths = self._command_paths()
        targets = list(self._selected_speaker_jobs(paths)) if single_speaker else self._speaker_targets(paths)[0]
        if targets:
            self._start_speaker_pass(single_speaker=single_speaker, paths=targets)

    def _track_batch(self, paths, *, reset=False, speakers_only=False):
        if reset:
            self._batch_text.clear()
            self._batch_speakers.clear()
            self._batch_labelled.clear()
        for path in paths:
            entry = self._queue_entries.get(path)
            if entry is None:
                continue
            if speakers_only or self._needs_speaker_pass(path):
                self._batch_speakers.add(path)
                self._batch_labelled.discard(path)
            elif entry.completion is None or entry.recognition_attempt:
                self._batch_text.add(path)
                self._batch_labelled.discard(path)
                card = self._metadata.get(path)
                try:
                    options = (effective_intake_settings(self._defaults, card.overrides)
                               if card else self._effective_settings(path))
                except (ValueError, OSError):
                    continue
                if options["diarize"] and not options["archive_mode"]:
                    self._batch_speakers.add(path)

    def _batch_statuses(self):
        tracked = self._batch_text | self._batch_speakers
        return {p: status for p, status in zip(self._file_queue.files, self._file_queue.statuses)
                if not tracked or p in tracked}

    def _unfinished_speaker_counts(self) -> tuple[int, int]:
        pending = retry = 0
        for path, status in self._batch_statuses().items():
            if status == FileStatus.TEXT_READY and self._needs_speaker_pass(path):
                if self._speaker_stages.get(path) == "retry":
                    retry += 1
                else:
                    pending += 1
        return pending, retry

    def _update_queue_summary(self):
        by_path = self._batch_statuses()
        statuses = list(by_path.values())
        pending, retry = self._unfinished_speaker_counts()
        parts = []
        if self._batch_text or self._batch_speakers:
            finished = {p for p, status in by_path.items() if status in _FINISHED_STATUSES}
            silent = {p for p, status in by_path.items() if status == FileStatus.NO_SPEECH}
            if self._batch_text:
                parts.append(f"Текст {len(self._batch_text & finished)}/{len(self._batch_text)}")
            speakers = self._batch_speakers - silent
            if speakers:
                parts.append(f"Спикеры {len(speakers & self._batch_labelled & finished)}/{len(speakers)}")
            if silent:
                parts.append(f"Без речи: {len(silent)}")
        else:
            ready = sum(status in _FINISHED_STATUSES for status in statuses) - pending - retry
            parts.append(f"Готово {ready} из {len(statuses)}")
        text = "  ·  ".join(parts)
        if pending:
            text += f"  ·  Осталась разметка: {pending}"
        if retry:
            text += f"  ·  Повторить разметку: {retry}"
        waiting = sum(status == FileStatus.DEFERRED or self._speaker_stages.get(p) == "waiting"
                      for p, status in by_path.items())
        if waiting:
            text += f"  ·  Ждут памяти: {waiting}"
        if FileStatus.ERROR in statuses:
            text += f"  ·  Ошибки: {statuses.count(FileStatus.ERROR)}"
        self._progress_card.set_queue_summary(text)

    def closeEvent(self, event):
        self._flush_workspace_note()
        if not self._intake.retry_notes():
            self.statusBar().showMessage("Примечание не сохранено. Проверьте свободное место и повторите сохранение.")
            event.ignore()
            return
        if self._worker is not None:
            event.ignore()
            if self._close_after_queue:
                return
            reply = QMessageBox.question(
                self, "Идёт обработка",
                "Дождаться завершения и сохранения текущего файла, затем закрыть Stenograff?",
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
        self._speaker_index_timer.stop()
        self._save_splitter_state()
        if self._batch_export is not None:
            self._batch_timer.stop()
            self._batch_export.close()
            self._batch_export = None
        logging.getLogger().removeHandler(self._gui_log_handler)
        self._audio.stop()
        self._unload_engine()
        event.accept()

    def _layout_splitters(self):
        return (
            ("workspace_splitter_state", self._workspace_splitter),
            ("media_horizontal_state", getattr(self, "_media_splitter", None)),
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
