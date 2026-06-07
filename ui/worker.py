"""Background worker thread for transcription engine."""

from __future__ import annotations

import logging
import traceback
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from transcribe import (
    Step, TranscribeConfig, TranscribeEngine, TranscribeResult,
    TranscriptionCancelled, describe_error,
)

logger = logging.getLogger(__name__)


class TranscribeWorker(QThread):

    progress = Signal(str, float, str)
    log_message = Signal(str)
    file_started = Signal(int, str)
    file_finished = Signal(int, TranscribeResult)
    file_error = Signal(int, str)
    queue_finished = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._files: list[Path] = []
        self._config: TranscribeConfig | None = None
        self._stop_requested = False

    def setup(self, files: list[Path], config: TranscribeConfig):
        self._files = list(files)
        self._config = config
        self._stop_requested = False

    def request_stop(self):
        self._stop_requested = True

    def run(self):
        engine = TranscribeEngine()
        for idx, file_path in enumerate(self._files):
            if self._stop_requested:
                self.log_message.emit("Обработка остановлена пользователем.")
                break

            self.file_started.emit(idx, file_path.name)
            self.log_message.emit(f"\n{'='*50}")
            self.log_message.emit(f"  Обработка: {file_path.name}")
            self.log_message.emit(f"{'='*50}")

            try:
                result = engine.run(
                    file_path,
                    self._config,
                    on_progress=self._on_progress,
                    should_stop=lambda: self._stop_requested,
                )
                self.file_finished.emit(idx, result)
                self.log_message.emit(
                    f"  Готово: {len(result.segments)} сегм., "
                    f"{len(result.speakers)} спик., "
                    f"{result.duration_processing:.1f}с"
                )
            except TranscriptionCancelled:
                self.log_message.emit("  Обработка прервана пользователем.")
                break
            except Exception as exc:
                tb = traceback.format_exc()
                friendly = describe_error(exc)
                self.file_error.emit(idx, friendly)
                # Friendly summary first, full traceback after for debugging.
                self.log_message.emit(f"  ОШИБКА: {friendly}")
                self.log_message.emit(tb)

        self.queue_finished.emit()

    def _on_progress(self, step: Step, progress: float, msg: str):
        # The engine already logs each step via the root logger (which feeds
        # the log panel), so we only forward the progress fraction here to
        # avoid duplicated lines in the UI.
        self.progress.emit(step.value, progress, msg)
