"""Background worker thread for transcription engine."""

from __future__ import annotations

import dataclasses
import logging
import traceback
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from transcribe import (
    Step, TranscribeConfig, TranscribeEngine, TranscribeResult,
    TranscriptionCancelled, describe_error, is_memory_error,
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
        self._indices: list[int] | None = None
        self._engine: TranscribeEngine | None = None
        self._owns_engine = True
        self._stop_requested = False

    def setup(self, files: list[Path], config: TranscribeConfig,
              indices: list[int] | None = None,
              engine: TranscribeEngine | None = None):
        """Configure a run.

        `indices` — subset of file positions to process (e.g. only the ones that
        failed last time). Defaults to every file.
        `engine` — a shared, persistent engine to reuse across runs. When given,
        the worker will NOT unload it (the owner manages its lifecycle).
        """
        self._files = list(files)
        self._config = config
        self._indices = list(indices) if indices is not None else None
        self._engine = engine
        self._owns_engine = engine is None
        self._stop_requested = False

    def request_stop(self):
        self._stop_requested = True

    def run(self):
        engine = self._engine or TranscribeEngine()
        targets = (self._indices if self._indices is not None
                   else list(range(len(self._files))))
        try:
            for idx in targets:
                if self._stop_requested:
                    self.log_message.emit("Обработка остановлена пользователем.")
                    break
                if not (0 <= idx < len(self._files)):
                    continue
                file_path = self._files[idx]

                self.file_started.emit(idx, file_path.name)
                self.log_message.emit(f"\n{'='*50}")
                self.log_message.emit(f"  Обработка: {file_path.name}")
                self.log_message.emit(f"{'='*50}")

                try:
                    result = self._run_with_oom_retry(engine, file_path)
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
                    # Persist the full traceback to the file log so the failure
                    # can be diagnosed later (the UI panel is not saved to disk).
                    logger.error("Не удалось обработать %s | %s: %r\n%s",
                                 file_path.name, type(exc).__name__, exc, tb)
                    self.file_error.emit(idx, friendly)
                    self.log_message.emit(f"  ОШИБКА: {friendly}")
                    self.log_message.emit(tb)
        finally:
            # Only release models if we created the engine here. A shared engine
            # is reused across runs and freed by its owner (the main window).
            if self._owns_engine:
                engine.unload()
            self.queue_finished.emit()

    def _run_with_oom_retry(self, engine: TranscribeEngine,
                            file_path: Path) -> TranscribeResult:
        """Run one file, automatically retrying with a smaller batch on OOM.

        Lowering the batch size does not reduce transcript quality, so it is done
        without asking. Switching to a smaller model or to the CPU *does* change
        quality/behaviour, so we never do that automatically — instead we stop
        and tell the user to change it manually in the settings.
        """
        batch = self._config.batch_size
        while True:
            cfg = dataclasses.replace(self._config, batch_size=batch)
            try:
                return engine.run(
                    file_path, cfg,
                    on_progress=self._on_progress,
                    should_stop=lambda: self._stop_requested,
                )
            except TranscriptionCancelled:
                raise
            except Exception as exc:
                if is_memory_error(exc) and batch > 1:
                    new_batch = max(1, batch // 2)
                    self.log_message.emit(
                        f"  ⚠ Не хватило памяти при «Батч»={batch}. "
                        f"Повторяю с «Батч»={new_batch}..."
                    )
                    logger.warning("OOM на %s при batch=%d, повтор с batch=%d",
                                   file_path.name, batch, new_batch)
                    batch = new_batch
                    continue
                if is_memory_error(exc) and batch <= 1:
                    self.log_message.emit(
                        "  Память исчерпана даже при «Батч»=1. Дальше можно "
                        "только понизить модель или перейти на CPU — это "
                        "меняет качество, поэтому сделайте это вручную в "
                        "«Настройках»."
                    )
                raise

    def _on_progress(self, step: Step, progress: float, msg: str):
        # The engine already logs each step via the root logger (which feeds
        # the log panel), so we only forward the progress fraction here to
        # avoid duplicated lines in the UI.
        self.progress.emit(step.value, progress, msg)
