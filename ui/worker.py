"""Background worker thread for transcription engine."""

from __future__ import annotations

import dataclasses
import errno
import logging
import threading
import traceback
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from transcribe import (
    Step, TranscribeConfig, TranscribeEngine, TranscribeResult,
    TranscriptionCancelled, describe_error, is_memory_error,
)

from ui.exporters import load_json_result
from ui.queue_state import QueueCompletion, existing_saved_result_path, file_fingerprint

logger = logging.getLogger(__name__)

_ALLOCATION_FAILURES = (
    "out of memory", "not enough memory", "insufficient memory", "bad_alloc",
    "bad allocation", "cannot allocate memory", "can't allocate memory",
    "failed to allocate memory", "error allocating memory", "alloc failed",
    "alloc_failed", "err_memory_allocation", "memoryallocation",
    "paging file is too small",
)


def _is_allocation_failure(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError) or type(exc).__name__ == "OutOfMemoryError":
        return True
    if isinstance(exc, OSError):
        if exc.errno == errno.ENOMEM or getattr(exc, "winerror", None) in (8, 14, 1455):
            return True
    # The legacy is_memory_error also matches any cuDNN/cuBLAS mention and
    # unrelated PyTorch assertions. Require an allocation-specific marker here.
    return any(marker in str(exc).casefold() for marker in _ALLOCATION_FAILURES)


@dataclass(frozen=True)
class SpeakerJob:
    completion: QueueCompletion
    single_speaker: bool = False


class TranscribeWorker(QThread):

    progress = Signal(str, float, str)
    log_message = Signal(str)
    file_started = Signal(int, str)
    file_finished = Signal(int, TranscribeResult, object)
    file_error = Signal(int, str)
    file_memory_error = Signal(int, str, object)
    queue_finished = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._files: list[Path] = []
        self._config: TranscribeConfig | None = None
        self._indices: list[int] | None = None
        self._engine: TranscribeEngine | None = None
        self._owns_engine = True
        self._stop_requested = False
        self._cancel_requested = False
        self._pause_after_current = False
        self._wait_for_save = False
        self._result_saved = threading.Event()
        self._speaker_job: SpeakerJob | None = None
        self._defer_speakers = False
        self._retry_smaller_batch = False
        self._asr_batch_active = False
        self._stop_lock = threading.Lock()
        self._memory_stop_reason: str | None = None

    def setup(self, files: list[Path], config: TranscribeConfig,
              indices: list[int] | None = None,
              engine: TranscribeEngine | None = None, *, wait_for_save: bool = False,
              speaker_job: SpeakerJob | None = None, defer_speakers: bool = False,
              retry_smaller_batch: bool = False):
        """Configure a run.

        `indices` — subset of file positions to process (e.g. only the ones that
        failed last time). Defaults to every file.
        `engine` — a shared, persistent engine to reuse across runs. When given,
        the worker will NOT unload it (the owner manages its lifecycle).
        `retry_smaller_batch` — allow one reduced-batch retry during Whisper inference.
        """
        self._files = list(files)
        self._config = config
        self._indices = list(indices) if indices is not None else None
        self._engine = engine
        self._owns_engine = engine is None
        self._stop_requested = False
        self._cancel_requested = False
        self._pause_after_current = False
        self._wait_for_save = wait_for_save
        self._speaker_job = speaker_job
        self._defer_speakers = defer_speakers
        self._retry_smaller_batch = retry_smaller_batch
        self._memory_stop_reason = None

    @property
    def stop_requested(self) -> bool:
        return self._stop_requested or self._pause_after_current

    @property
    def pause_after_current(self) -> bool:
        return self._pause_after_current

    def set_pause_after_current(self, requested: bool):
        if not self._stop_requested:
            self._pause_after_current = requested

    def request_stop(self):
        with self._stop_lock:
            self._cancel_requested = True
            self._stop_requested = True
            self._pause_after_current = False

    def request_stop_after_current(self):
        with self._stop_lock:
            self._stop_requested = True
            self._pause_after_current = False

    def request_memory_stop(self, reason: str):
        """Cancel the active file cooperatively and leave queue scheduling to the UI."""
        with self._stop_lock:
            if not self._cancel_requested:
                self._memory_stop_reason = reason
                self._cancel_requested = True

    def _clear_memory_stop(self):
        with self._stop_lock:
            if self._memory_stop_reason is not None:
                self._memory_stop_reason = None
                if not self._stop_requested:
                    self._cancel_requested = False

    def acknowledge_result(self):
        self._result_saved.set()

    def run(self):
        engine = self._engine or TranscribeEngine()
        targets = (self._indices if self._indices is not None
                   else list(range(len(self._files))))
        engine_released = False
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

                self._result_saved.clear()
                source_before = None
                memory_failure = False
                engine_released = False
                try:
                    source_before = file_fingerprint(file_path)
                    if self._speaker_job is not None:
                        if source_before != self._speaker_job.completion.source:
                            raise OSError("Исходный файл изменился после транскрибации.")
                        result = self._run_speaker_job(engine, file_path, self._speaker_job)
                    else:
                        result = self._run_with_oom_retry(engine, file_path)
                        if self._defer_speakers and not result.no_speech:
                            result = dataclasses.replace(result, diarization_pending=True)
                    self.file_finished.emit(idx, result, source_before)
                except TranscriptionCancelled:
                    reason = self._memory_stop_reason
                    if reason is None:
                        self.log_message.emit("  Обработка прервана пользователем.")
                        break
                    logger.warning("Обработка %s остановлена из-за нехватки памяти: %s",
                                   file_path.name, reason)
                    memory_failure = True
                    self.file_memory_error.emit(idx, reason, source_before)
                    self.log_message.emit(f"  {reason}")
                except Exception as exc:
                    tb = traceback.format_exc()
                    # Persist the full traceback to the file log so the failure
                    # can be diagnosed later (the UI panel is not saved to disk).
                    logger.error("Не удалось обработать %s | %s: %r\n%s",
                                 file_path.name, type(exc).__name__, exc, tb)
                    memory_failure = _is_allocation_failure(exc)
                    if memory_failure:
                        friendly = self._memory_stop_reason or "Не хватило памяти для обработки файла."
                        self.file_memory_error.emit(idx, friendly, source_before)
                    else:
                        # Keep ordinary engine errors on the ordinary route,
                        # even when the legacy friendly text mistakes them for OOM.
                        friendly = str(exc) if is_memory_error(exc) else describe_error(exc)
                        self.file_error.emit(idx, friendly)
                    self.log_message.emit(f"  ОШИБКА: {friendly}")
                    self.log_message.emit(tb)
                if memory_failure:
                    # Wait until the exception traceback has gone out of scope.
                    # Reload models on the next file instead of reusing caches
                    # from a partial model load or failed native operation.
                    self._release_engine(engine)
                    engine_released = True
                if self._wait_for_save:
                    # The UI writes the export/receipt (or records the failure)
                    # before we start the next file or finish the pass.
                    self._result_saved.wait()
                self._clear_memory_stop()
                if self._pause_after_current:
                    break
        finally:
            # Shared models normally stay warm across files and passes.
            if self._owns_engine and not engine_released:
                self._release_engine(engine)
            self.queue_finished.emit()

    @staticmethod
    def _release_engine(engine: TranscribeEngine):
        unload = getattr(engine, "unload", None)
        if unload is not None:
            try:
                unload()
            except Exception:
                logger.exception("Не удалось выгрузить модели в рабочем потоке")

    def _run_speaker_job(self, engine: TranscribeEngine, path: Path,
                         job: SpeakerJob) -> TranscribeResult:
        completion = job.completion
        saved = existing_saved_result_path(path, completion.source)
        try:
            result = load_json_result(saved)
        except FileNotFoundError:
            output, fingerprint = completion.outputs["json"]
            if file_fingerprint(output) != fingerprint:
                raise OSError("Сохранённый текст изменился. Откройте запись и сохраните актуальный результат.")
            result = load_json_result(output)
        if self._cancel_requested:
            raise TranscriptionCancelled()
        if result.no_speech:
            return result
        if job.single_speaker:
            segments = [dataclasses.replace(segment, speaker="SPEAKER_00") for segment in result.segments]
            if self._cancel_requested:
                raise TranscriptionCancelled()
            self._on_progress(Step.DIARIZE, 1.0, "Назначен один спикер")
            return dataclasses.replace(result, segments=segments, diarization_pending=False)
        return engine.diarize_result(
            path, result, self._config, on_progress=self._on_progress,
            should_stop=lambda: self._cancel_requested,
        )

    def _run_with_oom_retry(self, engine: TranscribeEngine,
                            file_path: Path) -> TranscribeResult:
        """Retry a proven Whisper inference allocation failure at most once."""
        config = self._config
        self._asr_batch_active = False
        callbacks = {
            "on_progress": self._on_progress,
            "should_stop": lambda: self._cancel_requested,
        }
        try:
            return engine.run(file_path, config, **callbacks)
        except Exception as exc:
            if (not self._retry_smaller_batch or not self._asr_batch_active
                    or config.batch_size <= 1 or self.stop_requested
                    or self._cancel_requested or not _is_allocation_failure(exc)):
                raise

        # Leave the exception scope before retrying so the failed attempt's
        # traceback does not keep its audio and inference allocations alive.
        new_batch = max(1, config.batch_size // 2)
        self.log_message.emit(
            f"  Не хватило памяти при «Батч»={config.batch_size}. "
            f"Один повтор с «Батч»={new_batch}."
        )
        logger.warning("OOM на %s при batch=%d, один повтор с batch=%d",
                       file_path.name, config.batch_size, new_batch)
        if self._cancel_requested:
            raise TranscriptionCancelled()
        return engine.run(file_path, dataclasses.replace(config, batch_size=new_batch), **callbacks)

    def _on_progress(self, step: Step, progress: float, msg: str):
        # The initial 0 includes loading the model. Intermediate progress is
        # only emitted by the engine's Whisper inference callback.
        self._asr_batch_active = step == Step.TRANSCRIBE and 0.0 < progress < 1.0
        # The engine already logs each step via the root logger (which feeds
        # the log panel), so we only forward the progress fraction here to
        # avoid duplicated lines in the UI.
        self.progress.emit(step.value, progress, msg)
