"""
Stenograff — transcription engine with speaker diarization.

Usage (CLI):
    python transcribe.py <audio_or_video_file> [options]

Examples:
    python transcribe.py interview.mp4
    python transcribe.py podcast.mp3 --model large-v3-turbo --speakers 3
    python transcribe.py lecture.wav --lang en --no-diarize
"""

from __future__ import annotations

import paths  # noqa: F401  # redirects model caches into the project before torch loads

import argparse
import errno
import gc
import hashlib
import importlib
import inspect
import json
import logging
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

if TYPE_CHECKING:
    import numpy as np
from ui.hardware import cuda_device_available
from ui.queue_state import atomic_write_json

logger = logging.getLogger(__name__)


def __getattr__(name):
    # Keep module access for existing integrations without paying for Torch
    # or WhisperX just to open the queue, editor, or import settings.
    if name in {"torch", "whisperx"}:
        return importlib.import_module(name)
    raise AttributeError(name)


def DiarizationPipeline(*, token, device):
    from whisperx.diarize import DiarizationPipeline as Pipeline
    from setup_speakers import prepared_model
    local = prepared_model(paths.ROOT, report_damage=True)
    if local is not None:
        return Pipeline(model_name=str(local), token=token, device=device)
    return Pipeline(token=token, device=device)


def assign_word_speakers(turns, transcript):
    from whisperx.diarize import assign_word_speakers as assign
    return assign(turns, transcript)


VIDEO_EXTENSIONS = {".mp4", ".webm", ".mkv", ".avi", ".mov"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".wma", ".aac", ".opus"}
SUPPORTED_EXTENSIONS = VIDEO_EXTENSIONS | AUDIO_EXTENSIONS

# Intermediate transcription results are checkpointed here so that a crash or a
# failure in a later step (alignment/diarization) does not throw away the most
# expensive work (the transcription itself).
CHECKPOINT_DIR = Path(__file__).resolve().parent / "result-state" / "checkpoints"
_AUDIO_DECODE_TIMEOUT_SECONDS = 15 * 60
_AUDIO_CANCEL_POLL_SECONDS = 0.25
_AUDIO_TERMINATE_TIMEOUT_SECONDS = 2


def _mem_line(*, include_gpu: bool = True) -> str:
    """Short VRAM/RAM snapshot for the log. Best effort, never raises."""
    parts = []
    try:
        torch = sys.modules.get("torch")
        if include_gpu and torch is not None and torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            used = (total_b - free_b) / 1e9
            parts.append(f"VRAM {used:.1f}/{total_b / 1e9:.1f} ГБ")
    except Exception:
        pass
    try:
        import ctypes

        class _MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        m = _MS()
        m.dwLength = ctypes.sizeof(_MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        avail = m.ullAvailPhys / 1e9
        total = m.ullTotalPhys / 1e9
        parts.append(f"ОЗУ системы {total - avail:.1f}/{total:.1f} ГБ занято")
    except Exception:
        pass
    try:
        if os.name == "nt":
            from ctypes import wintypes

            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            if not ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(-1), ctypes.byref(counters), counters.cb):
                raise ctypes.WinError()
            rss = counters.WorkingSetSize
        else:
            import psutil
            rss = psutil.Process().memory_info().rss
        parts.append(f"ОЗУ процесса {rss / 1e9:.2f} ГБ")
    except Exception:
        pass
    return " | ".join(parts) if parts else "n/d"


def is_video_file(path) -> bool:
    """True if the path looks like a video container (for preview purposes)."""
    from pathlib import Path as _P
    return _P(path).suffix.lower() in VIDEO_EXTENSIONS


_MEMORY_MARKERS = (
    "out of memory", "cuda out of memory", "cuda error: out of memory",
    "cublas", "cudnn", "bad_alloc", "bad allocation", "cudamalloc",
    "not enough memory", "defaultcpuallocator", "can't allocate memory",
    "failed to allocate memory", "mkl_malloc", "alloc failed",
    "paging file is too small", "[enforce fail",
)


def is_memory_error(exc: BaseException) -> bool:
    """True if the exception looks like an out-of-memory / allocation failure."""
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(m in text for m in _MEMORY_MARKERS)


def describe_error(exc: BaseException) -> str:
    """Turn a raw engine exception into a short, actionable message in Russian.

    Memory-exhaustion errors (the most common failure on consumer GPUs) get a
    concrete list of things to try; everything else falls back to the raw text.
    """
    text = f"{type(exc).__name__}: {exc}".lower()
    if any(m in text for m in _MEMORY_MARKERS):
        return (
            "Не хватило памяти (видеопамяти GPU или ОЗУ) для обработки этого файла.\n\n"
            "Что можно сделать:\n"
            "  • Уменьшите «Батч» в быстрых настройках (попробуйте 1 или 2).\n"
            "  • Выберите модель полегче в «Настройках» (large-v3 → medium → small).\n"
            "  • Закройте программы, которые тоже грузят видеопамять "
            "(браузер с видео, игры, другие нейросети).\n"
            "  • Если памяти GPU всё равно мало — переключите устройство на CPU "
            "в «Настройках» (медленнее, но без ограничения видеопамяти)."
        )

    gated_markers = (
        "gatedrepoerror", "gated repo", "401 client error", "unauthorized",
        "is restricted", "must have access", "please log in", "access to model",
        "repositorynotfounderror",
    )
    if any(m in text for m in gated_markers):
        return (
            "Нет доступа к модели диаризации pyannote на Hugging Face (ошибка 401).\n\n"
            "Транскрибация прошла — не удалось только разделение по спикерам.\n\n"
            "Как починить:\n"
            "  1. Войдите на huggingface.co под аккаунтом, к которому привязан токен.\n"
            "  2. Откройте страницы моделей и нажмите «Agree / принять условия»:\n"
            "     • https://huggingface.co/pyannote/speaker-diarization-community-1\n"
            "     • https://huggingface.co/pyannote/segmentation-3.0\n"
            "  3. Проверьте токен в «Настройки → Диаризация» — он должен быть\n"
            "     от Hugging Face и начинаться с «hf_» (а не «ghp_» от GitHub):\n"
            "     https://huggingface.co/settings/tokens\n"
            "  4. Запустите файл заново.\n\n"
            "Если спикеры не нужны — отключите диаризацию в «Настройках», "
            "и транскрибация будет сохраняться без разбивки по спикерам."
        )

    if "output file does not contain any stream" in text:
        return "В файле не найдена аудиодорожка."

    ffmpeg_missing = isinstance(exc, FileNotFoundError) or "no such file or directory: 'ffmpeg'" in text
    if ffmpeg_missing and ("ffmpeg" in text or "winerror 2" in text):
        return (
            "Не удалось декодировать файл — похоже, не найден ffmpeg.\n\n"
            "Установите ffmpeg (https://ffmpeg.org/download.html) и добавьте его в PATH, "
            "затем перезапустите приложение."
        )

    return f"{type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class Step(Enum):
    LOAD_AUDIO = "load_audio"
    TRANSCRIBE = "transcribe"
    ALIGN = "align"
    DIARIZE = "diarize"
    SAVE = "save"


class TranscriptionCancelled(Exception):
    """Raised when the user stops the current processing job."""


class WhisperBatchMemoryError(MemoryError):
    """Whisper ran out of memory inside inference, after loading its model."""


def is_allocation_failure(exc: BaseException) -> bool:
    """Distinguish OOM from other engine errors that merely mention CUDA."""
    if isinstance(exc, MemoryError) or type(exc).__name__ == "OutOfMemoryError":
        return True
    if isinstance(exc, OSError):
        if exc.errno == errno.ENOMEM or getattr(exc, "winerror", None) in (8, 14, 1455):
            return True
    markers = ("out of memory", "not enough memory", "insufficient memory", "bad_alloc",
               "bad allocation", "cannot allocate memory", "can't allocate memory",
               "failed to allocate memory", "error allocating memory", "alloc failed",
               "alloc_failed", "err_memory_allocation", "memoryallocation", "paging file is too small")
    return any(marker in str(exc).casefold() for marker in markers)


# Relative cost of each step — used to drive an honest overall progress bar.
# Transcription dominates wall-clock time, the rest are comparatively cheap.
_STEP_WEIGHTS = {
    Step.LOAD_AUDIO.value: 0.05,
    Step.TRANSCRIBE.value: 0.70,
    Step.ALIGN.value: 0.15,
    Step.DIARIZE.value: 0.10,
}
_STEP_ORDER = [
    Step.LOAD_AUDIO.value, Step.TRANSCRIBE.value,
    Step.ALIGN.value, Step.DIARIZE.value,
]


def overall_progress(step_value: str, progress: float, *, steps=None) -> float:
    """Map a (step, in-step fraction) pair to a 0..1 overall fraction."""
    progress = max(0.0, min(1.0, progress))
    acc = 0.0
    stages = _STEP_ORDER if steps is None else steps
    total = sum(_STEP_WEIGHTS[s] for s in stages) if steps is not None else 1.0
    for s in stages:
        weight = _STEP_WEIGHTS[s]
        if s == step_value:
            return min(1.0, (acc + weight * progress) / total)
        acc += weight
    return 1.0


@dataclass
class TranscribeConfig:
    model_name: str = "large-v3"
    language: str = "ru"
    device: str = "cuda"
    compute_type: str = "float16"
    batch_size: int = 4
    num_speakers: Optional[int] = None
    min_speakers: Optional[int] = None
    max_speakers: Optional[int] = None
    diarize: bool = True
    hf_token: Optional[str] = None
    output_dir: Optional[Path] = None
    cpu_threads: Optional[int] = None
    recognition_attempt: Optional[str] = None
    resource_phase: str | None = None

    @property
    def cpu_thread_limit(self) -> Optional[int]:
        if self.device == "cpu" and self.cpu_threads is not None and self.cpu_threads > 0:
            return self.cpu_threads
        return None

    def __post_init__(self):
        if self.device == "cuda" and not cuda_device_available():
            logger.warning("CUDA not available, falling back to CPU")
            self.device = "cpu"
            self.compute_type = "float32"
        # Note: float32 on CUDA is memory-hungry but a valid user choice; we no
        # longer override it silently. The GUI runs a pre-flight memory check and
        # asks for confirmation before lowering quality (see ui/hardware.py).
        if self.device == "cpu" and self.compute_type == "float16":
            # float16 simply is not supported by ctranslate2 on CPU.
            logger.warning("float16 is not supported on CPU, switching to int8")
            self.compute_type = "int8"


@dataclass
class Segment:
    start: float
    end: float
    text: str
    speaker: str = "UNKNOWN"


@dataclass(frozen=True)
class RecognitionCheckpoint:
    """Durably saved Whisper output ready for a separate alignment pass."""
    name: str


class AlignmentCheckpointUnavailable(RuntimeError):
    """Alignment cannot continue with the currently selected source and settings."""


@dataclass
class TranscribeResult:
    segments: list[Segment] = field(default_factory=list)
    language: str = ""
    duration_audio: float = 0.0
    duration_processing: float = 0.0
    warnings: list[str] = field(default_factory=list)
    diarization_pending: bool = False

    @property
    def speakers(self) -> list[str]:
        return sorted({s.speaker for s in self.segments})

    @property
    def no_speech(self) -> bool:
        return not any(segment.text.strip() for segment in self.segments)


ProgressCallback = Optional[Callable[[Step, float, str], None]]
CancelCallback = Optional[Callable[[], bool]]
PartialCallback = Optional[Callable[[TranscribeResult], None]]


# ---------------------------------------------------------------------------
# Core engine (reusable from GUI)
# ---------------------------------------------------------------------------

class TranscribeEngine:
    """Transcription engine that reuses heavy models across files.

    The Whisper, alignment and diarization models are loaded lazily on the first
    `run()` and cached afterwards. Reloading the large Whisper model for every
    file in a queue is both slow and the cause of out-of-memory crashes on the
    second file: ctranslate2 allocates the model in system RAM (Intel MKL) during
    load, and a back-to-back multi-gigabyte allocation fails before the previous
    one is returned to the OS. Loading once and reusing avoids that entirely.

    A split queue uses `prepare_phase()` to keep one model family warm at a
    time. Its recognition pass returns a local checkpoint for the alignment
    pass; files without speech finish immediately. Call `unload()` when the
    batch is done to release all models.
    """

    def __init__(self):
        self._whisper = None
        self._whisper_key = None
        self._align_cache = None  # (align_model, metadata); not the _align method
        self._align_key = None
        self._diarizer = None
        self._diarizer_key = None

    def run(
        self,
        input_path: Path,
        config: TranscribeConfig,
        on_progress: ProgressCallback = None,
        should_stop: CancelCallback = None,
        *,
        on_partial: PartialCallback = None,
    ) -> TranscribeResult | RecognitionCheckpoint:
        with self._cpu_threads(config.cpu_thread_limit):
            return self._run(input_path, config, on_progress, should_stop, on_partial)

    @staticmethod
    @contextmanager
    def _cpu_threads(limit: Optional[int]):
        if limit is None:
            yield
            return

        import torch
        previous = torch.get_num_threads()
        if previous == limit:
            yield
            return

        torch.set_num_threads(limit)
        try:
            yield
        finally:
            torch.set_num_threads(previous)

    def diarize_result(
        self,
        input_path: Path,
        result: TranscribeResult,
        config: TranscribeConfig,
        *,
        on_progress: ProgressCallback = None,
        should_stop: CancelCallback = None,
    ) -> TranscribeResult:
        """Apply speaker labels to a saved transcript using its existing time ranges."""
        self._check_cancel(should_stop)
        if result.no_speech:
            return replace(result, diarization_pending=False)
        if not self._resolve_hf_token(config):
            raise RuntimeError("Для диаризации нужен токен Hugging Face (Настройки → Диаризация).")

        logger.info("Отдельная диаризация: %s | устройство=%s",
                    input_path.name, config.device)
        self._report(on_progress, Step.DIARIZE, 0.0, "Подготовка аудио для диаризации…")
        timed_segments = {"segments": [
            {"start": segment.start, "end": segment.end} for segment in result.segments
        ]}
        with self._cpu_threads(config.cpu_thread_limit):
            if config.resource_phase == "speakers":
                self.prepare_phase("speakers")
            audio = self._load_audio(input_path, config.cpu_thread_limit, should_stop)
            self._check_cancel(should_stop)
            labeled = self._diarize(audio, timed_segments, config, on_progress, should_stop)

        self._check_cancel(should_stop)
        segments = [
            replace(segment, speaker=label.get("speaker") or "UNKNOWN")
            for segment, label in zip(result.segments, labeled["segments"], strict=True)
        ]
        if not any(segment.text.strip() and segment.speaker != "UNKNOWN" for segment in segments):
            raise RuntimeError("Диаризация не нашла спикеров в таймкодах сохранённого текста.")
        self._report(on_progress, Step.DIARIZE, 1.0, "Разметка спикеров готова")
        return replace(result, segments=segments, diarization_pending=False)

    def _run(
        self,
        input_path: Path,
        config: TranscribeConfig,
        on_progress: ProgressCallback,
        should_stop: CancelCallback,
        on_partial: PartialCallback = None,
    ) -> TranscribeResult | RecognitionCheckpoint:
        t_start = time.monotonic()
        warnings: list[str] = []

        logger.info("Файл: %s | модель=%s | устройство=%s/%s | батч=%d | "
                    "диаризация=%s", input_path.name, config.model_name,
                    config.device, config.compute_type, config.batch_size,
                    "да" if config.diarize else "нет")
        logger.info("Память перед обработкой: %s", _mem_line(include_gpu=config.device == "cuda"))

        self._check_cancel(should_stop)
        phase = config.resource_phase
        if phase is not None:
            if phase not in ("recognize", "align"):
                raise ValueError(f"Неизвестный этап распознавания: {phase}")
            self.prepare_phase(phase)
        checkpoint = self._checkpoint_location(input_path, config)
        raw = self._load_checkpoint(*checkpoint) if checkpoint is not None else None
        if phase == "align" and raw is None:
            raise AlignmentCheckpointUnavailable(
                "Контрольная точка текста отсутствует или повреждена. Нужно повторить распознавание."
            )
        has_speech = raw is not None and any(s["text"].strip() for s in raw["segments"])
        if phase == "recognize" and has_speech:
            logger.info("Текст уже сохранён для выравнивания: %s", checkpoint[0].name)
            return RecognitionCheckpoint(checkpoint[0].name)

        t_step = time.time()
        prior_processing = raw.get("duration_processing") if phase == "align" and raw is not None else 0
        if not self._valid_seconds(prior_processing):
            prior_processing = 0
        duration_audio = raw.get("duration_audio") if raw is not None else None
        reuse_timing = raw is not None and (
            not has_speech
            or (raw.get("stage") == "aligned" and (not config.diarize or config.num_speakers == 1))
        )
        audio = None
        if reuse_timing and self._valid_seconds(duration_audio):
            self._report(on_progress, Step.LOAD_AUDIO, 1.0, "Длительность записи восстановлена")
        else:
            self._report(on_progress, Step.LOAD_AUDIO, 0.0, "Загрузка аудио…")
            audio = self._load_audio(input_path, config.cpu_thread_limit, should_stop)
            duration_audio = len(audio) / 16_000
            self._report(on_progress, Step.LOAD_AUDIO, 1.0,
                         f"Аудио загружено ({duration_audio:.0f} с)")
            logger.info("Шаг «загрузка аудио»: %.1f с (длительность аудио %.0f с)",
                        time.time() - t_step, duration_audio)

        self._check_cancel(should_stop)
        t_step = time.time()
        if raw is not None:
            logger.info("Найден чекпоинт транскрибации — пропускаю распознавание")
            if phase != "align":
                self._report(on_progress, Step.TRANSCRIBE, 1.0,
                             f"Восстановлен текст из контрольной точки · фрагментов: {len(raw['segments'])}")
        else:
            self._report(on_progress, Step.TRANSCRIBE, 0.0,
                         f"Распознавание речи · {config.model_name}")
            if duration_audio:
                raw = self._transcribe(audio, config, on_progress, should_stop)
            else:
                raw = {"language": config.language, "segments": []}
            has_speech = any(s["text"].strip() for s in raw["segments"])
            self._report(on_progress, Step.TRANSCRIBE, 1.0,
                         f"Речь распознана · фрагментов: {len(raw['segments'])}")
            if checkpoint is not None and checkpoint == self._checkpoint_location(input_path, config):
                self._save_checkpoint(*checkpoint, raw, config.language, duration_audio=duration_audio,
                                      duration_processing=time.monotonic() - t_start,
                                      required=phase == "recognize" and has_speech)
            elif phase == "recognize":
                raise OSError("Не удалось сохранить текст: исходный файл недоступен или изменился.")
        logger.info("Шаг «транскрибация»: %.1f с, сегментов: %d | память: %s",
                    time.time() - t_step, len(raw["segments"]), _mem_line(include_gpu=config.device == "cuda"))

        self._check_cancel(should_stop)
        if not has_speech:
            logger.info("Речь не обнаружена — выравнивание и диаризация пропущены")
            return TranscribeResult(
                language=raw.get("language") or config.language,
                duration_audio=duration_audio,
                duration_processing=prior_processing + (time.monotonic() - t_start),
            )

        if phase == "recognize":
            return RecognitionCheckpoint(checkpoint[0].name)

        t_step = time.time()
        if raw.get("stage") == "aligned":
            aligned = raw
            logger.info("Восстановлены выровненные таймкоды; повторное выравнивание пропущено")
        else:
            self._report(on_progress, Step.ALIGN, 0.0, "Выравнивание таймкодов…")
            aligned = self._align(audio, raw, config)
            if checkpoint is not None and checkpoint == self._checkpoint_location(input_path, config):
                self._save_checkpoint(*checkpoint, aligned, config.language, stage="aligned",
                                      duration_audio=duration_audio,
                                      duration_processing=prior_processing + (time.monotonic() - t_start))
        self._check_cancel(should_stop)
        self._report(on_progress, Step.ALIGN, 1.0, "Текст и таймкоды готовы")
        logger.info("Шаг «выравнивание»: %.1f с", time.time() - t_step)

        if config.diarize and config.num_speakers == 1:
            for segment in aligned["segments"]:
                segment["speaker"] = "SPEAKER_00"
            self._report(on_progress, Step.DIARIZE, 1.0, "Назначен один спикер")
        elif config.diarize and self._resolve_hf_token(config):
            if on_partial is not None:
                # Materialize a separate set of segments before the pipeline annotates them.
                partial = self._build_result(aligned, config.language, duration_audio)
                partial.duration_processing = prior_processing + (time.monotonic() - t_start)
                partial.diarization_pending = True
                on_partial(partial)
            self._check_cancel(should_stop)
            t_step = time.time()
            try:
                if phase == "align":
                    self.prepare_phase("speakers")
                aligned = self._diarize(audio, aligned, config, on_progress, should_stop)
                self._check_cancel(should_stop)
                n_speakers = len({s["speaker"] for s in aligned["segments"]
                                  if s.get("text", "").strip() and s.get("speaker") not in (None, "", "UNKNOWN")})
                if not n_speakers:
                    raise ValueError("Разметка не нашла спикеров в таймкодах распознанной речи.")
                self._report(on_progress, Step.DIARIZE, 1.0,
                             f"Разметка готова · спикеров: {n_speakers}")
                logger.info("Шаг «диаризация»: %.1f с, спикеров: %d",
                            time.time() - t_step, n_speakers)
            except TranscriptionCancelled:
                raise
            except Exception as exc:
                if on_partial is not None and is_allocation_failure(exc):
                    # The UI already has the text. Leave only this file pending
                    # and allow the scheduler to retry after memory is available.
                    raise
                # Don't throw away a finished transcript just because speaker
                # splitting failed (e.g. gated pyannote model / bad HF token).
                logger.warning("Diarization failed, keeping transcript without "
                               "speaker labels: %s", exc)
                self._report(on_progress, Step.DIARIZE, 1.0,
                             "Разметку спикеров можно повторить")
                warnings.append(describe_error(exc))
        elif config.diarize:
            msg = ("Диаризация пропущена: не найден токен HuggingFace "
                   "(Настройки → Диаризация).")
            logger.warning(msg)
            warnings.append(msg)

        self._check_cancel(should_stop)
        result = self._build_result(aligned, config.language, duration_audio)
        result.warnings = warnings
        result.diarization_pending = bool(config.diarize and warnings and not result.no_speech)
        result.duration_processing = prior_processing + (time.monotonic() - t_start)
        logger.info("Готово за %.1f с | память после: %s",
                    result.duration_processing, _mem_line(include_gpu=config.device == "cuda"))
        return result

    # -- pipeline steps --

    @staticmethod
    def _load_audio(
        input_path: Path, cpu_thread_limit: Optional[int], should_stop: CancelCallback = None,
    ) -> np.ndarray:
        TranscribeEngine._check_cancel(should_stop)
        threads = str(cpu_thread_limit or 0)
        command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", threads]
        if cpu_thread_limit is not None:
            command.extend(["-filter_threads", threads])
        command.extend(["-i", str(input_path), "-vn", "-ac", "1", "-ar", "16000",
                        "-acodec", "pcm_s16le", "-f", "s16le", "-"])
        deadline = time.monotonic() + _AUDIO_DECODE_TIMEOUT_SECONDS
        with (
            subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process,
            ThreadPoolExecutor(max_workers=1) as pipe_reader,
        ):
            # Drain both pipes once. Repeating communicate() with short timeouts
            # can copy partial PCM on every poll on some platforms.
            try:
                output = pipe_reader.submit(process.communicate)
                while True:
                    TranscribeEngine._check_cancel(should_stop)
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            "Не удалось декодировать аудио: FFmpeg превысил лимит "
                            f"в {_AUDIO_DECODE_TIMEOUT_SECONDS:g} с."
                        )
                    completed, _ = wait([output], timeout=min(remaining, _AUDIO_CANCEL_POLL_SECONDS))
                    if completed:
                        break
                TranscribeEngine._check_cancel(should_stop)
                stdout, stderr = output.result()
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=_AUDIO_TERMINATE_TIMEOUT_SECONDS)
                    except subprocess.TimeoutExpired:
                        process.kill()
                raise
            if process.returncode:
                details = stderr.decode(errors="replace").strip() or f"код FFmpeg: {process.returncode}"
                raise RuntimeError(f"Не удалось декодировать аудио: {details}")

        import numpy as np
        pcm = np.frombuffer(stdout, dtype="<i2").astype(np.float32)
        pcm /= 32768.0
        return pcm

    def _transcribe(self, audio, config: TranscribeConfig,
                    on_progress: ProgressCallback,
                    should_stop: CancelCallback = None) -> dict:
        model = self._load_whisper(config)

        last_pct = -1

        def _on_chunk(percent: float):
            # whisperX reports 0..100 across speech chunks; throttle to whole
            # percents to avoid redundant signal/redraw churn. Also the only
            # place we can honour a cancel request *inside* the long transcribe
            # step, so the user does not have to wait for it to finish.
            nonlocal last_pct
            if should_stop and should_stop():
                raise TranscriptionCancelled()
            pct = int(percent)
            if pct != last_pct:
                last_pct = pct
                self._report_progress(on_progress, Step.TRANSCRIBE, percent / 100.0)

        kwargs = dict(
            batch_size=config.batch_size,
            language=config.language,
            print_progress=False,
        )
        if "progress_callback" in inspect.signature(model.transcribe).parameters:
            kwargs["progress_callback"] = _on_chunk

        try:
            return model.transcribe(audio, **kwargs)
        except Exception as exc:
            # Some backends allocate the first batch before reporting any progress.
            if is_allocation_failure(exc):
                raise WhisperBatchMemoryError(str(exc)) from exc
            raise

    def _align(self, audio, raw: dict, config: TranscribeConfig) -> dict:
        import whisperx
        align_model, metadata = self._load_align(config)
        result = whisperx.align(
            raw["segments"], align_model, metadata,
            audio, config.device, return_char_alignments=False,
        )
        return result

    def _diarize(
        self, audio, aligned: dict, config: TranscribeConfig,
        on_progress: ProgressCallback = None, should_stop: CancelCallback = None,
    ) -> dict:
        import pandas as pd
        import torch
        from threadpoolctl import threadpool_limits
        self._check_cancel(should_stop)
        self._report(on_progress, Step.DIARIZE, 0.0, "Подготовка модели диаризации…")
        pipeline = self._load_diarizer(config)
        self._check_cancel(should_stop)

        segmentation_started = time.perf_counter()
        embeddings_started = None
        grouping_started = None
        last_percent = 5
        self._report(on_progress, Step.DIARIZE, 0.05, "Анализ участков речи…")

        def hook(step, artifact, file=None, total=None, completed=None):
            nonlocal embeddings_started, grouping_started, last_percent
            self._check_cancel(should_stop)
            if step == "speaker_counting":
                logger.info("Диаризация · анализ участков речи: %.2f с",
                            time.perf_counter() - segmentation_started)
            elif step == "embeddings" and embeddings_started is None:
                embeddings_started = time.perf_counter()
                self._report(on_progress, Step.DIARIZE, 0.45, "Извлечение признаков голосов…")
                last_percent = 45

            if step == "embeddings" and total is None and artifact is not None:
                grouping_started = time.perf_counter()
                logger.info("Диаризация · извлечение признаков голосов: %.2f с",
                            grouping_started - embeddings_started)
                self._report(on_progress, Step.DIARIZE, 0.90, "Группировка голосов…")
                last_percent = 90
                self._check_cancel(should_stop)

            if total is None or total <= 0 or completed is None:
                return
            if step == "segmentation":
                start, end = 5, 45
            elif step == "embeddings":
                start, end = 45, 90
            else:
                return
            percent = int(start + (end - start) * min(completed / total, 1.0))
            if percent > last_percent:
                last_percent = percent
                self._report_progress(on_progress, Step.DIARIZE, percent / 100)

        # WhisperX's callback collapses progress into one number. The underlying
        # pyannote hook includes the stage and each batch's completion count.
        limit = config.cpu_thread_limit
        blas_limit = threadpool_limits(limits=limit, user_api="blas") if limit is not None else nullcontext()
        with blas_limit:
            output = pipeline.model(
                {"waveform": torch.from_numpy(audio[None, :]), "sample_rate": 16_000},
                num_speakers=config.num_speakers,
                min_speakers=config.min_speakers,
                max_speakers=config.max_speakers,
                hook=hook,
            )
        self._check_cancel(should_stop)
        if grouping_started is not None:
            # pyannote's native hook has no clustering-only completion event.
            logger.info("Диаризация · кластеризация и сборка разметки: %.2f с",
                        time.perf_counter() - grouping_started)

        self._report(on_progress, Step.DIARIZE, 0.99, "Привязка спикеров к репликам…")
        timeline = getattr(output, "speaker_diarization", output)
        turns = pd.DataFrame.from_records(
            ((turn.start, turn.end, speaker) for turn, _, speaker in timeline.itertracks(yield_label=True)),
            columns=["start", "end", "speaker"],
        )
        return assign_word_speakers(turns, aligned)

    # -- model cache --

    @staticmethod
    def _whisper_cache_key(config: TranscribeConfig):
        return (config.model_name, config.device, config.compute_type,
                config.language, config.cpu_thread_limit)

    @staticmethod
    def _align_cache_key(config: TranscribeConfig):
        return config.language, config.device

    @staticmethod
    def _diarizer_cache_key(config: TranscribeConfig):
        return config.device, (config.hf_token or "").strip() or None

    def cached_models(self, config: TranscribeConfig) -> frozenset[str]:
        """Report resident models compatible with the supplied settings."""
        cached = set()
        if self._whisper is not None and self._whisper_key == self._whisper_cache_key(config):
            cached.add("whisper")
        if self._align_cache is not None and self._align_key == self._align_cache_key(config):
            cached.add("align")
        # A token from the environment or on-disk cache is resolved only by the worker.
        if self._diarizer is not None and self._diarizer_key == self._diarizer_cache_key(config):
            cached.add("diarize")
        return frozenset(cached)

    def _load_whisper(self, config: TranscribeConfig):
        import whisperx
        limit = config.cpu_thread_limit
        key = self._whisper_cache_key(config)
        if self._whisper is None or self._whisper_key != key:
            self._release_whisper()
            options = {"threads": limit} if limit is not None else {}
            if paths.has_full_model_pack() and config.model_name in {"tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"}:
                options["local_files_only"] = True
            self._whisper = whisperx.load_model(
                config.model_name,
                device=config.device,
                compute_type=config.compute_type,
                language=config.language,
                **options,
            )
            self._whisper_key = key
        return self._whisper

    def _load_align(self, config: TranscribeConfig):
        import whisperx
        key = self._align_cache_key(config)
        if self._align_cache is None or self._align_key != key:
            self._release_align()
            options = {}
            if config.language == "ru" and paths.has_full_model_pack():
                options.update(model_cache_only=True, model_dir=str(paths.MODELS_CACHE / "huggingface"))
            self._align_cache = whisperx.load_align_model(
                language_code=config.language, device=config.device, **options,
            )
            self._align_key = key
        return self._align_cache

    def _load_diarizer(self, config: TranscribeConfig):
        key = self._diarizer_cache_key(config)
        if self._diarizer is not None and self._diarizer_key == key:
            logger.info("Диаризация · повторное использование загруженной модели")
            return self._diarizer

        started = time.perf_counter()
        self._release_diarizer()
        device, token = key
        self._diarizer = DiarizationPipeline(token=token, device=device)
        self._diarizer_key = key
        logger.info("Диаризация · загрузка модели: %.2f с", time.perf_counter() - started)
        return self._diarizer

    def prepare_phase(self, phase: str) -> bool:
        """Retain the model used by this pass and release the other model families."""
        if phase not in ("recognize", "align", "speakers"):
            raise ValueError(f"Неизвестный этап обработки: {phase}")
        released = False
        if phase != "recognize" and self._whisper is not None:
            self._release_whisper()
            released = True
        if phase != "align" and self._align_cache is not None:
            self._release_align()
            released = True
        if phase != "speakers" and self._diarizer is not None:
            self._release_diarizer()
            released = True
        if released:
            self._free_vram()
            logger.info("Выгружены модели других этапов перед %s", phase)
        return released

    def unload(self):
        """Release every cached model and free GPU/CPU memory.

        Call this once after a whole batch of files has been processed.
        """
        torch = sys.modules.get("torch")
        gpu = torch is not None and torch.cuda.is_initialized()
        before = _mem_line(include_gpu=gpu)
        self._release_whisper()
        self._release_align()
        self._release_diarizer()
        self._free_vram()
        logger.info("Выгрузка моделей · до: %s · после: %s", before, _mem_line(include_gpu=gpu))

    def _release_whisper(self):
        # WhisperX -> faster-whisper -> CTranslate2. Its allocator has its
        # own cache, independent of torch.cuda.empty_cache().
        wrapped = getattr(self._whisper, "model", None)
        backend = getattr(wrapped, "model", None)
        unload = getattr(backend, "unload_model", None)
        if callable(unload):
            try:
                unload(to_cpu=False)
            except Exception:
                logger.warning("Не удалось явно выгрузить Whisper из CTranslate2", exc_info=True)
        self._whisper = None
        self._whisper_key = None

    def _release_align(self):
        self._align_cache = None
        self._align_key = None

    def _release_diarizer(self):
        self._diarizer = None
        self._diarizer_key = None

    # -- checkpoints (resume the expensive transcription step) --

    @staticmethod
    def _checkpoint_location(input_path: Path, config: TranscribeConfig) -> tuple[Path, int] | None:
        try:
            st = input_path.stat()
            sig = f"{input_path.resolve()}|{st.st_size}|{int(st.st_mtime)}|" \
                  f"{config.model_name}|{config.language}|{config.device}|{config.compute_type}"
        except OSError:
            return None
        # A change in model, language, device or precision must run recognition
        # again. Batch changes only determine how that same workload is split.
        if config.recognition_attempt:
            sig += f"|{config.recognition_attempt}"
        digest = hashlib.sha1(sig.encode("utf-8")).hexdigest()[:16]
        return CHECKPOINT_DIR / f"{input_path.stem}.{digest}.json", st.st_mtime_ns

    def _save_checkpoint(self, path: Path, source_mtime_ns: int, raw: dict, default_language: str,
                         *, stage: str = "transcribed", duration_audio: float,
                         duration_processing: float, required: bool = False):
        try:
            payload = {
                "stage": stage,
                "segments": raw.get("segments", []),
                "language": raw.get("language", default_language),
                "source_mtime_ns": source_mtime_ns,
                "duration_audio": duration_audio,
                "duration_processing": duration_processing,
            }
            atomic_write_json(path, payload)
        except (OSError, ValueError, TypeError) as exc:
            if required:
                if is_allocation_failure(exc):
                    raise
                raise OSError(f"Не удалось сохранить контрольную точку текста: {exc}") from exc
            logger.warning("Не удалось сохранить контрольную точку %s: %s", stage, exc)

    @staticmethod
    def _valid_seconds(value) -> bool:
        return type(value) in (float, int) and 0 <= value <= sys.float_info.max

    def _load_checkpoint(self, path: Path, source_mtime_ns: int) -> Optional[dict]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                if data.get("stage") not in (None, "transcribed", "aligned"):
                    return None
                snapshot_mtime = data.get("source_mtime_ns")
                if snapshot_mtime is None:
                    if path.stat().st_mtime_ns < source_mtime_ns:
                        return None
                elif snapshot_mtime != source_mtime_ns:
                    return None
                segments = data.get("segments")
                if isinstance(segments, list) and all(
                    isinstance(segment, dict) and isinstance(segment.get("text"), str)
                    for segment in segments
                ):
                    if any(not (self._valid_seconds(seg.get("start")) and self._valid_seconds(seg.get("end"))
                                and seg["end"] >= seg["start"])
                           for seg in segments if seg["text"].strip() or data.get("stage") == "aligned"):
                        return None
                    return data
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            logger.debug("Чекпоинт повреждён, игнорирую: %s", exc)
        return None

    # -- helpers --

    @staticmethod
    def _check_cancel(should_stop: CancelCallback):
        if should_stop and should_stop():
            raise TranscriptionCancelled()

    @staticmethod
    def _resolve_hf_token(config: TranscribeConfig) -> bool:
        """Find an HF token from settings / env / cache, cleaned of whitespace.

        Also warns if the token clearly is not a Hugging Face token (the most
        common mistake is pasting a GitHub `ghp_...` token into the HF field).
        """
        def _clean(value: Optional[str]) -> Optional[str]:
            value = (value or "").strip()
            return value or None

        token = _clean(config.hf_token)
        if not token:
            token = _clean(os.environ.get("HF_TOKEN"))
        if not token:
            token_path = Path(os.environ["HF_HOME"]) / "token"
            if token_path.exists():
                token = _clean(token_path.read_text())

        config.hf_token = token
        if not token:
            return False

        if not token.startswith("hf_"):
            logger.warning(
                "Токен Hugging Face обычно начинается с 'hf_'. Похоже, вставлен "
                "ключ от другого сервиса (например, GitHub 'ghp_...'). "
                "Проверьте токен в «Настройки → Диаризация»: "
                "https://huggingface.co/settings/tokens"
            )
        return True

    @staticmethod
    def _free_vram():
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized():
            torch.cuda.empty_cache()

    @staticmethod
    def _report(cb: ProgressCallback, step: Step, progress: float, msg: str):
        logger.info("[%s] %s", step.value, msg)
        if cb:
            cb(step, progress, msg)

    @staticmethod
    def _report_progress(cb: ProgressCallback, step: Step, progress: float):
        # Frequent in-step tick: empty msg signals "update the bar only, do not
        # log" so we don't flood the log panel / terminal with hundreds of lines.
        if cb:
            cb(step, progress, "")

    @staticmethod
    def _build_result(data: dict, language: str,
                      duration_audio: float) -> TranscribeResult:
        segments = []
        for seg in data.get("segments", []):
            segments.append(Segment(
                start=seg["start"],
                end=seg["end"],
                text=seg.get("text", "").strip(),
                speaker=seg.get("speaker", "UNKNOWN"),
            ))
        return TranscribeResult(
            segments=segments,
            language=language,
            duration_audio=duration_audio,
        )


# ---------------------------------------------------------------------------
# Output formatters
# ---------------------------------------------------------------------------

def _ts(seconds: float) -> str:
    """HH:MM:SS,mmm for SRT."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _ts_short(seconds: float) -> str:
    """Compact timestamp for TXT."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def save_txt(result: TranscribeResult, path: Path) -> Path:
    with open(path, "w", encoding="utf-8") as f:
        for seg in result.segments:
            f.write(
                f"[{_ts_short(seg.start)} - {_ts_short(seg.end)}] "
                f"{seg.speaker}: {seg.text}\n"
            )
    return path


def save_srt(result: TranscribeResult, path: Path) -> Path:
    with open(path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(result.segments, 1):
            f.write(f"{i}\n")
            f.write(f"{_ts(seg.start)} --> {_ts(seg.end)}\n")
            f.write(f"[{seg.speaker}] {seg.text}\n\n")
    return path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

_STEP_PREFIX = {
    Step.LOAD_AUDIO: "[1/4]",
    Step.TRANSCRIBE: "[2/4]",
    Step.ALIGN:      "[3/4]",
    Step.DIARIZE:    "[4/4]",
    Step.SAVE:       "[save]",
}

_STEP_LABEL = {
    Step.LOAD_AUDIO: "Загрузка аудио",
    Step.TRANSCRIBE: "Транскрибация",
    Step.ALIGN:      "Выравнивание слов",
    Step.DIARIZE:    "Разделение по спикерам",
    Step.SAVE:       "Сохранение",
}


def build_cli_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Transcribe audio/video with speaker diarization (whisperX)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Supported formats: " + ", ".join(sorted(SUPPORTED_EXTENSIONS)),
    )
    p.add_argument("input", help="Path to audio or video file")
    p.add_argument("--model", default="large-v3",
                   help="Whisper model (default: large-v3)")
    p.add_argument("--lang", default="ru",
                   help="Language code (default: ru)")
    p.add_argument("--speakers", type=int, default=None,
                   help="Exact number of speakers (improves diarization)")
    p.add_argument("--min-speakers", type=int, default=None)
    p.add_argument("--max-speakers", type=int, default=None)
    p.add_argument("--hf-token", default=None,
                   help="HuggingFace token for diarization")
    p.add_argument("--no-diarize", action="store_true",
                   help="Skip speaker diarization")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--compute-type", default="float16",
                   choices=["float16", "int8", "float32"])
    p.add_argument("--batch-size", type=int, default=4,
                   help="Batch size (default: 4, reduce to 1 if OOM)")
    p.add_argument("--output-dir", default=None,
                   help="Output directory (default: same as input)")
    p.add_argument("--no-anim", action="store_true",
                   help="Disable the kitten progress animation")
    return p


def main():
    parser = build_cli_parser()
    args = parser.parse_args()

    # Keep engine INFO logs quiet on the live line; the progress callback
    # prints every step as a permanent line above the animation instead.
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: file not found — {input_path}", file=sys.stderr)
        sys.exit(1)
    if input_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        print(f"Warning: unknown format {input_path.suffix}, trying anyway...",
              file=sys.stderr)

    config = TranscribeConfig(
        model_name=args.model,
        language=args.lang,
        device=args.device,
        compute_type=args.compute_type,
        batch_size=args.batch_size,
        num_speakers=args.speakers,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
        diarize=not args.no_diarize,
        hf_token=args.hf_token,
        output_dir=Path(args.output_dir) if args.output_dir else None,
    )

    print(f"\n{'=' * 50}")
    print(f"  Stenograff")
    print(f"{'=' * 50}")
    print(f"  File:     {input_path.name}")
    print(f"  Model:    {config.model_name}")
    print(f"  Language: {config.language}")
    print(f"  Device:   {config.device} ({config.compute_type})")
    print(f"  Batch:    {config.batch_size}")
    print(f"  Diarize:  {'yes' if config.diarize else 'no'}")
    print(f"{'=' * 50}\n")

    from cli_anim import CliAnimator

    animator = CliAnimator(enabled=not args.no_anim)
    last_label = _STEP_LABEL[Step.LOAD_AUDIO]

    def on_progress(step: Step, progress: float, msg: str):
        nonlocal last_label
        label = _STEP_LABEL.get(step, last_label)
        last_label = label
        # Non-empty msg is a milestone -> print a permanent line; an empty msg
        # is a frequent in-step tick -> just advance the bar.
        if msg:
            animator.log(f"  {_STEP_PREFIX.get(step, '[??]')} {msg}")
        animator.update(overall_progress(step.value, progress), label)

    engine = TranscribeEngine()
    animator.start()
    try:
        result = engine.run(input_path, config, on_progress=on_progress)
        animator.update(1.0, "Готово")
    finally:
        animator.stop()

    for warn in result.warnings:
        print(f"  ВНИМАНИЕ: {warn}")

    out_dir = config.output_dir or input_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = input_path.stem

    txt_path = save_txt(result, out_dir / f"{stem}.txt")
    srt_path = save_srt(result, out_dir / f"{stem}.srt")

    print(f"\n{'=' * 50}")
    print(f"  Results")
    print(f"{'=' * 50}")
    print(f"  Segments: {len(result.segments)}")
    print(f"  Speakers: {', '.join(result.speakers)}")
    print(f"  Audio:    {result.duration_audio:.0f}s")
    print(f"  Time:     {result.duration_processing:.1f}s")
    print(f"  TXT:      {txt_path}")
    print(f"  SRT:      {srt_path}")
    print()

    preview_count = min(10, len(result.segments))
    for seg in result.segments[:preview_count]:
        print(f"  [{_ts_short(seg.start)} - {_ts_short(seg.end)}] "
              f"{seg.speaker}: {seg.text}")
    if len(result.segments) > preview_count:
        print(f"  ... and {len(result.segments) - preview_count} more")
    print()


if __name__ == "__main__":
    main()
