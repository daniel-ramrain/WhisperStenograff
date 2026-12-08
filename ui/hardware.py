"""Hardware probing and memory-budget estimation.

Used to warn the user *before* a run when the chosen model/precision is very
likely to run out of memory, and to suggest a safer configuration. All numbers
are deliberately conservative estimates — the goal is to catch the obvious
"large-v3 in float32 on an 8 GB card" mistakes, not to predict usage to the MB.
"""

from __future__ import annotations

import atexit
import ctypes
import csv
import logging
import math
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# Approximate Whisper weight footprint in GB at float16 precision.
_MODEL_FP16_GB = {
    "tiny": 0.10,
    "base": 0.15,
    "small": 0.55,
    "medium": 1.6,
    "large-v3": 3.1,
    "large-v3-turbo": 1.7,
    "large-v2": 3.1,
    "large": 3.1,
}

# Memory multiplier of a compute type relative to float16 weights.
_COMPUTE_FACTOR = {
    "float32": 2.0,
    "float16": 1.0,
    "int8": 0.55,
    "int8_float16": 0.6,
}

# Roughly constant extra costs (GB).
_ALIGN_GB = 1.25        # large wav2vec2 alignment checkpoint in float32
_DIARIZE_GB = 1.6       # pyannote pipeline
_RUNTIME_GB = 0.7       # framework overhead on the processing device
_WARM_CPU_RUNTIME_GB = 0.2  # transient work buffers with all required models loaded
_GPU_HOST_GB = 1.0      # host runtime and temporary model-loading buffers
_PER_BATCH_GB = 0.18    # rough activation cost per batch unit
_PCM_BYTES_PER_SECOND = 16_000 * (2 + 4)  # FFmpeg int16 output and float32 conversion


@dataclass
class MemoryInfo:
    cuda_available: bool
    vram_total_gb: float = 0.0
    vram_free_gb: float | None = None
    ram_total_gb: float = 0.0
    ram_free_gb: float | None = None
    gpu_name: str = ""
    process_ram_gb: float | None = None
    process_vram_gb: float | None = None


def process_ram_gb() -> float | None:
    """Resident memory of this process (the inference engine runs in a QThread)."""
    try:
        if sys.platform == "win32":
            class Counters(ctypes.Structure):
                _fields_ = [("size", ctypes.c_uint32), ("faults", ctypes.c_uint32),
                            ("peak", ctypes.c_size_t), ("working_set", ctypes.c_size_t),
                            ("quota_and_pagefile", ctypes.c_size_t * 6)]

            counters = Counters()
            counters.size = ctypes.sizeof(counters)
            if ctypes.windll.psapi.GetProcessMemoryInfo(
                    ctypes.c_void_p(-1), ctypes.byref(counters), counters.size):
                return counters.working_set / 1e9
        else:
            import psutil
            return psutil.Process().memory_info().rss / 1e9
    except (ImportError, OSError, AttributeError):
        pass
    return None


def _windows_process_vram() -> float | None:
    """WDDM local video memory charged to this PID on CUDA's selected adapter."""
    # CUDA's LUID identifies the adapter even on hybrid/multi-GPU laptops.
    # Device enumeration does not create a CUDA inference context.
    cuda = ctypes.windll.nvcuda
    ordinal, luid, nodes = ctypes.c_int(), (ctypes.c_uint32 * 2)(), ctypes.c_uint32()
    if (cuda.cuInit(0) or cuda.cuDeviceGet(ctypes.byref(ordinal), 0)
            or cuda.cuDeviceGetLuid(ctypes.byref(luid), ctypes.byref(nodes), ordinal)):
        return None
    if not nodes.value or nodes.value & (nodes.value - 1):
        return None

    class OpenAdapter(ctypes.Structure):
        _fields_ = [("luid", ctypes.c_uint32 * 2), ("adapter", ctypes.c_uint32)]

    class VideoMemory(ctypes.Structure):
        # D3DKMT_QUERYVIDEOMEMORYINFO. NULL process selects the caller;
        # segment group zero selects local (dedicated) video memory.
        _fields_ = [("process", ctypes.c_void_p), ("adapter", ctypes.c_uint32),
                    ("segment", ctypes.c_uint32), ("budget", ctypes.c_uint64),
                    ("current_usage", ctypes.c_uint64), ("reservation", ctypes.c_uint64),
                    ("available_reservation", ctypes.c_uint64), ("node", ctypes.c_uint32)]

    gdi = ctypes.windll.gdi32
    opened = OpenAdapter(luid=luid)
    if gdi.D3DKMTOpenAdapterFromLuid(ctypes.byref(opened)):
        return None
    try:
        query = VideoMemory(adapter=opened.adapter, node=nodes.value.bit_length() - 1)
        if gdi.D3DKMTQueryVideoMemoryInfo(ctypes.byref(query)) == 0:
            return query.current_usage / 1e9
    finally:
        handle = ctypes.c_uint32(opened.adapter)
        gdi.D3DKMTCloseAdapter(ctypes.byref(handle))
    return None


_video_lock = threading.Lock()
_video_sample: tuple[str, float, MemoryInfo | None] = ("", float("-inf"), None)
_video_sampling = False


def _display_gpu_sample(device: str) -> MemoryInfo | None:
    """Best-effort adapter and process telemetry, never used for admission."""
    global _video_sampling
    def measure():
        global _video_sampling, _video_sample
        sample = None
        try:
            exists, name, free, total = _adapter_gpu_snapshot(device, int(time.monotonic()))
            if exists:
                sample = MemoryInfo(False, gpu_name=name, vram_total_gb=total, vram_free_gb=free)
                if sys.platform == "win32":
                    sample.process_vram_gb = _windows_process_vram()
        except (OSError, AttributeError) as exc:
            logger.debug("GPU process counter unavailable: %s", exc)
        finally:
            with _video_lock:
                _video_sample = device, time.monotonic(), sample
                _video_sampling = False

    now = time.monotonic()
    with _video_lock:
        adapter, timestamp, value = _video_sample
        if not _video_sampling and (adapter != device or now - timestamp >= (2 if value else 30)):
            _video_sampling = True
            threading.Thread(target=measure, name="GPU memory meter", daemon=True).start()
        return value if adapter == device and now - timestamp <= 15 else None


def memory_for_display(mem: MemoryInfo) -> MemoryInfo:
    """Append adapter readings on CPU without altering the scheduler's RAM-only sample."""
    if mem.vram_total_gb or mem.cuda_available:
        return mem
    gpu = _display_gpu_sample(os.getenv("CUDA_VISIBLE_DEVICES", "0"))
    if gpu is None:
        return mem
    return replace(mem, vram_total_gb=gpu.vram_total_gb, vram_free_gb=gpu.vram_free_gb,
                   process_vram_gb=gpu.process_vram_gb, gpu_name=gpu.gpu_name)


@lru_cache(maxsize=1)
def _cuda_torch_installed() -> bool:
    """Distinguish a GPU-enabled wheel from a CPU-only installation, without importing it."""
    spec = find_spec("torch")
    if not spec or not spec.origin:
        return False
    libraries = Path(spec.origin).parent / "lib"
    return (libraries / "torch_cuda.dll").is_file() or (libraries / "libtorch_cuda.so").is_file()


@lru_cache(maxsize=2)
def _adapter_gpu_snapshot(visible: str, second: int):
    """Read the selected NVIDIA adapter cheaply until Torch has been loaded by inference."""
    device = visible.split(",")[0].strip()
    if not device or device == "-1":
        return False, "", None, 0.0
    try:
        # Direct driver counters avoid starting nvidia-smi once a second when
        # inference uses CTranslate2 and PyTorch hasn't opened a CUDA context.
        nvml = _nvml_library()
        handle = ctypes.c_void_p()
        if device.isdecimal():
            status = nvml.nvmlDeviceGetHandleByIndex_v2(int(device), ctypes.byref(handle))
        else:
            status = nvml.nvmlDeviceGetHandleByUUID(device.encode("ascii"), ctypes.byref(handle))
        if status == 0:
            # nvmlMemory_t v1 uses three unsigned long long counters, in bytes.
            class Memory(ctypes.Structure):
                _fields_ = [(name, ctypes.c_uint64) for name in ("total", "free", "used")]

            memory, name = Memory(), ctypes.create_string_buffer(96)
            if nvml.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)) == 0 and memory.total:
                nvml.nvmlDeviceGetName(handle, name, len(name))
                return True, name.value.decode(errors="replace"), memory.free / 1e9, memory.total / 1e9
    except (OSError, AttributeError, ValueError):
        pass
    try:
        result = subprocess.run(
            ["nvidia-smi", "--id=" + device, "--query-gpu=name,memory.free,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=1.5, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        name, free, total = next(csv.reader(result.stdout.splitlines(), skipinitialspace=True))
        mib_to_gb = 1024 ** 2 / 1e9
        return True, name, float(free) * mib_to_gb, float(total) * mib_to_gb
    except (OSError, ValueError, StopIteration, subprocess.SubprocessError):
        # A driver can be present without nvidia-smi. The budget remains
        # unknown, allowing the explicit one-shot override in the intake form.
        try:
            driver = (ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32"
                      else ctypes.CDLL("libcuda.so.1"))
            count = ctypes.c_int()
            exists = driver.cuInit(0) == 0 and driver.cuDeviceGetCount(ctypes.byref(count)) == 0
            return bool(exists and count.value > 0), "", None, 0.0
        except (OSError, AttributeError):
            return False, "", None, 0.0


@lru_cache(maxsize=1)
def _nvml_library():
    lib = ctypes.CDLL("nvml.dll" if sys.platform == "win32" else "libnvidia-ml.so.1")
    if lib.nvmlInit_v2() != 0:
        raise OSError("NVML unavailable")
    atexit.register(lib.nvmlShutdown)
    return lib


def _driver_gpu_snapshot(visible: str, second: int):
    if not _cuda_torch_installed():
        return False, "", None, 0.0
    return _adapter_gpu_snapshot(visible, second)


def cuda_device_available() -> bool:
    torch = sys.modules.get("torch")
    if getattr(torch, "cuda", None) is not None:
        return bool(torch.cuda.is_available())
    return _driver_gpu_snapshot(os.getenv("CUDA_VISIBLE_DEVICES", "0"), int(time.monotonic()))[0]


def get_memory_info(*, include_gpu: bool = True) -> MemoryInfo:
    """Probe free RAM and VRAM. A failed measurement stays unknown."""
    info = MemoryInfo(cuda_available=False)

    if include_gpu:
        try:
            torch = sys.modules.get("torch")
            if getattr(torch, "cuda", None) is None or not torch.cuda.is_initialized():
                info.cuda_available, info.gpu_name, info.vram_free_gb, info.vram_total_gb = (
                    _driver_gpu_snapshot(os.getenv("CUDA_VISIBLE_DEVICES", "0"), int(time.monotonic())))
            elif torch.cuda.is_available():
                info.cuda_available = True
                try:
                    free_b, total_b = torch.cuda.mem_get_info()
                    info.vram_free_gb = free_b / 1e9
                    info.vram_total_gb = total_b / 1e9
                except Exception:
                    props = torch.cuda.get_device_properties(0)
                    info.vram_total_gb = props.total_memory / 1e9
                try:
                    info.gpu_name = torch.cuda.get_device_name(0)
                except Exception:
                    pass
        except Exception as exc:
            logger.debug("CUDA probe failed: %s", exc)

    total, avail = _system_ram()
    info.ram_total_gb = total
    info.ram_free_gb = avail
    info.process_ram_gb = process_ram_gb()
    if info.cuda_available:
        sample = _display_gpu_sample(os.getenv("CUDA_VISIBLE_DEVICES", "0"))
        if sample is not None:
            info.process_vram_gb = sample.process_vram_gb
    return info


def _system_ram() -> tuple[float, float | None]:
    """(total_gb, available_gb) of system RAM. Cross-platform best effort."""
    try:
        import psutil
        vm = psutil.virtual_memory()
        return vm.total / 1e9, vm.available / 1e9
    except Exception:
        pass

    # Windows fallback without psutil.
    try:
        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            raise ctypes.WinError()
        return stat.ullTotalPhys / 1e9, stat.ullAvailPhys / 1e9
    except Exception as exc:
        logger.debug("RAM probe failed: %s", exc)
        return 0.0, None


def _runtime_gb(device: str, all_resident: bool) -> float:
    return _WARM_CPU_RUNTIME_GB if device == "cpu" and all_resident else _RUNTIME_GB


def whisper_size_gb(model: str, compute_type: str) -> float:
    """Approximate resident size of Whisper alone for the selected precision."""
    return _MODEL_FP16_GB.get(model, 3.1) * _COMPUTE_FACTOR.get(compute_type, 1.0)


def estimate_peak_gb(model_name: str, compute_type: str, batch_size: int,
                     diarize: bool, *, device: str = "cuda",
                     resident_models: frozenset[str] = frozenset(),
                     resource_phase: str | None = None) -> float:
    """Estimate the additional device memory for a single-file pipeline."""
    required = {"whisper", "align"}
    if resource_phase == "recognize":
        required = {"whisper"}
    elif resource_phase == "align":
        required = {"align"}
        # prepare_phase("align") discards the old diarizer before alignment.
        # A combined alignment/speaker pass must budget for loading it again.
        resident_models = resident_models & {"align"}
    if diarize and resource_phase != "recognize":
        required.add("diarize")
    total = _runtime_gb(device, required <= resident_models)
    missing = required - resident_models
    if "whisper" in missing:
        total += whisper_size_gb(model_name, compute_type)
    if "align" in missing:
        total += _ALIGN_GB
    if "diarize" in missing:
        total += _DIARIZE_GB
    if "whisper" in required:
        total += max(1, batch_size) * _PER_BATCH_GB
    return round(total, 2)


@dataclass(frozen=True)
class MemoryBudget:
    needed_gb: float
    free_gb: float | None
    reserve_gb: float

    @property
    def usable_gb(self) -> float | None:
        if self.free_gb is None:
            return None
        return max(0.0, self.free_gb - self.reserve_gb)

    @property
    def shortfall_gb(self) -> float | None:
        if self.free_gb is None:
            return None
        return max(0.0, self.needed_gb + self.reserve_gb - self.free_gb)

    @property
    def fits(self) -> bool:
        usable = self.usable_gb
        return usable is not None and self.needed_gb <= usable


@dataclass(frozen=True)
class Recommendation:
    fits: bool
    needed_gb: float
    budget_gb: float
    device: str
    reasons: list[str]
    ram: MemoryBudget
    vram: MemoryBudget | None
    suggestion: Optional[dict] = None


def ram_reserve_gb(total_gb: float) -> float:
    return min(3.0, max(1.0, 0.10 * total_gb))


def _memory_budgets(
    cfg: dict, mem: MemoryInfo, longest_seconds: float,
    resident_models: frozenset[str] = frozenset(),
) -> tuple[MemoryBudget, MemoryBudget | None]:
    device = cfg["device"]
    if cfg.get("diarize_only"):
        diarizer_resident = "diarize" in resident_models
        model_peak = _runtime_gb(device, diarizer_resident)
        if not diarizer_resident:
            model_peak += _DIARIZE_GB
    else:
        model_peak = estimate_peak_gb(
            cfg["model"], cfg["compute_type"], cfg["batch_size"], cfg["diarize"],
            device=device, resident_models=resident_models, resource_phase=cfg.get("resource_phase"),
        )
    audio_gb = longest_seconds * _PCM_BYTES_PER_SECOND / 1e9
    ram_reserve = ram_reserve_gb(mem.ram_total_gb)
    if device == "cpu":
        return MemoryBudget(model_peak + audio_gb, mem.ram_free_gb, ram_reserve), None
    vram_reserve = min(1.0, max(0.35, 0.10 * mem.vram_total_gb))
    ram = MemoryBudget(_GPU_HOST_GB + audio_gb, mem.ram_free_gb, ram_reserve)
    vram = MemoryBudget(
        model_peak, mem.vram_free_gb if mem.cuda_available else None, vram_reserve,
    )
    return ram, vram


def _describe_budget(label: str, budget: MemoryBudget) -> str:
    if budget.free_gb is None:
        return f"{label} · свободный объём неизвестен, оценка потребности {budget.needed_gb:.2f} ГБ."
    return (
        f"{label} · потребуется около {budget.needed_gb:.2f} ГБ, "
        f"свободно {budget.free_gb:.2f} ГБ, с учётом резерва доступно {budget.usable_gb:.2f} ГБ."
    )


def assess_config(cfg: dict, mem: Optional[MemoryInfo] = None, *,
                  longest_seconds: float = 0.0, unknown_files: int = 0,
                  resident_models: frozenset[str] = frozenset(),
                  suggest: bool = True) -> Recommendation:
    """Assess a file against current free memory and reusable models."""
    device = cfg.get("device", "cuda")
    if mem is None:
        mem = get_memory_info(include_gpu=device == "cuda")
    effective = {
        "device": device,
        "model": cfg.get("model", "large-v3"),
        "compute_type": cfg.get("compute_type", "float16"),
        "batch_size": int(cfg.get("batch_size", 4)),
        "diarize": bool(cfg.get("diarize", True)) and cfg.get("num_speakers") != 1,
        "diarize_only": bool(cfg.get("diarize_only")),
        "resource_phase": cfg.get("resource_phase"),
    }
    if device == "cpu" and effective["compute_type"] == "float16":
        effective["compute_type"] = "int8"
    if not math.isfinite(longest_seconds) or longest_seconds < 0:
        longest_seconds = 0.0
        unknown_files = max(1, unknown_files)
    ram, vram = _memory_budgets(effective, mem, longest_seconds, resident_models)
    reasons = [_describe_budget("Оперативная память", ram)]
    if vram is not None:
        reasons.append(_describe_budget("Видеопамять", vram))
        if not mem.cuda_available:
            reasons.append("Устройство CUDA недоступно.")
    if longest_seconds > 0:
        reasons.append(f"Самый длинный файл из измеренных — {longest_seconds / 60:.1f} мин.")
    fits = ram.fits and (vram is None or vram.fits)
    suggestion = None
    if unknown_files:
        reasons.append(f"Файлов без известной длительности: {unknown_files}. "
                       "Оценка не учитывает их звуковые буферы.")
    elif not fits and suggest:
        suggestion = _build_safer(effective, mem, longest_seconds, resident_models)
    primary = vram if vram is not None else ram
    return Recommendation(
        fits and not unknown_files, primary.needed_gb, primary.usable_gb or 0.0,
        device, reasons, ram, vram, suggestion,
    )


def _uses_whisper(cfg: dict) -> bool:
    return not cfg.get("diarize_only") and cfg.get("resource_phase") != "align"


def fit_batch_size(cfg: dict, mem: MemoryInfo, *, longest_seconds: float = 0.0,
                   unknown_files: int = 0, resident_models: frozenset[str] = frozenset()) -> int | None:
    """Evaluate one file against one snapshot without changing user preferences."""
    if unknown_files or not math.isfinite(longest_seconds) or longest_seconds < 0:
        return None
    maximum = max(1, int(cfg.get("batch_size", 4)))

    def fits(batch: int) -> bool:
        return assess_config({**cfg, "batch_size": batch}, mem, longest_seconds=longest_seconds,
                             resident_models=resident_models, suggest=False).fits

    if fits(maximum):
        return maximum
    if maximum == 1 or not cfg.get("auto_batch") or not _uses_whisper(cfg) or not fits(1):
        return None
    # Each extra batch unit increases the model budget monotonically. Once the
    # two bounds are known we can find the largest fitting size in logarithmic time.
    low, high = 1, maximum
    while high - low > 1:
        middle = (low + high) // 2
        if fits(middle):
            low = middle
        else:
            high = middle
    return low


@dataclass(frozen=True)
class RecordingPlan:
    batch: int | None
    settings: dict
    estimate: Recommendation


def plan_recording(cfg: dict, mem: MemoryInfo, *, longest_seconds: float = 0.0,
                   unknown_files: int = 0, resident_models=frozenset()) -> RecordingPlan:
    """Prefer the full run, then deferred speakers, then one model stage at a time."""
    options = dict(longest_seconds=longest_seconds, unknown_files=unknown_files,
                   resident_models=resident_models)
    modes = [cfg]
    phase = cfg.get("resource_phase")
    if not cfg.get("diarize_only"):
        if (cfg.get("defer_speakers_on_memory", True) and cfg.get("diarize", True)
                and cfg.get("num_speakers") != 1):
            deferred = {**cfg, "diarize": False, "speakers_deferred": True}
            modes = [deferred] if phase in ("recognize", "align") else [cfg, deferred]
        if phase is None:
            modes.append({**modes[-1], "resource_phase": "recognize"})
    # Even with warm models, each combined profile needs at least as much
    # headroom as its cheapest permitted stage. A blocked queue only needs
    # this one estimate per file on each poll.
    cheapest = modes[-1]
    minimum = 1 if cheapest.get("auto_batch") and _uses_whisper(cheapest) else cfg.get("batch_size", 4)
    if len(modes) > 1:
        settings = {**cheapest, "batch_size": minimum}
        estimate = assess_config(settings, mem, suggest=False, **options)
        if not estimate.fits:
            return RecordingPlan(None, settings, estimate)
    for mode in modes:
        batch = fit_batch_size(mode, mem, **options)
        if batch is not None:
            break
    settings = {**mode, "batch_size": batch if batch is not None else minimum}
    return RecordingPlan(batch, settings, assess_config(settings, mem, suggest=False, **options))


_MODEL_DOWNGRADE = ["large-v3", "large-v3-turbo", "medium", "small", "base", "tiny"]


def _lighter_profiles(cfg: dict):
    """Yield progressively cheaper overrides for the same device."""
    changes = {}
    if cfg["device"] == "cuda" and cfg["compute_type"] == "float32":
        changes["compute_type"] = "float16"
        yield dict(changes)
    if cfg["batch_size"] > 1:
        changes["batch_size"] = 1
        yield dict(changes)
    if cfg["compute_type"] != "int8":
        changes["compute_type"] = "int8"
        yield dict(changes)
    try:
        current = _MODEL_DOWNGRADE.index(cfg["model"])
    except ValueError:
        current = 0
    for model in _MODEL_DOWNGRADE[current + 1:]:
        yield {**changes, "model": model}


def _build_safer(cfg: dict, mem: MemoryInfo, longest_seconds: float,
                 resident_models: frozenset[str]) -> dict | None:
    """Suggest only a configuration verified against both applicable budgets."""
    if not _uses_whisper(cfg):
        if cfg["device"] == "cuda":
            fallback = {"device": "cpu", "compute_type": "int8"}
            ram, _ = _memory_budgets({**cfg, **fallback}, mem, longest_seconds)
            if ram.fits:
                return fallback
        return None
    for overrides in _lighter_profiles(cfg):
        candidate = {**cfg, **overrides}
        compatible = resident_models
        if candidate["model"] != cfg["model"] or candidate["compute_type"] != cfg["compute_type"]:
            compatible = resident_models - {"whisper"}
        ram, vram = _memory_budgets(candidate, mem, longest_seconds, compatible)
        if ram.fits and (vram is None or vram.fits):
            return overrides
    if cfg["device"] == "cuda":
        fallback = {"device": "cpu", "compute_type": "int8"}
        cpu = {**cfg, **fallback}
        ram, _ = _memory_budgets(cpu, mem, longest_seconds)
        if ram.fits:
            return fallback
        for overrides in _lighter_profiles(cpu):
            ram, _ = _memory_budgets({**cpu, **overrides}, mem, longest_seconds)
            if ram.fits:
                return {**fallback, **overrides}
    return None


def format_wait_budget(rec: Recommendation, profile: dict) -> str:
    """Explain the scheduler's actual admission budget, including its system reserve."""
    def deficit(estimate):
        missing = []
        unknown = []
        for label, budget in (("ОЗУ", estimate.ram), ("видеопамяти", estimate.vram)):
            if budget is None:
                continue
            gap = budget.shortfall_gb
            if gap is None:
                unknown.append(label)
            elif gap > 0:
                value = f"{gap:.2f}".replace(".", ",") if gap >= 0.01 else "<0,01"
                missing.append(f"{value} ГБ {label}")
        details = []
        if missing:
            details.append("не хватает " + " и ".join(missing))
        if unknown:
            details.append("уточняется доступный объём " + " и ".join(unknown))
        return ", ".join(details) or "по оценке памяти достаточно"

    batch = profile.get("batch_size", 1)
    if profile.get("diarize_only"):
        label = "Для разметки спикеров"
    elif profile.get("resource_phase") == "align":
        label = "Для выравнивания таймкодов"
        if profile.get("diarize") and profile.get("num_speakers") != 1:
            label += " и разметки спикеров"
    else:
        label = f"Для старта на batch {batch}"
    text = f"{label} {deficit(rec)}."
    for resource, budget in (("ОЗУ", rec.ram), ("Видеопамять", rec.vram)):
        if budget is not None and budget.shortfall_gb is not None and budget.shortfall_gb > 0:
            numbers = (f"{resource}: доступно задаче {budget.usable_gb:.2f} ГБ, "
                       f"нужно ≈{budget.needed_gb:.2f} ГБ, резерв {budget.reserve_gb:.2f} ГБ")
            text += " " + numbers.replace(".", ",") + "."
    alternative = profile.get("_batch_one")
    if alternative is not None and batch != 1 and _uses_whisper(profile):
        text += f" На batch 1 {deficit(alternative)}. Автоуменьшение выключено."
    if profile.get("resource_phase") == "recognize":
        text += " Сначала распознавание, затем отдельный проход для таймкодов."
    if profile.get("speakers_deferred"):
        text += " Спикеры будут размечены после текста."
    if profile.get("_retry_margin"):
        amounts = []
        for resource, gap in profile["_retry_margin"]:
            value = f"{gap:.2f}".replace(".", ",") if gap >= 0.01 else "<0,01"
            amounts.append(f"{value} ГБ {resource}")
        text += " Для повтора после сбоя ждём освобождения ещё " + " или ".join(amounts) + "."
    return text


def format_memory_summary(mem: MemoryInfo) -> str:
    """One-line human summary for logs."""
    def available(free: float | None, total: float) -> str:
        if free is None:
            return "свободный объём неизвестен"
        return f"{free:.1f}/{total:.1f} ГБ свободно"

    ram = "RAM: " + available(mem.ram_free_gb, mem.ram_total_gb)
    if not mem.cuda_available:
        return "GPU: нет (CPU режим) | " + ram
    gpu = f"GPU: {mem.gpu_name or 'CUDA'} " + available(mem.vram_free_gb, mem.vram_total_gb)
    return gpu + " | " + ram
