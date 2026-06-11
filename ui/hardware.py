"""Hardware probing and memory-budget estimation.

Used to warn the user *before* a run when the chosen model/precision is very
likely to run out of memory, and to suggest a safer configuration. All numbers
are deliberately conservative estimates — the goal is to catch the obvious
"large-v3 in float32 on an 8 GB card" mistakes, not to predict usage to the MB.
"""

from __future__ import annotations

import ctypes
import logging
from dataclasses import dataclass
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
_ALIGN_GB = 0.5          # wav2vec2 alignment model
_DIARIZE_GB = 1.6        # pyannote pipeline
_CUDA_CONTEXT_GB = 0.7   # CUDA/cuDNN context + framework overhead
_PER_BATCH_GB = 0.18     # rough activation cost per batch unit


@dataclass
class MemoryInfo:
    cuda_available: bool
    vram_total_gb: float = 0.0
    vram_free_gb: float = 0.0
    ram_total_gb: float = 0.0
    ram_free_gb: float = 0.0
    gpu_name: str = ""

    def budget_gb(self, device: str) -> float:
        """Memory we can realistically use on the target device."""
        if device == "cuda" and self.cuda_available:
            return self.vram_total_gb
        return self.ram_total_gb


def get_memory_info() -> MemoryInfo:
    """Probe GPU VRAM and system RAM. Never raises — returns zeros on failure."""
    info = MemoryInfo(cuda_available=False)

    try:
        import torch
        if torch.cuda.is_available():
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
    except Exception as exc:  # torch missing or broken
        logger.debug("CUDA probe failed: %s", exc)

    total, avail = _system_ram()
    info.ram_total_gb = total
    info.ram_free_gb = avail
    return info


def _system_ram() -> tuple[float, float]:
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
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return stat.ullTotalPhys / 1e9, stat.ullAvailPhys / 1e9
    except Exception as exc:
        logger.debug("RAM probe failed: %s", exc)
        return 0.0, 0.0


def estimate_peak_gb(model_name: str, compute_type: str, batch_size: int,
                     diarize: bool) -> float:
    """Conservative estimate of peak memory (GB) for a single-file pipeline.

    Reflects the engine keeping the Whisper, alignment and (optionally)
    diarization models resident at once while reusing them across the queue.
    """
    base = _MODEL_FP16_GB.get(model_name, 3.1)
    factor = _COMPUTE_FACTOR.get(compute_type, 1.0)
    whisper = base * factor
    total = _CUDA_CONTEXT_GB + whisper + _ALIGN_GB
    if diarize:
        total += _DIARIZE_GB
    total += max(1, batch_size) * _PER_BATCH_GB
    return round(total, 2)


@dataclass
class Recommendation:
    fits: bool
    needed_gb: float
    budget_gb: float
    device: str
    reasons: list[str]
    suggestion: Optional[dict] = None  # safer config overrides, if any


def assess_config(cfg: dict, mem: Optional[MemoryInfo] = None) -> Recommendation:
    """Decide whether `cfg` is likely to fit and, if not, propose safer values.

    `cfg` keys used: model, compute_type, batch_size, diarize, device.
    Never changes anything — it only reports. The caller decides what to do.
    """
    if mem is None:
        mem = get_memory_info()

    device = cfg.get("device", "cuda")
    model = cfg.get("model", "large-v3")
    compute = cfg.get("compute_type", "float16")
    batch = int(cfg.get("batch_size", 4))
    diarize = bool(cfg.get("diarize", True))

    needed = estimate_peak_gb(model, compute, batch, diarize)
    budget = mem.budget_gb(device)

    # Use ~85% of total as the usable ceiling (drivers/OS take the rest).
    ceiling = budget * 0.85 if budget > 0 else 0.0
    reasons: list[str] = []

    if device == "cuda" and not mem.cuda_available:
        reasons.append("Выбрано устройство CUDA, но совместимый GPU не найден.")
        return Recommendation(False, needed, budget, device, reasons,
                              suggestion={"device": "cpu",
                                          "compute_type": "int8"})

    if budget <= 0:
        # Could not probe memory — don't block the user.
        return Recommendation(True, needed, budget, device, reasons)

    if needed <= ceiling:
        return Recommendation(True, needed, budget, device, reasons)

    # Does not fit — build a safer suggestion, step by step.
    mem_kind = "видеопамяти" if device == "cuda" else "оперативной памяти"
    reasons.append(
        f"Оценка нужной памяти ≈ {needed:.1f} ГБ, а доступно "
        f"≈ {budget:.1f} ГБ {mem_kind} (с запасом — {ceiling:.1f} ГБ)."
    )

    suggestion = _build_safer(model, compute, batch, diarize, device, ceiling)
    return Recommendation(False, needed, budget, device, reasons, suggestion)


# Order from best-to-keep-quality to most-aggressive savings.
_MODEL_DOWNGRADE = ["large-v3", "large-v3-turbo", "medium", "small", "base", "tiny"]


def _build_safer(model: str, compute: str, batch: int, diarize: bool,
                 device: str, ceiling: float) -> dict:
    """Find the least-aggressive config change that fits under `ceiling`.

    Tries, in order: lower precision -> smaller batch -> smaller model.
    Model downgrade is offered but, by policy, applied only with explicit user
    consent at the call site.
    """
    overrides: dict = {}

    # 1) Precision: float32 -> float16 is free quality-wise on GPU.
    if device == "cuda" and compute == "float32":
        compute = "float16"
        overrides["compute_type"] = compute
    if estimate_peak_gb(model, compute, batch, diarize) <= ceiling:
        return overrides

    # 2) Batch size down to 1.
    if batch > 1:
        batch = 1
        overrides["batch_size"] = 1
    if estimate_peak_gb(model, compute, batch, diarize) <= ceiling:
        return overrides

    # 3) int8 precision (small quality cost, big memory win).
    if compute != "int8":
        compute = "int8"
        overrides["compute_type"] = "int8"
    if estimate_peak_gb(model, compute, batch, diarize) <= ceiling:
        return overrides

    # 4) Smaller model — last resort, quality-affecting.
    try:
        start = _MODEL_DOWNGRADE.index(model)
    except ValueError:
        start = 0
    for smaller in _MODEL_DOWNGRADE[start + 1:]:
        if estimate_peak_gb(smaller, compute, batch, diarize) <= ceiling:
            overrides["model"] = smaller
            return overrides

    # Nothing fits cleanly — suggest the smallest model anyway.
    overrides["model"] = _MODEL_DOWNGRADE[-1]
    return overrides


def format_memory_summary(mem: MemoryInfo) -> str:
    """One-line human summary for logs."""
    parts = []
    if mem.cuda_available:
        parts.append(
            f"GPU: {mem.gpu_name or 'CUDA'} "
            f"{mem.vram_free_gb:.1f}/{mem.vram_total_gb:.1f} ГБ свободно"
        )
    else:
        parts.append("GPU: нет (CPU режим)")
    parts.append(f"RAM: {mem.ram_free_gb:.1f}/{mem.ram_total_gb:.1f} ГБ свободно")
    return " | ".join(parts)
