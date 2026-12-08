"""Hardware probing and memory-budget estimation.

Used to warn the user *before* a run when the chosen model/precision is very
likely to run out of memory, and to suggest a safer configuration. All numbers
are deliberately conservative estimates — the goal is to catch the obvious
"large-v3 in float32 on an 8 GB card" mistakes, not to predict usage to the MB.
"""

from __future__ import annotations

import ctypes
import logging
import math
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

def get_memory_info(*, include_gpu: bool = True) -> MemoryInfo:
    """Probe free RAM and VRAM. A failed measurement stays unknown."""
    info = MemoryInfo(cuda_available=False)

    if include_gpu:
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
        except Exception as exc:
            logger.debug("CUDA probe failed: %s", exc)

    total, avail = _system_ram()
    info.ram_total_gb = total
    info.ram_free_gb = avail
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


def estimate_peak_gb(model_name: str, compute_type: str, batch_size: int,
                     diarize: bool, *, device: str = "cuda",
                     resident_models: frozenset[str] = frozenset()) -> float:
    """Estimate the additional device memory for a single-file pipeline."""
    required = {"whisper", "align", "diarize"} if diarize else {"whisper", "align"}
    total = _runtime_gb(device, required <= resident_models)
    if "whisper" not in resident_models:
        base = _MODEL_FP16_GB.get(model_name, 3.1)
        factor = _COMPUTE_FACTOR.get(compute_type, 1.0)
        total += base * factor
    if "align" not in resident_models:
        total += _ALIGN_GB
    if diarize and "diarize" not in resident_models:
        total += _DIARIZE_GB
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
            device=device, resident_models=resident_models,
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
        "diarize": bool(cfg.get("diarize", True)),
        "diarize_only": bool(cfg.get("diarize_only")),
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


# Order from best-to-keep-quality to most-aggressive savings.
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
    if cfg.get("diarize_only"):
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
