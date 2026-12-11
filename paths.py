"""Project-local cache redirection.

Importing this module (BEFORE torch / whisperx / transformers) forces every
model and cache to live inside the project folder instead of the user
profile. This makes the whole project self-contained and portable: copy the
folder and all downloaded models come with it.

Covered caches:
  - HuggingFace Hub (Whisper CT2 models, pyannote diarization, wav2vec2 align)
  - torch.hub (whisperX VAD model, torchaudio alignment bundles)
"""

import os
import json
import tempfile
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS_CACHE = ROOT / "models-cache"


def has_full_model_pack():
    receipt = ROOT / ".whisperstenograff-setup" / "installed.json"
    try:
        return json.loads(receipt.read_text(encoding="utf-8")).get("edition") == "full"
    except (OSError, ValueError, AttributeError):
        return False


def setup_cache_dirs() -> Path:
    hf = MODELS_CACHE / "huggingface"
    torch_home = MODELS_CACHE / "torch"
    scratch = ROOT / "tmp"
    for p in (MODELS_CACHE, hf, torch_home, scratch):
        p.mkdir(parents=True, exist_ok=True)

    # Apply the same layout on direct Python startup and after the launcher.
    # TRANSFORMERS_CACHE preserves the existing launcher's alignment-model cache.
    local_env = {
        "NLTK_DATA": str(ROOT / "assets" / "nltk_data"),
        "HF_HOME": str(hf),
        "HF_HUB_CACHE": str(hf / "hub"),
        "HUGGINGFACE_HUB_CACHE": str(hf / "hub"),
        "HF_XET_CACHE": str(hf / "xet"),
        "HF_ASSETS_CACHE": str(hf / "assets"),
        "HF_MODULES_CACHE": str(hf / "modules"),
        "HF_TOKEN_PATH": str(hf / "token"),
        "TRANSFORMERS_CACHE": str(hf),
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "PYANNOTE_METRICS_ENABLED": "false",
        "TORCH_HOME": str(torch_home),
        "TORCHINDUCTOR_CACHE_DIR": str(torch_home / "inductor"),
        "CUDA_CACHE_PATH": str(MODELS_CACHE / "cuda"),
        "XDG_CACHE_HOME": str(MODELS_CACHE),
        "MPLCONFIGDIR": str(MODELS_CACHE / "matplotlib"),
        "NUMBA_CACHE_DIR": str(MODELS_CACHE / "numba"),
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
        "TMPDIR": str(scratch),
        "TEMP": str(scratch),
        "TMP": str(scratch),
    }
    os.environ.update(local_env)
    tempfile.tempdir = str(scratch)
    return MODELS_CACHE


def add_local_ffmpeg_to_path() -> None:
    """Make a project-bundled ffmpeg/ffprobe discoverable via PATH.

    The launcher downloads a static ffmpeg build into ROOT/ffmpeg/bin when the
    system has none. Prepending it to PATH lets both whisperX (which calls the
    `ffmpeg` executable) and the duration probe (`ffprobe`) find it regardless
    of how the app was started (via launcher or directly).
    """
    ffmpeg_bin = ROOT / "ffmpeg" / "bin"
    if (ffmpeg_bin / "ffmpeg.exe").exists():
        current = os.environ.get("PATH", "")
        if str(ffmpeg_bin) not in current.split(os.pathsep):
            os.environ["PATH"] = str(ffmpeg_bin) + os.pathsep + current


def silence_false_warnings() -> None:
    """Hide warnings that are noise for this app's pipeline.

    torchcodec is *not* used here: audio is decoded up-front with ffmpeg and
    handed to diarization as an in-memory waveform, so pyannote's "torchcodec
    is not installed correctly" message is a false alarm that only scares users.
    """
    # (?s) so '.' also matches the leading newline pyannote puts in the message.
    warnings.filterwarnings("ignore", message=r"(?s).*torchcodec.*")
    warnings.filterwarnings("ignore", message=r"(?s).*TRANSFORMERS_CACHE.*")


setup_cache_dirs()
add_local_ffmpeg_to_path()
silence_false_warnings()
