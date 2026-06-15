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
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS_CACHE = ROOT / "models-cache"


def setup_cache_dirs() -> Path:
    hf = MODELS_CACHE / "huggingface"
    torch_home = MODELS_CACHE / "torch"
    for p in (MODELS_CACHE, hf, torch_home):
        p.mkdir(parents=True, exist_ok=True)

    # setdefault: if the launcher already exported these, keep its values
    # (they point to the same place anyway). Note: TRANSFORMERS_CACHE is
    # intentionally omitted — it is deprecated and HF_HOME already covers it,
    # so setting it would only trigger a noisy FutureWarning.
    defaults = {
        "HF_HOME": str(hf),
        "HUGGINGFACE_HUB_CACHE": str(hf / "hub"),
        "TORCH_HOME": str(torch_home),
        "XDG_CACHE_HOME": str(MODELS_CACHE),
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)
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
