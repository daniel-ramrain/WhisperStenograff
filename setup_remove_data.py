"""Recognize project-local application data for explicitly requested removal."""

from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path

from setup_lock import is_reparse
from setup_speakers import FILES as SPEAKER_FILES, REVISION as SPEAKER_REVISION
from windows_paths import windows_long_path


_LIMIT = 16 * 1024 * 1024
_ROOTS = ("logs", "tmp", "output", "result-state", "models-cache")
_INSTALL_STATE = ".whisperstenograff-setup"
_HEX = re.compile(r"[a-f0-9]{64}")
_HASH = re.compile(r"(?:[a-f0-9]{40}|[a-f0-9]{64})(?:\.(?:lock|incomplete))?")
_VERSION = re.compile(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}\.\d{6}Z_[a-f0-9]{32}\.json")
_CHECKPOINT = re.compile(r".+\.[a-f0-9]{16}\.json")
_LOG = re.compile(r"(?:app|crash|install)\.log(?:\.\d+)?")
_TEMP_JSON = re.compile(r"\.ws-[a-zA-Z0-9_-]+\.tmp")
_FORMATS = {"txt", "srt", "docx", "json"}
_MODEL_NAMES = {"vocab.txt", "merges.txt", "vocabulary.txt", "README.md", "config.json", "model_index.json",
                "vocabulary.json", "vocab.json", "preprocessor_config.json", "processor_config.json",
                "special_tokens_map.json", "generation_config.json", "added_tokens.json", "tokenizer.json",
                "tokenizer_config.json", "config.yaml", ".gitattributes"}
_WEIGHTS = {".bin", ".pt", ".pth", ".ckpt", ".safetensors", ".npz", ".onnx", ".model"}
_SPEAKER_SIZES = {name: size for name, size, _ in SPEAKER_FILES}
_EMPTY_DIRS = (*_ROOTS, "tmp/edited-results", "result-state/checkpoints", "result-state/recordings",
               "result-state/recordings/links", "result-state/versions", "models-cache/huggingface",
               "models-cache/huggingface/hub", "models-cache/huggingface/hub/.locks", "models-cache/torch",
               "models-cache/torch/hub", "models-cache/torch/hub/checkpoints", "models-cache/pyannote",
               "models-cache/matplotlib", "models-cache/numba", "models-cache/cuda")


def _info(path):
    try:
        value = path.lstat()
    except FileNotFoundError:
        return None
    if (stat.S_ISLNK(value.st_mode)
            or getattr(value, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        return None
    return value


def _managed_tree(root):
    files = {}
    dirs = set()
    pending = [root / name for name in _ROOTS]
    while pending:
        path = pending.pop()
        info = _info(path)
        if info is None:
            continue
        if stat.S_ISDIR(info.st_mode):
            if os.path.lexists(path / ".git") or os.path.lexists(path / _INSTALL_STATE):
                continue
            dirs.add(path)
            pending.extend(path.iterdir())
        elif stat.S_ISREG(info.st_mode):
            files[path] = info
    return files, dirs


def _text(path, info):
    if info is None or info.st_size > _LIMIT or info.st_nlink != 1:
        return None
    try:
        with path.open("rb") as stream:
            current = os.fstat(stream.fileno())
            if ((current.st_dev, current.st_ino) != (info.st_dev, info.st_ino)
                    or not stat.S_ISREG(current.st_mode) or current.st_nlink != 1):
                return None
            data = stream.read(_LIMIT + 1)
        return data.decode("utf-8-sig") if len(data) <= _LIMIT else None
    except (OSError, UnicodeError):
        return None


def _object(path, info):
    try:
        decoded = json.loads(_text(path, info) or "null")
    except (ValueError, RecursionError):
        return {}
    return decoded if isinstance(decoded, dict) else {}


def _local_path(root, value):
    if not isinstance(value, str):
        return None
    path = Path(value)
    if not path.is_absolute():
        return None
    # This normalizes spelling without following a queue reference on disk.
    path = windows_long_path(path) if str(root).startswith("\\\\?\\") else Path(os.path.abspath(path))
    return path if path.is_relative_to(root) else None


def _export(payload):
    return (payload.get("status") in ("done", "no_speech")
            and isinstance(payload.get("source_path"), str)
            and Path(payload["source_path"]).is_absolute()
            and payload.get("source_file") == Path(payload["source_path"]).name
            and isinstance(payload.get("segments"), list)
            and isinstance(payload.get("language"), str)
            and type(payload.get("duration_audio")) in (int, float)
            and type(payload.get("duration_processing")) in (int, float))


def _state_file(parts):
    name = parts[-1]
    if parts[0] == "tmp":
        return ((len(parts) == 2 and (name in ("queue.json", "whisperstenograff.lock")
                                     or _TEMP_JSON.fullmatch(name)))
                or (len(parts) == 3 and parts[1] == "edited-results" and _HEX.fullmatch(Path(name).stem)
                    and name.endswith(".json")))
    if len(parts) == 2:
        return _TEMP_JSON.fullmatch(name) or (name.endswith(".json") and _HEX.fullmatch(Path(name).stem))
    if parts[1] == "checkpoints" and len(parts) == 3:
        return _CHECKPOINT.fullmatch(name) or _TEMP_JSON.fullmatch(name)
    if parts[1] == "recordings" and (len(parts) == 3 or len(parts) == 4 and parts[2] == "links"):
        return _TEMP_JSON.fullmatch(name) or (name.endswith(".json") and _HEX.fullmatch(Path(name).stem))
    return (len(parts) == 4 and parts[1] == "versions" and _HEX.fullmatch(parts[2])
            and (_VERSION.fullmatch(name) or _TEMP_JSON.fullmatch(name)))


def _cache_file(parts, size):
    tail = parts[1:]
    if not tail:
        return False
    name = tail[-1]
    suffix = Path(name).suffix
    if tail[:2] == ("pyannote", SPEAKER_REVISION):
        relative = "/".join(tail[2:])
        if relative == ".ready":
            return size == 0
        original = _SPEAKER_SIZES.get(relative.removesuffix(".part"))
        return original is not None and (size <= original if relative.endswith(".part") else size == original)
    if tail[0] == "huggingface":
        if tail[1:] in (("token",), ("stored_tokens",), ("version.txt",), ("hub", "version.txt")):
            return True
        hub = tail[1:]
        if hub[:2] == ("hub", ".locks"):
            return len(hub) == 4 and hub[2].startswith("models--") and _HASH.fullmatch(name)
        if len(hub) < 4 or hub[0] != "hub" or not hub[1].startswith("models--"):
            return False
        if hub[2] == "blobs":
            return len(hub) == 4 and _HASH.fullmatch(name)
        if hub[2] == "refs":
            return len(hub) == 4 and name == "main" and size <= 128
        return (hub[2] == "snapshots" and len(hub) >= 5 and _HASH.fullmatch(hub[3])
                and (name in _MODEL_NAMES or suffix in _WEIGHTS))
    if tail[:3] == ("torch", "hub", "checkpoints"):
        return len(tail) == 4 and suffix in _WEIGHTS
    if tail[0] == "numba":
        return suffix in {".nbi", ".nbc"}
    if tail[0] == "matplotlib":
        return len(tail) == 2 and re.fullmatch(r"fontlist-v\d+\.json", name)
    if tail[0] == "cuda":
        return suffix in {".cubin", ".ptx", ".nvComputeCache"} or bool(_HASH.fullmatch(name))
    return False


def plan_local_cleanup(root):
    """Return files and deepest-first dirs inside the verified root without deleting anything."""
    root = Path(root)
    if not root.is_absolute() or any(is_reparse(path) for path in (root, *root.parents)):
        return [], []
    files, dirs = _managed_tree(root)
    protected = set()
    owned = set()
    output = root / "output"
    queue = root / "tmp/queue.json"
    entries = _object(queue, files.get(queue)).get("files")
    if isinstance(entries, list):
        for entry in entries:
            item = entry if isinstance(entry, dict) else {"path": entry}
            if source := _local_path(root, item.get("path")):
                protected.add(source)
            receipt = item.get("completion")
            outputs = receipt.get("outputs") if isinstance(receipt, dict) else None
            if not isinstance(outputs, dict):
                continue
            for kind, record in outputs.items():
                if kind not in _FORMATS or not isinstance(record, list) or len(record) != 2:
                    continue
                destination = _local_path(root, record[0])
                info = files.get(destination)
                if (info is not None and destination.parent == output and destination.suffix.lower() == f".{kind}"
                        and record[1] == [info.st_size, info.st_mtime_ns]):
                    owned.add(destination)

    for path, info in files.items():
        parts = path.relative_to(root).parts
        if parts[0] in ("tmp", "result-state") and _state_file(parts):
            owned.add(path)
        elif parts[0] == "logs" and len(parts) == 2 and _LOG.fullmatch(path.name):
            owned.add(path)
        elif parts[0] == "models-cache" and _cache_file(parts, info.st_size):
            owned.add(path)
        elif parts[0] == "output" and len(parts) == 2 and path.suffix.lower() == ".json":
            payload = _object(path, info)
            if _export(payload):
                owned.add(path)
                if source := _local_path(root, payload["source_path"]):
                    protected.add(source)

    config = root / "config.json"
    if (info := _info(config)) is not None and stat.S_ISREG(info.st_mode):
        owned.add(config)
    owned.difference_update(protected)
    managed_dirs = {root / name for name in _EMPTY_DIRS}
    managed_dirs.update(parent for path in owned for parent in path.parents if parent.is_relative_to(root))
    return sorted(owned), sorted(dirs & managed_dirs, key=lambda path: (-len(path.parts), path))
