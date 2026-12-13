"""Project-local recording cards, kept independently of the processing queue."""

from __future__ import annotations

import hashlib
import json
import os
import re
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock

from ui import queue_state


_lock = RLock()
_ID = re.compile(r"[0-9a-f]{64}")
_OVERRIDES = {
    "model", "language", "device", "compute_type", "batch_size", "cpu_threads",
    "background_cpu", "retry_smaller_batch", "auto_batch", "diarize", "archive_mode",
    "speakers", "min_speakers", "max_speakers", "defer_speakers_on_memory",
}


@dataclass(frozen=True)
class RecordingMetadata:
    recording_id: str
    user_note: str = ""
    overrides: dict = field(default_factory=dict)


def recordings_dir() -> Path:
    return queue_state.result_state_dir() / "recordings"


def _key(source: Path, stamp: queue_state.FileFingerprint | None) -> str:
    name = os.path.normcase(str(source.resolve()))
    return hashlib.sha256(f"{name}|{stamp}".encode("utf-8")).hexdigest()


def _read(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not _ID.fullmatch(str(data.get("recording_id", ""))):
        raise ValueError(f"Повреждена карточка записи: {path.name}")
    return data


def _locate(source: Path, stamp: queue_state.FileFingerprint | None) -> str:
    natural = _key(source, stamp)
    root = recordings_dir()
    if stamp is None:
        # A missing source has no current fingerprint. Recover its old ID only
        # if the stored locations identify exactly one version of the recording.
        matches = set()
        for directory in (root, root / "links"):
            for path in directory.glob("*.json"):
                item = _read(path)
                if Path(item["source_path"]) == source:
                    matches.add(item["recording_id"])
        if len(matches) > 1:
            raise ValueError("Сохранено несколько версий отсутствующей записи.")
        return next(iter(matches), natural)
    try:
        alias = _read(root / "links" / f"{natural}.json")
    except FileNotFoundError:
        return natural
    return alias["recording_id"]


def _load(source: Path, stamp: queue_state.FileFingerprint | None) -> tuple[RecordingMetadata, dict]:
    identifier = _locate(source, stamp)
    try:
        payload = _read(recordings_dir() / f"{identifier}.json")
    except FileNotFoundError:
        if identifier != _key(source, stamp):
            raise ValueError("Не найдена карточка привязанной записи.") from None
        return RecordingMetadata(identifier), {}
    note = payload.get("user_note", "")
    overrides = payload.get("overrides", {})
    if (payload["recording_id"] != identifier or not isinstance(note, str)
            or not isinstance(overrides, dict)):
        raise ValueError("Карточка записи содержит неверные данные.")
    return RecordingMetadata(identifier, note, _validated_overrides(overrides)), payload


def _validated_overrides(values: dict) -> dict:
    enums = {
        "model": {"tiny", "base", "small", "medium", "large", "large-v2", "large-v3", "large-v3-turbo"},
        "device": {"cpu", "cuda"}, "language": {"ru", "en"},
        "compute_type": {"float16", "float32", "int8", "int8_float16"},
    }
    integers = {"batch_size": (1, 32), "cpu_threads": (1, 1024),
                "speakers": (0, 1000), "min_speakers": (1, 1000), "max_speakers": (1, 1000)}
    for key, value in values.items():
        if key not in _OVERRIDES:
            raise ValueError("Недопустимый индивидуальный параметр.")
        if key in enums:
            valid = isinstance(value, str) and value in enums[key]
        elif key in integers:
            lower, upper = integers[key]
            valid = ((value is None and key in ("min_speakers", "max_speakers"))
                     or type(value) is int and lower <= value <= upper)
        else:
            valid = type(value) is bool
        if not valid:
            raise ValueError(f"Недопустимое значение параметра {key}.")
    return dict(values)


def load_recording(source: Path) -> RecordingMetadata:
    source = Path(source).resolve()
    with _lock:
        return _load(source, queue_state.file_fingerprint(source))[0]


def recording_id_for(source: Path, stamp: queue_state.FileFingerprint) -> str:
    """Resolve the stable card identity, including an explicit relink of a missing source."""
    with _lock:
        return _locate(source.resolve(), stamp)


def save_recording(source: Path, *, user_note: str | None = None,
                   overrides: dict | None = None, ensure_card: bool = False) -> RecordingMetadata:
    """Replace only the supplied fields; an empty note/dict explicitly clears it."""
    source = Path(source).resolve()
    with _lock:
        stamp = queue_state.file_fingerprint(source)
        previous, payload = _load(source, stamp)
        note = previous.user_note if user_note is None else user_note
        if not isinstance(note, str):
            raise ValueError("Примечание должно быть текстом.")
        settings = previous.overrides if overrides is None else _validated_overrides(overrides)
        current = RecordingMetadata(previous.recording_id, note, settings)
        if current == previous and (payload or not ensure_card):
            return current
        if not payload:
            if stamp is None:
                raise FileNotFoundError("Не удаётся определить исходную запись.")
            payload = {"recording_id": current.recording_id, "source_path": str(source),
                       "source_fingerprint": list(stamp)}
        payload.update(user_note=note, overrides=settings)
        queue_state.atomic_write_json(recordings_dir() / f"{current.recording_id}.json", payload, indent=2)
        return current


def relink_recording(old_source: Path, new_source: Path, *,
                     known_source: queue_state.FileFingerprint | None = None) -> RecordingMetadata:
    """Bind the existing card to a user-selected new location, retaining its ID."""
    old_source = Path(old_source).resolve()
    new_source = Path(new_source).resolve()
    with _lock:
        stamp = queue_state.file_fingerprint(new_source)
        if stamp is None:
            raise FileNotFoundError("Новый файл недоступен.")
        original, old_payload = _load(old_source, known_source or queue_state.file_fingerprint(old_source))
        current, payload = _load(new_source, stamp)
        if not old_payload:
            return current
        if list(stamp) != old_payload.get("source_fingerprint"):
            raise ValueError("Размер или время изменения отличаются от исходной записи.")
        if current.recording_id == original.recording_id:
            return original
        if payload:
            raise ValueError("У выбранной записи уже есть собственная карточка.")
        alias = {"recording_id": original.recording_id, "source_path": str(new_source)}
        queue_state.atomic_write_json(recordings_dir() / "links" / f"{_key(new_source, stamp)}.json", alias)
        return original


@contextmanager
def preserve_renamed_recording(source: Path, destination: Path, stamp: queue_state.FileFingerprint):
    """Prepare the alias before renaming, and remove new card files on failure."""
    with _lock, ExitStack() as rollback:
        original, original_payload = _load(source, stamp)
        target, target_payload = _load(destination, stamp)
        if target.recording_id != original.recording_id:
            if target_payload:
                raise ValueError("У нового имени уже есть другая карточка записи.")
            if not original_payload:
                card = recordings_dir() / f"{original.recording_id}.json"
                save_recording(source, ensure_card=True)
                rollback.callback(card.unlink, missing_ok=True)
            alias = recordings_dir() / "links" / f"{_key(destination, stamp)}.json"
            queue_state.atomic_write_json(alias, {
                "recording_id": original.recording_id, "source_path": str(destination),
            })
            rollback.callback(alias.unlink, missing_ok=True)
        yield
        rollback.pop_all()


def relocate_entry(entry: queue_state.QueueEntry, destination: Path, *, edited=None,
                   known_source: queue_state.FileFingerprint | None = None) -> queue_state.QueueEntry:
    """Prepare a local result before publishing the replacement path in the queue."""
    from ui.exporters import export_json, load_json_result

    stamp = queue_state.file_fingerprint(destination)
    if stamp is None:
        raise FileNotFoundError("Выбранный файл недоступен.")
    receipt = entry.completion
    expected = receipt.source if receipt else known_source
    if expected is None and entry.issue:
        expected = entry.issue.source
    if expected is not None and stamp != expected:
        raise ValueError("Размер или время изменения отличаются от исходной записи.")
    previous = queue_state.existing_saved_result_path(entry.path, stamp)
    if edited is None:
        if previous.is_file():
            edited = load_json_result(previous)
        elif receipt is not None:
            old_json, saved_stamp = receipt.outputs["json"]
            if queue_state.file_fingerprint(old_json) != saved_stamp:
                raise ValueError("Сохранённая расшифровка изменилась или недоступна.")
            edited = load_json_result(old_json)
    target = queue_state.saved_result_path(destination, stamp)
    if edited is not None and target.exists() and load_json_result(target) != edited:
        raise ValueError("Для выбранного файла уже сохранена другая расшифровка.")
    relink_recording(entry.path, destination, known_source=expected)
    if edited is None:
        return queue_state.QueueEntry(destination, issue=entry.issue if entry.issue and entry.issue.source else None)
    if not target.is_file():
        export_json(edited, target, source_path=destination)
    new_receipt = queue_state.record_completion(destination, stamp, {"json": target}, no_speech=edited.no_speech)
    return queue_state.QueueEntry(destination, new_receipt, auto_speakers=entry.auto_speakers,
                                  recognition_attempt=entry.recognition_attempt, requested_speakers=entry.requested_speakers)
