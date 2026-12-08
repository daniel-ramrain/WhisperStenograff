"""Project-local snapshots of the editor's result before an explicit new transcription."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING
from uuid import uuid4

from ui import queue_state
from ui.recording_metadata import recording_id_for, save_recording

if TYPE_CHECKING:
    from transcribe import TranscribeResult


_STAMP_FORMAT = "%Y-%m-%d_%H-%M-%S.%fZ"
_SAVE_LOCK = Lock()


def versions_dir(source: Path, fingerprint: queue_state.FileFingerprint) -> Path:
    return queue_state.result_state_dir() / "versions" / recording_id_for(source, fingerprint)


def save_version(source: Path, fingerprint: queue_state.FileFingerprint, result: TranscribeResult) -> Path:
    if queue_state.file_fingerprint(source) != fingerprint:
        raise OSError("Запись изменилась или недоступна. Предыдущую версию сохранить не удалось.")

    # Keep the editor's exact timecodes and warnings as well as manual text and speaker edits.
    payload = asdict(result)
    payload.update(source_fingerprint=list(fingerprint), status="no_speech" if result.no_speech else "done",
                   diarization_pending=result.diarization_pending and not result.no_speech)
    with _SAVE_LOCK:
        # A first snapshot also makes the stable card identity available to the
        # existing "Указать расположение" action, even for a recording without a note.
        card = save_recording(source, ensure_card=True)
        if card.recording_id != recording_id_for(source, fingerprint):
            raise OSError("Запись изменилась в момент сохранения версии.")
        versions = list_versions(source, fingerprint)
        if versions:
            try:
                previous = json.loads(versions[0].read_text(encoding="utf-8"))
            except (OSError, ValueError):
                previous = None
            if isinstance(previous, dict):
                previous.pop("saved_at", None)
                previous.pop("source_path", None)
                if previous == payload:
                    return versions[0]
        saved_at = datetime.now(timezone.utc)
        path = versions_dir(source, fingerprint) / f"{saved_at.strftime(_STAMP_FORMAT)}_{uuid4().hex}.json"
        payload.update(saved_at=saved_at.isoformat(), source_path=str(source.resolve()))
        queue_state.atomic_write_json(path, payload, indent=2)
        return path


def list_versions(source: Path, fingerprint: queue_state.FileFingerprint) -> list[Path]:
    folder = versions_dir(source, fingerprint)
    try:
        return sorted((entry for entry in folder.iterdir() if entry.suffix == ".json" and entry.is_file()),
                      reverse=True)
    except FileNotFoundError:
        return []


def version_label(path: Path) -> str:
    try:
        timestamp, _ = path.stem.rsplit("_", 1)
        saved = datetime.strptime(timestamp, _STAMP_FORMAT).replace(tzinfo=timezone.utc)
        return saved.astimezone().strftime("%d.%m.%Y в %H:%M:%S,%f").rstrip("0").rstrip(",")
    except ValueError:
        return path.name
