"""Persist the queue, completed results, and processing issues."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

logger = logging.getLogger(__name__)

_PROJECT_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_STATE_PATH = _PROJECT_DIR / "tmp" / "queue.json"
_STATE_PATH = _DEFAULT_STATE_PATH

FileFingerprint = tuple[int, int]


def file_fingerprint(path: Path) -> FileFingerprint | None:
    try:
        info = path.stat()
    except OSError:
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    return info.st_size, info.st_mtime_ns


@dataclass(frozen=True)
class QueueCompletion:
    source: FileFingerprint
    outputs: dict[str, tuple[Path, FileFingerprint]]
    no_speech: bool
    diarization_pending: bool = False
    has_speaker_labels: bool | None = None

    @property
    def json_path(self) -> Path:
        return self.outputs["json"][0]

    def is_current(self, path: Path) -> bool:
        return file_fingerprint(path) == self.source and all(
            file_fingerprint(output_path) == fingerprint
            for output_path, fingerprint in self.outputs.values()
        )

    def has_current_transcript(self, path: Path) -> bool:
        """A missing derivative export does not invalidate the transcript."""
        json_path, json_stamp = self.outputs["json"]
        return file_fingerprint(path) == self.source and file_fingerprint(json_path) == json_stamp


@dataclass(frozen=True)
class QueueIssue:
    source: FileFingerprint | None
    reason: str
    deferred: bool = False

    def is_current(self, path: Path) -> bool:
        # A missing or unreadable source becomes eligible again once accessible.
        return file_fingerprint(path) == self.source


@dataclass(frozen=True)
class QueueEntry:
    path: Path
    completion: QueueCompletion | None = None
    issue: QueueIssue | None = None
    auto_speakers: bool = False
    recognition_attempt: str | None = None
    align_checkpoint: str | None = None
    align_source: FileFingerprint | None = None
    requested_speakers: bool = False


def read_diarization_pending(payload: Mapping[str, object], *, no_speech: bool) -> bool:
    pending = payload.get("diarization_pending", False)
    if not isinstance(pending, bool) or (pending and no_speech):
        raise ValueError("Некорректный статус ожидающей диаризации.")
    return pending


def record_completion(
    source_path: Path,
    source_before: FileFingerprint | None,
    outputs: Mapping[str, Path],
    *,
    no_speech: bool,
) -> QueueCompletion:
    completion, _ = inspect_saved_result(source_path, source_before, outputs, no_speech=no_speech)
    return completion


def inspect_saved_result(
    source_path: Path,
    source_before: FileFingerprint | None,
    outputs: Mapping[str, Path],
    *,
    no_speech: bool,
) -> tuple[QueueCompletion, bool | None]:
    """Verify ownership and read the recovery intent, absent in older documents."""
    if source_before is None or file_fingerprint(source_path) != source_before:
        raise OSError("Исходный файл изменился во время обработки.")
    if "json" not in outputs:
        raise ValueError("Экспорт JSON отсутствует.")

    recorded_outputs = {}
    for key, path in outputs.items():
        path = path.resolve()
        fingerprint = file_fingerprint(path)
        if fingerprint is None:
            raise OSError(f"Экспорт не найден: {path.name}")
        recorded_outputs[key] = (path, fingerprint)

    json_path, _ = recorded_outputs["json"]
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    status = "no_speech" if no_speech else "done"
    if (not isinstance(payload, dict) or not isinstance(payload.get("segments"), list)
            or payload.get("source_path") != str(source_path.resolve())
            or payload.get("status") != status):
        raise ValueError("Экспортированный JSON не соответствует исходному файлу и статусу.")
    pending = read_diarization_pending(payload, no_speech=no_speech)
    intent = payload.get("auto_speakers")
    completion = QueueCompletion(source_before, recorded_outputs, no_speech, pending, _has_labels(payload))
    return completion, intent if isinstance(intent, bool) else None


def _has_labels(payload: dict) -> bool:
    for segment in payload["segments"]:
        if not isinstance(segment, dict):
            continue
        text, label = segment.get("text"), segment.get("speaker")
        if isinstance(text, str) and text.strip() and isinstance(label, str) and label.strip() not in ("", "UNKNOWN"):
            return True
    return False


def read_speaker_labels(path: Path) -> bool:
    """Index a legacy receipt once without retaining its transcript in the UI."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("segments"), list):
        raise ValueError("Некорректная расшифровка")
    return _has_labels(payload)


def _entry_to_json(entry: QueueEntry) -> dict:
    data = {"path": str(entry.path.absolute())}
    if entry.completion is not None:
        data["completion"] = {
            "source": entry.completion.source,
            "outputs": {name: [str(path), stamp]
                        for name, (path, stamp) in entry.completion.outputs.items()},
            "no_speech": entry.completion.no_speech,
            "diarization_pending": entry.completion.diarization_pending,
        }
        if entry.completion.has_speaker_labels is not None:
            data["completion"]["has_speaker_labels"] = entry.completion.has_speaker_labels
        if entry.auto_speakers and not entry.completion.no_speech:
            data["auto_speakers"] = True
        if entry.requested_speakers and not entry.completion.no_speech:
            data["requested_speakers"] = True
        if entry.recognition_attempt:
            data["recognition_attempt"] = entry.recognition_attempt
    if entry.issue is not None:
        data["issue"] = {
            "source": entry.issue.source,
            "reason": entry.issue.reason,
            "deferred": entry.issue.deferred,
        }
    if entry.align_checkpoint and entry.align_source is not None:
        data["alignment"] = {"checkpoint": entry.align_checkpoint, "source": entry.align_source}
    return data


def atomic_write_json(path: Path, data: dict, *, indent: int | None = None) -> None:
    """Replace a JSON file only after the new contents were written."""
    temporary_path = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            # The final filename may already be near the Windows path limit.
            prefix=".ws-", suffix=".tmp", delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(data, temporary, ensure_ascii=False, indent=indent)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                logger.debug("Не удалось убрать временный файл JSON", exc_info=True)


def result_state_dir() -> Path:
    root = _PROJECT_DIR if _STATE_PATH == _DEFAULT_STATE_PATH else _STATE_PATH.parent
    return root / "result-state"


def saved_result_path(source: Path, fingerprint: FileFingerprint) -> Path:
    """Canonical editor result, specific to this version of the recording."""
    identity = f"{source.resolve()}|{fingerprint[0]}|{fingerprint[1]}"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return result_state_dir() / f"{digest}.json"


def existing_saved_result_path(source: Path, fingerprint: FileFingerprint) -> Path:
    current = saved_result_path(source, fingerprint)
    if current.is_file():
        return current
    legacy = _STATE_PATH.parent / "edited-results" / current.name
    return legacy if legacy.is_file() else current


def save_queue(entries: list[QueueEntry]) -> bool:
    try:
        atomic_write_json(_STATE_PATH, {"files": [_entry_to_json(entry) for entry in entries]})
        return True
    except (OSError, ValueError, TypeError) as exc:
        logger.warning("Не удалось сохранить очередь: %s", exc)
        return False


def _read_fingerprint(raw) -> FileFingerprint:
    size, mtime_ns = raw
    if type(size) is not int or type(mtime_ns) is not int:
        raise ValueError("Invalid file fingerprint")
    return size, mtime_ns


def _read_completion(raw) -> QueueCompletion | None:
    try:
        source = _read_fingerprint(raw["source"])
        outputs = {key: (Path(path), _read_fingerprint(stamp))
                   for key, (path, stamp) in raw["outputs"].items()}
        no_speech = raw["no_speech"]
        if "json" in outputs and isinstance(no_speech, bool):
            pending = read_diarization_pending(raw, no_speech=no_speech)
            labels = raw.get("has_speaker_labels")
            return QueueCompletion(source, outputs, no_speech, pending, labels if isinstance(labels, bool) else None)
    except (AttributeError, KeyError, TypeError, ValueError):
        pass
    return None


def _read_issue(raw: object) -> QueueIssue | None:
    if not isinstance(raw, dict):
        return None
    reason = raw.get("reason")
    deferred = raw.get("deferred", False)
    if not isinstance(reason, str) or not reason.strip() or not isinstance(deferred, bool):
        return None
    try:
        source = raw["source"]
        if source is not None:
            source = _read_fingerprint(source)
    except (KeyError, TypeError, ValueError):
        return None
    return QueueIssue(source, reason, deferred)


def _read_alignment(raw: object) -> tuple[str | None, FileFingerprint | None]:
    if isinstance(raw, dict):
        name = raw.get("checkpoint")
        if isinstance(name, str) and name.endswith(".json") and Path(name).name == name:
            try:
                return name, _read_fingerprint(raw["source"])
            except (KeyError, TypeError, ValueError):
                pass
    return None, None


def load_queue() -> list[QueueEntry]:
    """Read current records and legacy queues that stored only paths."""
    try:
        payload = json.loads(_STATE_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as exc:
        logger.warning("Не удалось прочитать сохранённую очередь: %s", exc)
        return []

    files = payload.get("files") if isinstance(payload, dict) else None
    if not isinstance(files, list):
        return []
    entries = []
    for raw in files:
        if isinstance(raw, str) and raw:
            entries.append(QueueEntry(Path(raw)))
        elif isinstance(raw, dict) and isinstance(raw.get("path"), str) and raw["path"]:
            completion = _read_completion(raw.get("completion"))
            attempt = raw.get("recognition_attempt")
            entries.append(QueueEntry(
                Path(raw["path"]),
                completion,
                _read_issue(raw.get("issue")),
                raw.get("auto_speakers") is True and completion is not None and not completion.no_speech,
                attempt if completion and isinstance(attempt, str) and re.fullmatch(r"[a-f0-9]{32}", attempt) else None,
                *_read_alignment(raw.get("alignment")),
                requested_speakers=raw.get("requested_speakers") is True and completion is not None
                    and not completion.no_speech,
            ))
    return entries
