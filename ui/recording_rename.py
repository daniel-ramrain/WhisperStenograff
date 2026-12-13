"""Rename a source file and publish the new path only after saving its state."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path, PureWindowsPath
from shutil import copyfileobj, copystat
from typing import TYPE_CHECKING

from ui import queue_state
from ui.exporters import load_json_result, save_editor_json
from ui.recording_metadata import preserve_renamed_recording

if TYPE_CHECKING:
    from transcribe import TranscribeConfig, TranscribeResult


logger = logging.getLogger(__name__)
_INVALID_NAME = re.compile(r'[\x00-\x1f<>:"/\\|?*]')


class RecordingRenameError(OSError):
    """The recording could not be renamed safely."""


def _destination(source: Path, new_name: str) -> Path:
    name = f"{new_name}{source.suffix}"
    if (not new_name.strip() or new_name.endswith((" ", ".")) or _INVALID_NAME.search(new_name)
            or PureWindowsPath(name).is_reserved() or len(name.encode("utf-16-le")) // 2 > 255):
        raise RecordingRenameError("Укажите допустимое имя файла без расширения.")
    return source.with_name(name)


def _rename_without_overwriting(source: Path, destination: Path) -> None:
    if os.name == "nt":
        source.rename(destination)
        return
    # POSIX rename can replace a destination created since our collision check.
    # A same-directory link claims the new name exclusively before the old is removed.
    os.link(source, destination)
    try:
        source.unlink()
    except OSError:
        destination.unlink()
        raise


def _alignment_checkpoint(entry: queue_state.QueueEntry, source: Path, stamp: queue_state.FileFingerprint,
                          config: TranscribeConfig | None) -> Path | None:
    name = entry.align_checkpoint
    if not name or Path(name).name != name or entry.align_source != stamp:
        return None

    from transcribe import CHECKPOINT_DIR, TranscribeEngine

    checkpoint = CHECKPOINT_DIR / name
    if not checkpoint.is_file():
        return None
    location = TranscribeEngine._checkpoint_location(source, config) if config is not None else None
    if location is None or location[0] != checkpoint:
        raise RecordingRenameError(
            "У записи сохранён прогресс выравнивания. Завершите обработку с её параметрами перед переименованием."
        )
    return checkpoint


def _read_result(entry: queue_state.QueueEntry, source: Path, stamp: queue_state.FileFingerprint,
                 edited: TranscribeResult | None) -> tuple[TranscribeResult | None, Path | None]:
    previous = queue_state.existing_saved_result_path(source, stamp)
    if previous.is_file():
        return (edited if edited is not None else load_json_result(previous)), previous
    if edited is not None or entry.completion is None:
        return edited, None
    if not entry.completion.has_current_transcript(source):
        raise RecordingRenameError("Сохранённая расшифровка изменилась или недоступна.")
    return load_json_result(entry.completion.json_path), None


def _remove_storage_copy(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.warning("Не удалось удалить прежнюю копию внутренних данных записи", exc_info=True)


def _copy_checkpoint(source: Path, destination: Path, config: TranscribeConfig, rollback: ExitStack) -> str:
    from transcribe import TranscribeEngine

    location = TranscribeEngine._checkpoint_location(destination, config)
    if location is None:
        raise RecordingRenameError("Не удалось привязать сохранённый прогресс выравнивания к новому имени.")
    target, _ = location
    try:
        with source.open("rb") as original, target.open("xb") as output:
            rollback.callback(_remove_storage_copy, target)
            copyfileobj(original, output)
    except FileExistsError as error:
        raise RecordingRenameError("Под новым именем уже сохранён прогресс выравнивания.") from error
    copystat(source, target)
    return target.name


def rename_recording(entry: queue_state.QueueEntry, new_name: str, entries: Sequence[queue_state.QueueEntry], *,
                     edited: TranscribeResult | None = None, known_source: queue_state.FileFingerprint | None = None,
                     checkpoint_config: TranscribeConfig | None = None) -> queue_state.QueueEntry:
    """Rename in the same directory while keeping the result and queue entry consistent."""
    try:
        position = entries.index(entry)
        if entry.path.is_symlink():
            raise RecordingRenameError("Выберите исходный медиафайл, чтобы изменить его имя.")
        source = entry.path.resolve()
        destination = _destination(source, new_name)
        if source.name == destination.name:
            return entry
        if any(other.path.resolve() == destination for index, other in enumerate(entries) if index != position):
            raise RecordingRenameError("Файл с таким именем уже есть в очереди.")

        stamp = queue_state.file_fingerprint(source)
        if stamp is None:
            raise RecordingRenameError("Исходный файл недоступен.")
        receipt = entry.completion
        if (receipt is not None and receipt.source != stamp) or (known_source is not None and known_source != stamp):
            raise RecordingRenameError("Исходный файл изменился. Обновите запись в очереди и повторите попытку.")

        if os.path.lexists(destination) and (os.name != "nt" or source != destination or not source.samefile(destination)):
            raise RecordingRenameError("Файл с таким именем уже существует в этой папке.")

        result, old_result = _read_result(entry, source, stamp, edited)
        checkpoint = _alignment_checkpoint(entry, source, stamp, checkpoint_config)
        issue = entry.issue if entry.issue is not None and entry.issue.source == stamp else None
        with preserve_renamed_recording(source, destination, stamp), ExitStack() as rollback:
            original_info = source.stat()
            if (original_info.st_size, original_info.st_mtime_ns) != stamp:
                raise RecordingRenameError("Исходный файл изменился во время переименования.")
            _rename_without_overwriting(source, destination)
            try:
                if (not os.path.samestat(original_info, destination.stat())
                        or queue_state.file_fingerprint(destination) != stamp):
                    raise RecordingRenameError("Исходный файл изменился во время переименования.")
                canonical = queue_state.saved_result_path(destination, stamp)
                target_result = queue_state.existing_saved_result_path(destination, stamp)
                if os.path.lexists(canonical) or os.path.lexists(target_result):
                    raise RecordingRenameError("Под новым именем уже есть сохранённая расшифровка.")
                completion = None
                if result is not None:
                    rollback.callback(_remove_storage_copy, canonical)
                    save_editor_json(result, canonical, source_path=destination, auto_speakers=entry.auto_speakers)
                    outputs = {"json": canonical}
                    if receipt is not None:
                        outputs.update({name: path for name, (path, fingerprint) in receipt.outputs.items()
                                        if name != "json" and queue_state.file_fingerprint(path) == fingerprint})
                    completion = queue_state.record_completion(destination, stamp, outputs, no_speech=result.no_speech)

                alignment = _copy_checkpoint(checkpoint, destination, checkpoint_config, rollback) if checkpoint else None
                renamed = replace(entry, path=destination, completion=completion, issue=issue,
                                  align_checkpoint=alignment, align_source=stamp if alignment else None)
                updated_queue = list(entries)
                updated_queue[position] = renamed
                if not queue_state.save_queue(updated_queue):
                    raise RecordingRenameError("Не удалось сохранить очередь. Имя файла восстановлено.")
            except BaseException as error:
                try:
                    if not os.path.samestat(original_info, destination.stat()):
                        raise OSError("Файл назначения изменился.")
                    _rename_without_overwriting(destination, source)
                except OSError:
                    raise RecordingRenameError(
                        f"Не удалось вернуть исходное имя. Проверьте в папке записи файлы «{source.name}» и «{destination.name}»."
                    ) from error
                raise
            rollback.pop_all()

        if old_result is not None and old_result != canonical:
            _remove_storage_copy(old_result)
        if checkpoint is not None:
            _remove_storage_copy(checkpoint)
        return renamed
    except RecordingRenameError:
        raise
    except FileExistsError as error:
        raise RecordingRenameError("Файл с таким именем уже существует.") from error
    except PermissionError as error:
        raise RecordingRenameError(
            "Файл или папка недоступны для записи. Проверьте права и закройте файл в других приложениях."
        ) from error
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
        raise RecordingRenameError(f"Не удалось переименовать файл. {error}") from error
