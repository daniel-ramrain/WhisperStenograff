"""Persist the file queue between sessions.

Stores just the list of file paths so that if the app is closed (or crashes)
mid-way, the user can pick up where they left off instead of re-adding files.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_STATE_PATH = Path(__file__).resolve().parent.parent / "tmp" / "queue.json"


def save_queue(paths: list[Path]) -> None:
    """Write the current queue paths to disk. Best effort, never raises."""
    try:
        _STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        data = {"files": [str(p) for p in paths]}
        _STATE_PATH.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception as exc:
        logger.debug("Не удалось сохранить очередь: %s", exc)


def load_queue() -> list[Path]:
    """Return previously saved queue paths that still exist on disk."""
    if not _STATE_PATH.exists():
        return []
    try:
        data = json.loads(_STATE_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.debug("Не удалось прочитать сохранённую очередь: %s", exc)
        return []
    result: list[Path] = []
    for raw in data.get("files", []):
        p = Path(raw)
        if p.is_file():
            result.append(p)
    return result


def clear_queue() -> None:
    try:
        _STATE_PATH.unlink(missing_ok=True)
    except Exception:
        pass
