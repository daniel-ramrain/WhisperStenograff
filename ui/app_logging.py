"""Application-wide logging setup.

Writes all logs to logs/app.log with rotation, plus optionally to console
and Qt log panel. Captures unhandled exceptions to a crash log.
"""

from __future__ import annotations

import logging
import logging.handlers
import sys
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = ROOT / "logs"
APP_LOG = LOGS_DIR / "app.log"
CRASH_LOG = LOGS_DIR / "crash.log"


def setup_logging() -> Path:
    """Configure root logger to write to logs/app.log with daily rotation."""
    LOGS_DIR.mkdir(exist_ok=True)

    root = logging.getLogger()
    root.setLevel(logging.INFO)

    for h in list(root.handlers):
        if getattr(h, "_app_log_handler", False):
            return APP_LOG

    file_handler = logging.handlers.RotatingFileHandler(
        APP_LOG, maxBytes=5 * 1024 * 1024, backupCount=5,
        encoding="utf-8", delay=True,
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        "%Y-%m-%d %H:%M:%S",
    ))
    setattr(file_handler, "_app_log_handler", True)
    root.addHandler(file_handler)

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"
    ))
    setattr(console, "_app_log_handler", True)
    root.addHandler(console)

    sys.excepthook = _excepthook

    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info("WhisperStenograff session started")
    logger.info(f"Python {sys.version}")
    logger.info(f"ROOT = {ROOT}")
    logger.info("=" * 60)

    return APP_LOG


def _excepthook(exc_type, exc_value, exc_tb):
    """Catch unhandled exceptions, write to crash.log and app.log."""
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_tb)
        return

    tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))

    logger = logging.getLogger("crash")
    logger.error("Unhandled exception:\n%s", tb_text)

    try:
        LOGS_DIR.mkdir(exist_ok=True)
        with open(CRASH_LOG, "a", encoding="utf-8") as f:
            f.write(f"\n=== {datetime.now()} ===\n{tb_text}\n")
    except OSError:
        pass

    sys.__excepthook__(exc_type, exc_value, exc_tb)
