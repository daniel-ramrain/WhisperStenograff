"""Application-wide logging setup.

Writes all logs to logs/app.log with rotation, plus optionally to console
and Qt log panel. Captures unhandled exceptions to a crash log.
"""

from __future__ import annotations

import faulthandler
import json
import logging
import logging.handlers
import math
import re
import sys
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = ROOT / "logs"
APP_LOG = LOGS_DIR / "app.log"
CRASH_LOG = LOGS_DIR / "crash.log"

# Kept open for the whole process so faulthandler can write a native-level
# traceback into crash.log on a hard crash (segfault / access violation that
# Python's excepthook never sees — e.g. a crashing Qt/ffmpeg plugin).
_fault_fp = None


_EVENT = re.compile(r"[a-z][a-z0-9._-]{0,80}")
_HF_SECRET = re.compile(r"\bhf_[A-Za-z0-9_-]{6,}")
_UI_LOG = logging.getLogger("ui.actions")
_NUMERIC_FIELDS = set("""
    count checked selected queue_size index ready errors batch batch_size previous_batch visible
    requested_batch effective_batch cpu_threads enabled seconds duration_seconds elapsed_ms
    needed_gb usable_gb free_gb reserve_gb ram_gb vram_gb success attempt percent
    diarize archive_mode retry_smaller_batch auto_batch defer_speakers_on_memory included_note speakers resumed deferred
""".split())
_TEXT_FIELDS = {
    "scope": {"queue", "file", "recording", "selected", "all", "global"},
    "device": {"cpu", "cuda"}, "precision": {"int8", "float16", "float32", "int8_float16"},
    "status": {"started", "finished", "done", "cancelled", "deferred", "error", "paused", "pending", "saved"},
    "format": {"json", "txt", "docx", "srt"}, "language": {"ru", "en"},
    "model": {"tiny", "base", "small", "medium", "large-v2", "large-v3", "large-v3-turbo"},
}


def log_ui_action(action: str, **fields) -> None:
    """Write a semantic UI event locally. Free text and arbitrary payloads are excluded."""
    if not _EVENT.fullmatch(action):
        return
    event = {"action": action}
    for key, value in fields.items():
        if key in _NUMERIC_FIELDS and type(value) in (bool, int, float) and math.isfinite(value):
            event[key] = value
        elif key in _TEXT_FIELDS and isinstance(value, str) and value in _TEXT_FIELDS[key]:
            event[key] = value
        elif key == "record_id" and isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value):
            event[key] = value
    _UI_LOG.info("UI %s", json.dumps(event, ensure_ascii=False, separators=(",", ":")))


def install_action_logging(app) -> None:
    """Observe activation, including keyboard navigation, without reading widget text."""
    from PySide6.QtCore import QObject, QEvent, Slot
    from PySide6.QtWidgets import QAbstractButton, QComboBox

    class ActionObserver(QObject):
        def eventFilter(self, obj, event):
            if (event.type() == QEvent.Type.Show and isinstance(obj, (QAbstractButton, QComboBox))
                    and not obj.property("_localActionConnected")):
                obj.setProperty("_localActionConnected", True)
                if isinstance(obj, QComboBox):
                    obj.activated.connect(self.chosen)
                else:
                    obj.clicked.connect(self.clicked)
            return False

        def _control(self):
            control = self.sender()
            parent = control.parent()
            while parent is not None:
                if type(parent).__module__.startswith("ui."):
                    for attr, widget in vars(parent).items():
                        if widget is control and re.fullmatch(r"_?[A-Za-z][A-Za-z0-9_]{0,48}", attr):
                            return f"{type(parent).__name__}.{attr.lstrip('_')}".lower()
                parent = parent.parent()
            # Use only the Qt type. A button label may contain a private filename.
            return "combo" if isinstance(control, QComboBox) else "button"

        @Slot(bool)
        def clicked(self, checked):
            log_ui_action("click." + self._control(), checked=checked)

        @Slot(int)
        def chosen(self, index):
            log_ui_action("choice." + self._control(), index=index)

    if not hasattr(app, "_local_action_observer"):
        app._local_action_observer = ActionObserver(app)
        app.installEventFilter(app._local_action_observer)


class _RedactedFormatter(logging.Formatter):
    def format(self, record):
        return _HF_SECRET.sub("[скрыто]", super().format(record))


def setup_logging() -> Path:
    """Configure root logger to write to logs/app.log with size-based rotation."""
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
    file_handler.setFormatter(_RedactedFormatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        "%Y-%m-%d %H:%M:%S",
    ))
    setattr(file_handler, "_app_log_handler", True)
    root.addHandler(file_handler)

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(_RedactedFormatter(
        "%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"
    ))
    setattr(console, "_app_log_handler", True)
    root.addHandler(console)

    sys.excepthook = _excepthook
    _enable_faulthandler()

    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info("WhisperStenograff session started")
    logger.info(f"Python {sys.version}")
    logger.info(f"ROOT = {ROOT}")
    logger.info("=" * 60)

    return APP_LOG


def _enable_faulthandler():
    """Dump a C-level traceback to crash.log on a hard (native) crash."""
    global _fault_fp
    if _fault_fp is not None:
        return
    try:
        LOGS_DIR.mkdir(exist_ok=True)
        _fault_fp = open(CRASH_LOG, "a", encoding="utf-8")
        _fault_fp.write(f"\n=== faulthandler armed {datetime.now()} ===\n")
        _fault_fp.flush()
        faulthandler.enable(file=_fault_fp, all_threads=True)
    except Exception:
        _fault_fp = None


def install_qt_message_handler():
    """Route Qt's own log messages (warnings/criticals/fatals) into our logger.

    Many native Qt failures (e.g. the media plugin) emit a Qt warning right
    before they crash; without this handler those messages are lost.
    """
    try:
        from PySide6.QtCore import qInstallMessageHandler, QtMsgType
    except Exception:
        return

    qt_logger = logging.getLogger("qt")
    level_map = {
        QtMsgType.QtDebugMsg: logging.DEBUG,
        QtMsgType.QtInfoMsg: logging.INFO,
        QtMsgType.QtWarningMsg: logging.WARNING,
        QtMsgType.QtCriticalMsg: logging.ERROR,
        QtMsgType.QtFatalMsg: logging.CRITICAL,
    }

    def _handler(mode, context, message):
        qt_logger.log(level_map.get(mode, logging.INFO), "%s", message)

    qInstallMessageHandler(_handler)


def _excepthook(exc_type, exc_value, exc_tb):
    """Catch unhandled exceptions, write to crash.log and app.log."""
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_tb)
        return

    tb_text = _HF_SECRET.sub("[скрыто]", "".join(traceback.format_exception(exc_type, exc_value, exc_tb)))

    logger = logging.getLogger("crash")
    logger.error("Unhandled exception:\n%s", tb_text)

    try:
        LOGS_DIR.mkdir(exist_ok=True)
        with open(CRASH_LOG, "a", encoding="utf-8") as f:
            f.write(f"\n=== {datetime.now()} ===\n{tb_text}\n")
    except OSError:
        pass

    sys.__excepthook__(exc_type, exc_value, exc_tb)
