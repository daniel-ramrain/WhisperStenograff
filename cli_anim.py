"""Colourful CLI progress animation: a kitten chasing a kite.

The animator owns a single live line at the bottom of the terminal (redrawn
via carriage return). Permanent log lines are printed *above* it through
`log()`, so the full technical process stays visible while a colourful bar
and a running kitten show overall progress.

Designed to degrade gracefully:
  - no TTY / ANSI -> animation disabled, log() still prints every line
  - no UTF-8      -> ASCII fallback glyphs
"""

from __future__ import annotations

import sys
import threading
import time

_RESET = "\033[0m"
_CLEAR_EOL = "\033[K"

# Rainbow stops used to colour the filled part of the progress bar.
_PALETTE = [
    (243, 139, 168),  # red
    (250, 179, 135),  # orange
    (249, 226, 175),  # yellow
    (166, 227, 161),  # green
    (137, 220, 235),  # sky
    (137, 180, 250),  # blue
    (203, 166, 247),  # mauve
]
_DIM = "\033[38;2;69;71;90m"      # empty bar segments
_C_SPEED = "\033[38;2;249;226;175m"   # yellow speed lines
_C_CAT = "\033[38;2;250;179;135m"     # orange kitten
_C_STRING = "\033[38;2;108;112;134m"  # grey kite string
_C_KITE = "\033[38;2;137;220;235m"    # sky-blue kite


def _truecolor(rgb: tuple[int, int, int]) -> str:
    r, g, b = rgb
    return f"\033[38;2;{r};{g};{b}m"


def _supports_unicode() -> bool:
    enc = (getattr(sys.stdout, "encoding", "") or "").lower()
    return "utf" in enc


def _enable_windows_ansi() -> bool:
    """Turn on ANSI escape processing in the Windows console. No-op elsewhere."""
    if sys.platform != "win32":
        return True
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
        kernel32.SetConsoleMode(
            handle, mode.value | ENABLE_VIRTUAL_TERMINAL_PROCESSING
        )
        return True
    except Exception:
        return False


class CliAnimator:
    BAR_WIDTH = 16
    FIELD = 18          # how far the kitten runs before catching the kite
    INTERVAL = 0.12     # seconds between frames

    def __init__(self, enabled: bool = True):
        is_tty = bool(getattr(sys.stdout, "isatty", lambda: False)())
        ansi_ok = _enable_windows_ansi()
        self.enabled = enabled and is_tty and ansi_ok

        unicode = _supports_unicode()
        if unicode:
            self._fill, self._empty = "█", "░"
            self._kite = "🪁"
            self._string = "~~"
            self._spinner = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
        else:
            self._fill, self._empty = "#", "-"
            self._kite = "<x"
            self._string = "~~"
            self._spinner = ["|", "/", "-", "\\"]
        # Two-frame running kitten (constant width to keep the layout steady).
        self._cat_frames = ("=^.^=", "=^o^=")

        self._lock = threading.RLock()
        self._frame = 0
        self._progress = 0.0
        self._label = "Запуск"
        self._indeterminate = False
        self._running = False
        self._thread: threading.Thread | None = None

    # -- public API --

    def start(self):
        if not self.enabled or self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def update(self, progress: float, label: str):
        with self._lock:
            self._indeterminate = False
            self._progress = max(0.0, min(1.0, progress))
            self._label = label

    def pulse(self, label: str):
        """Indeterminate mode: no known percent, just show 'still working'."""
        with self._lock:
            self._indeterminate = True
            self._label = label

    def log(self, message: str):
        """Print a permanent line above the live animation line."""
        with self._lock:
            if self.enabled:
                sys.stdout.write("\r" + _CLEAR_EOL)
            print(message, flush=True)

    def stop(self):
        self._running = False
        thread = self._thread
        if thread is not None:
            thread.join(timeout=1.0)
        if self.enabled:
            with self._lock:
                sys.stdout.write("\r" + _CLEAR_EOL)
                sys.stdout.flush()

    # -- rendering --

    def _loop(self):
        while self._running:
            with self._lock:
                sys.stdout.write(self._render())
                sys.stdout.flush()
                self._frame += 1
            time.sleep(self.INTERVAL)

    def _render(self) -> str:
        if self._indeterminate:
            bar = self._render_marquee()
            spin = self._spinner[self._frame % len(self._spinner)]
            chase = self._chase(self._frame % (self.FIELD + 1))
            return f"\r{bar} {spin}  {chase}  {_RESET}{self._label}{_RESET}{_CLEAR_EOL}"
        bar = self._render_bar()
        chase = self._chase(min(int(self._progress * self.FIELD), self.FIELD))
        pct = int(self._progress * 100)
        return f"\r{bar} {pct:3d}%  {chase}  {_RESET}{self._label}{_RESET}{_CLEAR_EOL}"

    def _render_bar(self) -> str:
        filled = int(self._progress * self.BAR_WIDTH)
        out = []
        for i in range(self.BAR_WIDTH):
            if i < filled:
                rgb = _PALETTE[(i + self._frame) % len(_PALETTE)]
                out.append(_truecolor(rgb) + self._fill)
            else:
                out.append(_DIM + self._empty)
        return "".join(out) + _RESET

    def _render_marquee(self) -> str:
        """A 4-wide rainbow block sweeping across the bar (no known percent)."""
        block = 4
        head = self._frame % self.BAR_WIDTH
        out = []
        for i in range(self.BAR_WIDTH):
            if (i - head) % self.BAR_WIDTH < block:
                rgb = _PALETTE[(i + self._frame) % len(_PALETTE)]
                out.append(_truecolor(rgb) + self._fill)
            else:
                out.append(_DIM + self._empty)
        return "".join(out) + _RESET

    def _chase(self, pos: int) -> str:
        pos = max(0, min(pos, self.FIELD))
        cat = self._cat_frames[self._frame % len(self._cat_frames)]

        if pos > 0:
            speed = ">" if self._frame % 2 else " "
            left = " " * (pos - 1) + _C_SPEED + speed
        else:
            left = ""
        gap = " " * (self.FIELD - pos)

        return (
            f"{left}{_C_CAT}{cat}{_RESET}"
            f"{gap}{_C_STRING}{self._string}{_C_KITE}{self._kite}{_RESET}"
        )
