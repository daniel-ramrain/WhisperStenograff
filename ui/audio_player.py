"""Media transport bar with optional video preview, over QMediaPlayer.

Plays the source media file directly. For video containers a video surface is
shown above the transport bar so the user can scrub through the picture and
double-check the transcript against what is on screen; for audio files the
video surface is hidden and only the transport bar remains.

Gracefully degrades to a disabled no-op widget if QtMultimedia is unavailable.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import Signal, Qt, QUrl
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QSlider, QLabel

from transcribe import is_video_file

logger = logging.getLogger(__name__)

try:
    from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
    from PySide6.QtMultimediaWidgets import QVideoWidget
    AUDIO_AVAILABLE = True
except Exception:  # pragma: no cover - platform without multimedia backend
    AUDIO_AVAILABLE = False


def _fmt_time(ms: int) -> str:
    s = max(0, ms) // 1000
    m, s = divmod(s, 60)
    if m >= 60:
        h, m = divmod(m, 60)
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


class AudioPlayer(QWidget):
    """Transport bar + optional video preview.

    Emits position_changed(seconds) so the transcript can be highlighted in sync.
    """

    position_changed = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("audioPlayer")
        self._selected_path: Path | None = None
        self._pending_start_ms: int | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 6, 10, 6)
        outer.setSpacing(6)

        # --- Video surface (shown only for video files) ---
        self._video = None
        if AUDIO_AVAILABLE:
            self._video = QVideoWidget(self)
            # Min height keeps the picture usable; no hard max so the user can
            # enlarge it by dragging the splitter divider above the player.
            self._video.setMinimumHeight(140)
            self._video.setStyleSheet("background-color: #000000; border-radius: 6px;")
            self._video.setVisible(False)
            outer.addWidget(self._video, stretch=1)

        # --- Transport row ---
        transport = QHBoxLayout()
        transport.setContentsMargins(0, 0, 0, 0)
        transport.setSpacing(10)

        self._play_btn = QPushButton("▶")
        self._play_btn.setObjectName("playBtn")
        self._play_btn.setFixedWidth(40)
        self._play_btn.setEnabled(False)
        self._play_btn.clicked.connect(self._toggle_play)
        transport.addWidget(self._play_btn)

        self._cur_label = QLabel("00:00")
        self._cur_label.setObjectName("subtext")
        transport.addWidget(self._cur_label)

        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(0, 0)
        self._slider.sliderMoved.connect(self._on_slider_moved)
        self._slider.sliderReleased.connect(self._on_slider_released)
        transport.addWidget(self._slider, stretch=1)

        self._dur_label = QLabel("00:00")
        self._dur_label.setObjectName("subtext")
        transport.addWidget(self._dur_label)

        outer.addLayout(transport)
        self._error_label = QLabel()
        self._error_label.setWordWrap(True)
        self._error_label.hide()
        outer.addWidget(self._error_label)

        if AUDIO_AVAILABLE:
            self._player = QMediaPlayer(self)
            self._audio = QAudioOutput(self)
            self._player.setAudioOutput(self._audio)
            self._player.setVideoOutput(self._video)
            self._player.positionChanged.connect(self._on_position)
            self._player.durationChanged.connect(self._on_duration)
            self._player.playbackStateChanged.connect(self._on_state)
            self._player.mediaStatusChanged.connect(self._on_media_status)
            self._player.errorOccurred.connect(self._on_error)
        else:
            self._player = None
            self.setEnabled(False)
            self.setToolTip("Воспроизведение недоступно: модуль QtMultimedia не найден.")

    @property
    def available(self) -> bool:
        return AUDIO_AVAILABLE

    def set_source(self, path: Path | None):
        """Select a file. Loading media is deferred until the user asks to play."""
        if not AUDIO_AVAILABLE or self._selected_path == path:
            return
        self._pending_start_ms = None
        self._selected_path = path
        self._error_label.hide()
        if not self._player.source().isEmpty():
            self._player.stop()
            self._player.setSource(QUrl())
        self._slider.setRange(0, 0)
        self._cur_label.setText("00:00")
        self._dur_label.setText("00:00")
        self._video.setVisible(False)
        self._play_btn.setEnabled(path is not None)

    def _on_media_status(self, status):
        if status == QMediaPlayer.MediaStatus.InvalidMedia:
            self._pending_start_ms = None
        if self._pending_start_ms is None or status not in (
            QMediaPlayer.MediaStatus.LoadedMedia, QMediaPlayer.MediaStatus.BufferedMedia,
        ):
            return
        start = self._pending_start_ms
        self._pending_start_ms = None
        self._player.setPosition(start)
        self._player.play()

    def _on_error(self, error, error_string: str = ""):
        logger.error("Ошибка плеера (QMediaPlayer): %s — %s", error, error_string)
        if self._selected_path is None or self._player.source() != QUrl.fromLocalFile(str(self._selected_path)):
            return
        self._pending_start_ms = None
        message = ("Не удалось воспроизвести запись. Проверьте формат и целостность файла."
                   if error == QMediaPlayer.Error.FormatError
                   else "Не удалось воспроизвести запись. Подробности есть в журнале.")
        self._error_label.setText(message)
        self._error_label.show()

    def play_from(self, seconds: float):
        if not AUDIO_AVAILABLE or self._selected_path is None:
            return
        start = int(max(0.0, seconds) * 1000)
        url = QUrl.fromLocalFile(str(self._selected_path))
        status = self._player.mediaStatus()
        if self._player.source() != url or status == QMediaPlayer.MediaStatus.InvalidMedia:
            if self._player.source() == url:
                self._player.setSource(QUrl())
            self._error_label.hide()
            self._pending_start_ms = start
            logger.info("Плеер: загружаю превью %s", self._selected_path.name)
            self._video.setVisible(is_video_file(self._selected_path))
            self._player.setSource(url)
            return
        if status == QMediaPlayer.MediaStatus.LoadingMedia:
            self._pending_start_ms = start
            return
        self._player.setPosition(start)
        self._player.play()

    def stop(self):
        if AUDIO_AVAILABLE:
            self._pending_start_ms = None
            self._player.stop()

    def _toggle_play(self):
        if not AUDIO_AVAILABLE or self._selected_path is None:
            return
        if self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self._player.pause()
        else:
            self.play_from(0 if self._player.mediaStatus() == QMediaPlayer.MediaStatus.EndOfMedia
                           else self._player.position() / 1000)

    def _on_position(self, ms: int):
        if not self._slider.isSliderDown():
            self._slider.setValue(ms)
        self._cur_label.setText(_fmt_time(ms))
        self.position_changed.emit(ms / 1000.0)

    def _on_duration(self, ms: int):
        self._slider.setRange(0, ms)
        self._dur_label.setText(_fmt_time(ms))

    def _on_state(self, state):
        playing = state == QMediaPlayer.PlaybackState.PlayingState
        self._play_btn.setText("⏸" if playing else "▶")

    def _on_slider_moved(self, value: int):
        self._cur_label.setText(_fmt_time(value))
        # Live-scrub the video frame while dragging so the user can find a spot.
        if AUDIO_AVAILABLE:
            self._player.setPosition(value)

    def _on_slider_released(self):
        if AUDIO_AVAILABLE:
            self._player.setPosition(self._slider.value())
