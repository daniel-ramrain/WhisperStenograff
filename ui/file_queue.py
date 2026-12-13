"""File queue panel with drag-and-drop, per-file progress and duration."""

from __future__ import annotations

import logging
import math
import shutil
import stat
from collections import deque
from collections.abc import Callable
from html import escape
from pathlib import Path

from PySide6.QtCore import (
    QEasingCurve, QModelIndex, QProcess, QSignalBlocker, Qt, QTimer, QUrl, QVariantAnimation, Signal,
)
from PySide6.QtGui import QColor, QFontMetrics, QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QWidget, QPushButton, QCheckBox,
    QGraphicsOpacityEffect, QListWidget, QListWidgetItem, QFileDialog, QLabel, QProgressBar,
    QFrame, QLineEdit, QComboBox, QMenu, QStackedWidget, QToolButton,
)

from transcribe import SUPPORTED_EXTENSIONS

logger = logging.getLogger(__name__)

_PROBE_TIMEOUT_MS = 30_000
_ProbeStamp = tuple[int, int, int, int, int]


def _probe_stamp(path: Path) -> _ProbeStamp | None:
    try:
        info = path.stat()
    except OSError:
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


class FileStatus:
    PENDING = "В очереди"
    PROCESSING = "Обработка..."
    DONE = "Готово"
    TEXT_READY = "Текст готов"
    NO_SPEECH = "Речь не обнаружена"
    ERROR = "Ошибка"
    DEFERRED = "Отложен"
    UNSAVED = "Очередь не сохранена"


_STATUS_ICONS = {
    FileStatus.PENDING: "•",
    FileStatus.PROCESSING: "▶",
    FileStatus.DONE: "✓",
    FileStatus.TEXT_READY: "✓",
    FileStatus.NO_SPEECH: "—",
    FileStatus.ERROR: "✗",
    FileStatus.DEFERRED: "Ⅱ",
    FileStatus.UNSAVED: "!",
}
_STATUS_COLORS = {
    FileStatus.PENDING: "#6c7086",
    FileStatus.PROCESSING: "#89b4fa",
    FileStatus.DONE: "#a6e3a1",
    FileStatus.TEXT_READY: "#a6e3a1",
    FileStatus.NO_SPEECH: "#f9e2af",
    FileStatus.ERROR: "#f38ba8",
    FileStatus.DEFERRED: "#f9e2af",
    FileStatus.UNSAVED: "#f9e2af",
}


def _fmt_dur(seconds: float) -> str:
    s = int(seconds)
    m, s = divmod(s, 60)
    if m >= 60:
        h, m = divmod(m, 60)
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


class _ElidedLabel(QLabel):
    """QLabel that shows '…' in the middle when the text is too wide.

    Middle elision keeps both the start of the name and its extension visible,
    so long file names stay recognisable. The full name is always in a tooltip.
    """

    def __init__(self, text: str = "", parent=None):
        super().__init__(parent)
        self._full = text
        self.setToolTip(text)
        self._render()

    def setText(self, text: str):  # noqa: N802 (Qt naming)
        self._full = text
        self.setToolTip(text)
        self._render()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._render()

    def _render(self):
        fm = QFontMetrics(self.font())
        elided = fm.elidedText(
            self._full, Qt.TextElideMode.ElideMiddle, max(0, self.width() - 2)
        )
        super().setText(elided)


class _ActivityIcon(QLabel):
    """Animate only while the active recognition row is visible."""
    def __init__(self):
        super().__init__()
        self.setFixedSize(16, 16)
        self._phase = 0
        self._recognizing = False

    def set_recognizing(self, enabled):
        self._recognizing = enabled
        self._sync_timer()
        self.update()

    def _sync_timer(self):
        running = bool(getattr(self, "_timer_id", 0))
        if self._recognizing and self.isVisible() and not running:
            self._timer_id = self.startTimer(100)
        elif running and (not self._recognizing or not self.isVisible()):
            self.killTimer(self._timer_id)
            self._timer_id = 0

    def hideEvent(self, event):
        super().hideEvent(event)
        self._sync_timer()

    def showEvent(self, event):
        super().showEvent(event)
        self._sync_timer()

    def timerEvent(self, event):
        if event.timerId() == getattr(self, "_timer_id", 0):
            self._phase = (self._phase + 1) % 12
            self.update()
        else:
            super().timerEvent(event)

    def paintEvent(self, event):
        if not self._recognizing:
            super().paintEvent(event)
            return
        painter = QPainter(self)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#89b4fa"))
        for i in range(5):
            height = 3 + round(9 * (1 + math.sin(self._phase * math.pi / 6 + i * 1.4)) / 2)
            painter.drawRoundedRect(i*3, (16-height)//2, 2, height, 1, 1)


class _FileRow(QWidget):
    """Card-style row: status icon + file name, then status text + duration,
    with an inline progress bar while the file is being processed."""

    def __init__(self, name: str, parent=None):
        super().__init__(parent)
        self.setStyleSheet("QLabel, QCheckBox, QFrame { background: transparent; }")
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 7, 8, 7)
        layout.setSpacing(4)

        top = QHBoxLayout()
        top.setSpacing(8)
        self.retry_check = QCheckBox()
        self.retry_check.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.retry_check.setToolTip("Отметить запись для команд очереди")
        self.retry_check.setAccessibleName(f"Отметить запись: {name}")
        top.addWidget(self.retry_check)

        self._step = ""
        self._speakers_requested = False
        self._icon = _ActivityIcon()
        self._name = _ElidedLabel(name)
        self._name.setStyleSheet("font-size: 13px; font-weight: 600; color: #cdd6f4;")
        top.addWidget(self._name, stretch=1)
        layout.addLayout(top)

        self._divider = QFrame()
        self._divider.setFrameShape(QFrame.Shape.HLine)
        self._divider.setStyleSheet("color: #45475a;")
        self._divider.hide()
        layout.addWidget(self._divider)
        meta = QHBoxLayout()
        meta.setSpacing(8)
        meta.setContentsMargins(self.retry_check.sizeHint().width() + 8, 0, 0, 0)
        meta.addWidget(self._icon)
        self._status = _ElidedLabel(FileStatus.PENDING)
        self._status.setStyleSheet(
            f"color: {_STATUS_COLORS[FileStatus.PENDING]}; font-size: 11px;"
        )
        meta.addWidget(self._status, 1)
        self._dur = QLabel("")
        self._dur.setObjectName("subtext")
        meta.addWidget(self._dur)
        layout.addLayout(meta)

        self._speaker_stage = _ElidedLabel()
        self._speaker_stage.setContentsMargins(self.retry_check.sizeHint().width() + 8, 0, 0, 0)
        self._speaker_stage.setStyleSheet("font-size: 11px; color: #b7bdd3;")
        self._speaker_stage.hide()
        layout.addWidget(self._speaker_stage)
        self._bar = QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setValue(0)
        self._bar.setFixedHeight(4)
        self._bar.setTextVisible(False)
        self._bar.setVisible(False)
        layout.addWidget(self._bar)

    def set_status(self, status: str, reason: str = "", stage: str = ""):
        color = _STATUS_COLORS.get(status, "#6c7086")
        if status != FileStatus.PROCESSING:
            self._step = ""
            self._speakers_requested = False
        recognizing = status == FileStatus.PROCESSING and self._step == "transcribe"
        self._icon.set_recognizing(recognizing)
        self._icon.setText(_STATUS_ICONS.get(status, "•"))
        self._icon.setStyleSheet(f"color: {color};")
        fallback = "Текст готов" if status == FileStatus.DONE else status
        text = {"transcribe": "Идёт распознавание", "align": "Выравнивание таймкодов",
                "load_audio": "Загрузка аудио", "diarize": "Текст готов"}.get(self._step, fallback)
        speaker = stage
        if status == FileStatus.PROCESSING and self._speakers_requested and not speaker:
            speaker = "идёт разметка спикеров" if self._step == "diarize" else "спикеры в очереди"
        self._divider.setVisible(bool(speaker))
        self._speaker_stage.setVisible(bool(speaker))
        if speaker:
            mark = {"спикеры размечены": "✓", "без разметки спикеров": "—"}.get(speaker, "◷")
            self._speaker_stage.setText(f"{mark}   {speaker[:1].upper() + speaker[1:]}")
        self._status.setText(text)
        self._status.setStyleSheet(f"color: {color}; font-size: 11px;")
        detail = " · ".join(filter(None, (text, speaker)))
        detail = f"{detail}\n{reason}" if reason else detail
        tooltip = "<qt>" + escape(detail).replace("\n", "<br>") + "</qt>"
        self.setToolTip(tooltip)
        self._icon.setToolTip(tooltip)
        self._status.setToolTip(tooltip)
        self.setAccessibleDescription(detail)
        self._status.setAccessibleDescription(reason)
        if status == FileStatus.PROCESSING:
            self._bar.setVisible(True)
        else:
            self._bar.setVisible(False)
            if status == FileStatus.PENDING:
                self._bar.setValue(0)

    def set_progress(self, frac: float):
        self._bar.setVisible(True)
        self._bar.setValue(int(max(0.0, min(1.0, frac)) * 100))

    def set_duration(self, seconds: float):
        self._dur.setText(_fmt_dur(seconds) if seconds > 0 else "")


class FileQueuePanel(QWidget):
    WITHOUT_SPEAKERS = "Без разметки спикеров"
    files_changed = Signal()
    file_selected = Signal(int)
    row_activated = Signal(int)
    selection_changed = Signal()
    checked_changed = Signal()
    priority_requested = Signal(object)
    durations_changed = Signal()
    prune_requested = Signal(bool)
    filter_changed = Signal()
    rename_requested = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self._files: list[Path] = []
        self._stage_labels: dict[Path, str] = {}
        self._reasons: dict[Path, str] = {}
        self._statuses: list[str] = []
        self._rows: list[_FileRow] = []
        self._selected_path: Path | None = None
        self._priority_candidates: set[Path] = set()
        self._without_speakers: set[Path] = set()
        self._scheduled_speakers: set[Path] = set()
        self.confirm_removal: Callable[[list[Path]], bool] | None = None
        self.rename_blocker: Callable[[Path], str] | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 0)
        layout.setSpacing(8)

        self._header = QLabel("Файлы")
        self._header.setObjectName("heading")
        self._header.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        heading = QHBoxLayout()
        heading.addWidget(self._header, stretch=1)
        self._file_count = QLabel(objectName="subtext")
        heading.addWidget(self._file_count)
        layout.addLayout(heading)

        self._filters_panel = QWidget()
        filters_layout = QVBoxLayout(self._filters_panel)
        filters_layout.setContentsMargins(0, 0, 0, 0)
        filters_layout.setSpacing(8)
        self._search = QLineEdit()
        self._search.setPlaceholderText("Найти запись по имени")
        self._search.setClearButtonEnabled(True)
        self._search.setAccessibleName("Найти запись по имени")
        filters_layout.addWidget(self._search)

        filters = QHBoxLayout()
        self._all_check = QCheckBox("Отметить все")
        self._all_check.setAccessibleName("Отметить все видимые записи")
        self._filter = QComboBox()
        self._filter.addItems(["Все записи", FileStatus.PENDING, FileStatus.PROCESSING,
                               FileStatus.DONE, FileStatus.TEXT_READY, self.WITHOUT_SPEAKERS,
                               "Спикеры в очереди", "Спикеры размечены", "Ждут памяти",
                               FileStatus.NO_SPEECH, FileStatus.ERROR, FileStatus.DEFERRED])
        self._filter.setAccessibleName("Фильтр записей очереди")
        filters.addWidget(QLabel("Показать"))
        filters.addWidget(self._filter, stretch=1)
        filters_layout.addLayout(filters)
        marks = QHBoxLayout()
        marks.addWidget(self._all_check)
        marks.addStretch()
        self._clear_marks = QToolButton()
        self._clear_marks.setText("Снять отметки")
        self._clear_marks.clicked.connect(lambda: self.set_checked_paths([]))
        marks.addWidget(self._clear_marks)
        filters_layout.addLayout(marks)
        layout.addWidget(self._filters_panel)
        self._notice_timer = QTimer(self)
        self._notice_timer.setSingleShot(True)
        self._notice_timer.timeout.connect(lambda: self._header.setText("Файлы"))

        self._queue_body = QStackedWidget()
        layout.addWidget(self._queue_body, stretch=1)

        self._drop_hint = QLabel(
            "<b>Очередь пуста</b><br>Перетащите сюда видео или аудио"
        )
        self._drop_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._drop_hint.setWordWrap(True)
        self._drop_hint.setStyleSheet(
            "border: 2px dashed #45475a; border-radius: 10px; "
            "margin: 4px; padding: 16px; background-color: #181825;"
        )
        self._queue_body.addWidget(self._drop_hint)

        self._no_matches = QWidget()
        no_matches_layout = QVBoxLayout(self._no_matches)
        no_matches_layout.addStretch()
        no_matches_hint = QLabel("Ничего не найдено")
        no_matches_layout.addWidget(no_matches_hint, alignment=Qt.AlignmentFlag.AlignHCenter)
        self._reset_filters_btn = QPushButton("Сбросить фильтры")
        self._reset_filters_btn.clicked.connect(self._reset_filters)
        no_matches_layout.addWidget(self._reset_filters_btn, alignment=Qt.AlignmentFlag.AlignHCenter)
        no_matches_layout.addStretch()
        self._queue_body.addWidget(self._no_matches)

        self._list = QListWidget()
        self._list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self._list.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self._list.currentRowChanged.connect(self._on_selection_changed)
        self._list.itemClicked.connect(lambda item: self.row_activated.emit(self._list.row(item)))
        self._list.itemSelectionChanged.connect(self._on_selection_changed)
        self._list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._list.customContextMenuRequested.connect(self._open_recording_menu)
        self._rename_shortcut = QShortcut(QKeySequence(Qt.Key.Key_F2), self._list)
        self._rename_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._rename_shortcut.activated.connect(self._request_selected_rename)
        self._queue_body.addWidget(self._list)

        # One fading overlay covers the appended rows, including a large batch.
        self._reveal = QWidget(self._list.viewport())
        self._reveal.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._reveal.setStyleSheet("background-color: #181825;")
        self._opacity = QGraphicsOpacityEffect(self._reveal)
        self._reveal.setGraphicsEffect(self._opacity)
        self._reveal.hide()
        self._append_animation = QVariantAnimation(self)
        self._append_animation.setDuration(180)
        self._append_animation.setStartValue(0.0)
        self._append_animation.setEndValue(1.0)
        self._append_animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._append_animation.valueChanged.connect(self._animate_append)
        self._append_animation.finished.connect(self._reveal.hide)
        self._follow_end = False
        self._first_new_row = 0
        self._scroll_start = 0
        scrollbar = self._list.verticalScrollBar()
        scrollbar.actionTriggered.connect(self._stop_following)
        scrollbar.sliderPressed.connect(self._stop_following)

        self._priority_btn = QPushButton("Обработать следующим")
        self._priority_btn.setToolTip("Переместить выбранный файл в начало ожидающих")
        self._priority_btn.hide()
        self._priority_btn.clicked.connect(self._request_priority)
        layout.addWidget(self._priority_btn)

        self._actions_panel = QWidget()
        btn_row = QHBoxLayout(self._actions_panel)
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(8)
        self._prune_btn = QPushButton("Убрать готовые")
        self._prune_btn.setToolTip("Убрать готовые строки из очереди. Сохранённый текст откроется при повторном добавлении файла.")
        self._prune_btn.clicked.connect(lambda: self.prune_requested.emit(False))
        btn_row.addWidget(self._prune_btn, 1)
        more = QToolButton()
        more.setText("Ещё")
        more.setAccessibleName("Другие действия с очередью")
        more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(more)
        menu.setToolTipsVisible(True)
        rename = menu.addAction("Переименовать файл…")
        rename.triggered.connect(self._request_selected_rename)
        menu.aboutToShow.connect(lambda: self._update_rename_action(rename, self._single_selected_path()))
        self._prune_marked = menu.addAction("Убрать отмеченные готовые")
        self._prune_marked.triggered.connect(lambda: self.prune_requested.emit(True))
        self._remove_btn = menu.addAction("Убрать выделенные из очереди")
        self._remove_btn.triggered.connect(self._on_remove_selected)
        self._clear_btn = menu.addAction("Очистить всю очередь")
        self._clear_btn.triggered.connect(self._on_clear)
        more.setMenu(menu)
        btn_row.addWidget(more)
        layout.addWidget(self._actions_panel)

        self._init_probe()
        self._filter.currentIndexChanged.connect(self._filter_rows)
        self._search.textChanged.connect(self._filter_rows)
        self._filter.currentIndexChanged.connect(lambda _: self.filter_changed.emit())
        self._search.textChanged.connect(lambda _: self.filter_changed.emit())
        self._all_check.clicked.connect(self._mark_visible)
        self.checked_changed.connect(self._sync_marks)
        self.files_changed.connect(self._filter_rows)
        self._filter_rows()

    def _filter_rows(self, *_):
        query = self._search.text().casefold()
        status = self._filter.currentText() if self._filter.currentIndex() > 0 else None
        for i, path in enumerate(self._files):
            if status == self.WITHOUT_SPEAKERS:
                matches = path in self._without_speakers
            elif status == "Спикеры в очереди":
                matches = path in self._scheduled_speakers or self._stage_labels.get(path) in ("спикеры в очереди", "спикеры ждут памяти")
            elif status == "Спикеры размечены":
                matches = self._stage_labels.get(path) == "спикеры размечены"
            elif status == "Ждут памяти":
                matches = self._statuses[i] == FileStatus.DEFERRED or self._stage_labels.get(path) == "спикеры ждут памяти"
            else:
                matches = not status or self._statuses[i] == status
            self._list.item(i).setHidden(query not in path.name.casefold() or not matches)
        self._sync_marks()
        self._update_visibility()

    def _clear_filter_values(self):
        with QSignalBlocker(self._search), QSignalBlocker(self._filter):
            self._search.clear()
            self._filter.setCurrentIndex(0)

    def _reset_filters(self):
        self._clear_filter_values()
        self._filter_rows()
        self.filter_changed.emit()

    def _mark_visible(self):
        visible = {p for i, p in enumerate(self._files) if not self._list.item(i).isHidden()}
        checked = set(self.checked_paths())
        self.set_checked_paths(checked - visible if visible <= checked else checked | visible)
        self._sync_marks()

    def _sync_marks(self):
        visible = [r for i, r in enumerate(self._rows) if not self._list.item(i).isHidden()]
        marked = sum(r.retry_check.isChecked() for r in visible)
        with QSignalBlocker(self._all_check):
            self._all_check.setCheckState(Qt.CheckState.Unchecked if not marked else
                Qt.CheckState.Checked if marked == len(visible) else Qt.CheckState.PartiallyChecked)
        count = len(self.checked_paths())
        self._all_check.setText(f"Отмечено {count}" if count else "Отметить все")
        self._all_check.setEnabled(bool(visible))
        self._clear_marks.setEnabled(bool(count))
        self._file_count.setText(f"Записей: {len(self._files)}")

    def visible_paths(self):
        return [p for i, p in enumerate(self._files) if not self._list.item(i).isHidden()]

    def set_speaker_candidates(self, paths: set[Path], scheduled: set[Path]):
        changed = self._without_speakers != paths or self._scheduled_speakers != scheduled
        self._without_speakers = paths
        self._scheduled_speakers = scheduled
        if changed and self._filter.currentIndex() > 0:
            self._filter_rows()

    def known_durations(self) -> dict[Path, float]:
        return {p: seconds for p, (_, seconds) in self._durations.items() if seconds > 0}

    # ----------------------------------------------------------- duration probe
    # Durations are probed with ffprobe (a subprocess), NOT QMediaPlayer. The Qt
    # multimedia ffmpeg plugin (ffmpegmediaplugin.dll) was crashing the whole app
    # with an access violation when loading some files on add; ffprobe is a plain
    # external process and cannot take the GUI down with it.
    def _init_probe(self):
        self._procs: set[QProcess] = set()
        self._probe_queue: deque[Path] = deque()
        # A None stamp marks a queued path. A zero duration with a stamp means
        # the probe is running or could not read that version of the file.
        self._durations: dict[Path, tuple[_ProbeStamp | None, float]] = {}
        self._ffprobe = self._find_ffprobe()

    @staticmethod
    def _find_ffprobe() -> str | None:
        exe = shutil.which("ffprobe")
        if exe:
            return exe
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            candidate = Path(ffmpeg).with_name("ffprobe.exe")
            if candidate.exists():
                return str(candidate)
        return None

    def _enqueue_probe(self, index: int):
        if not self._ffprobe or not (0 <= index < len(self._files)):
            return
        path = self._files[index]
        if self._durations.get(path) == (None, 0.0):
            return
        self._durations[path] = (None, 0.0)
        self._probe_queue.append(path)
        self._start_next_probe()

    def _start_next_probe(self):
        if self._procs:
            return
        while self._probe_queue:
            path = self._probe_queue.popleft()
            if self._durations.get(path) != (None, 0.0):
                continue
            stamp = _probe_stamp(path)
            if stamp is not None:
                self._durations[path] = (stamp, 0.0)
                break
            self._durations.pop(path)
        else:
            return
        proc = QProcess(self)
        proc.setProgram(self._ffprobe)
        proc.setArguments([
            "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path),
        ])
        proc.finished.connect(
            lambda code, status: self._on_probe_done(
                proc, path, stamp, code == 0 and status == QProcess.ExitStatus.NormalExit,
            )
        )
        proc.errorOccurred.connect(
            lambda error: self._on_probe_done(proc, path, stamp, False)
            if error == QProcess.ProcessError.FailedToStart else None
        )
        self._procs.add(proc)
        QTimer.singleShot(_PROBE_TIMEOUT_MS, proc, proc.kill)
        proc.start()

    def _on_probe_done(self, proc: QProcess, path: Path, stamp: _ProbeStamp, success: bool):
        if proc not in self._procs:
            return
        out = bytes(proc.readAllStandardOutput()).decode("utf-8", "ignore").strip()
        try:
            seconds = float(out) if out else 0.0
        except ValueError:
            seconds = 0.0
        if not success or not math.isfinite(seconds) or seconds <= 0:
            seconds = 0.0
            err = bytes(proc.readAllStandardError()).decode("utf-8", "ignore").strip()
            logger.warning("ffprobe не дал длительность для %s: %s",
                           path.name, err or "(нет корректного результата)")
        if path in self._files:
            index = self._files.index(path)
            current_stamp = _probe_stamp(path)
            if current_stamp == stamp:
                self._durations[path] = (stamp, seconds)
                self._rows[index].set_duration(seconds)
                self.durations_changed.emit()
            elif current_stamp is not None:
                self._enqueue_probe(index)
        self._procs.discard(proc)
        proc.deleteLater()
        self._start_next_probe()

    def duration_probes_running(self) -> bool:
        return bool(self._procs or self._probe_queue)

    def duration_stats(self, indices: list[int]) -> tuple[float, int]:
        """Return the largest known duration and the number of unknown queue entries."""
        longest = 0.0
        unknown = 0
        for index in indices:
            if not 0 <= index < len(self._files):
                unknown += 1
                continue
            path = self._files[index]
            cached = self._durations.get(path)
            if cached is not None and cached[0] is None:
                unknown += 1
                continue
            stamp = _probe_stamp(path)
            if cached is None or stamp != cached[0]:
                if cached is not None:
                    self._durations.pop(path)
                    self._rows[index].set_duration(0)
                if stamp is not None:
                    self._enqueue_probe(index)
                unknown += 1
            elif cached[1] <= 0:
                unknown += 1
            else:
                longest = max(longest, cached[1])
        return longest, unknown

    # ----------------------------------------------------------------- helpers
    def _single_selected_path(self) -> Path | None:
        paths = [self._files[self._list.row(item)] for item in self._list.selectedItems() if not item.isHidden()]
        return paths[0] if len(paths) == 1 else None

    def _request_selected_rename(self):
        path = self._single_selected_path()
        if path is not None:
            self.rename_requested.emit(path)

    def _update_rename_action(self, action, path: Path | None):
        reason = "Выберите одну запись"
        if path is not None:
            reason = self.rename_blocker(path) if self.rename_blocker else ""
        action.setEnabled(not reason)
        action.setToolTip(reason or "Переименовать исходный файл на диске (F2)")

    def _open_recording_menu(self, point):
        item = self._list.itemAt(point)
        if item is None:
            return
        path = self._files[self._list.row(item)]
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        rename = menu.addAction("Переименовать файл…")
        self._update_rename_action(rename, path)
        rename.triggered.connect(lambda: self.rename_requested.emit(path))
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(self._list.viewport().mapToGlobal(point))

    def _on_selection_changed(self):
        # Qt can assign a current row on focus alone, before the user selects it.
        item = self._list.currentItem()
        if item is not None and item.isSelected():
            index = self._list.row(item)
            path = self._files[index]
            if self._selected_path != path:
                self._selected_path = path
                self.file_selected.emit(index)
        self._update_priority_button()
        self.selection_changed.emit()

    def set_priority_candidates(self, paths: list[Path]):
        """Receive the scheduler's waiting paths, in their current processing order."""
        self._priority_candidates = set(paths[1:])  # The first file is already next.
        self._update_priority_button()

    def _priority_target(self) -> Path | None:
        if not self._priority_candidates:
            return None
        selected = self._list.selectedItems()
        if len(selected) == 1:
            index = self._list.row(selected[0])
            path = self._files[index]
            if self._statuses[index] == FileStatus.PENDING and path in self._priority_candidates:
                return path
        return None

    def _update_priority_button(self):
        self._priority_btn.setVisible(self._priority_target() is not None)

    def _request_priority(self):
        path = self._priority_target()
        if path is not None:
            self.priority_requested.emit(path)

    def move_before(self, path: Path, before_path: Path) -> bool:
        """Apply a confirmed priority change without reopening the current file."""
        try:
            source = self._files.index(path)
            before = self._files.index(before_path)
        except ValueError:
            return False
        destination = before - 1 if source < before else before
        if source == destination or self._statuses[source] != FileStatus.PENDING:
            return False

        # A model move keeps the persistent indexes, selection and live row widgets.
        root = QModelIndex()
        with QSignalBlocker(self._list):
            if not self._list.model().moveRow(root, source, root, before):
                return False
            for entries in (self._files, self._statuses, self._rows):
                entries.insert(destination, entries.pop(source))
        self._append_animation.stop()
        self._reveal.hide()
        self._priority_candidates.discard(path)
        self._update_priority_button()
        if self.selected_path == path:
            self._list.scrollToItem(self._list.item(destination))
        self.files_changed.emit()
        return True

    def _update_visibility(self):
        has_files = bool(self._files)
        self._filters_panel.setVisible(has_files)
        self._actions_panel.setVisible(has_files)
        if not has_files:
            self._clear_filter_values()
            self._queue_body.setCurrentWidget(self._drop_hint)
        elif self.visible_paths():
            self._queue_body.setCurrentWidget(self._list)
        else:
            self._queue_body.setCurrentWidget(self._no_matches)

    @property
    def files(self) -> list[Path]:
        return list(self._files)

    @property
    def selected_path(self) -> Path | None:
        return self._selected_path

    def selected_paths(self) -> list[Path]:
        rows = sorted(self._list.row(item) for item in self._list.selectedItems())
        return [self._files[row] for row in rows]

    def checked_paths(self) -> list[Path]:
        return [path for path, row in zip(self._files, self._rows) if row.retry_check.isChecked()]

    def set_checked_paths(self, paths: list[Path]):
        checked = set(paths)
        changed = False
        for path, row in zip(self._files, self._rows):
            state = path in checked
            if row.retry_check.isChecked() == state:
                continue
            with QSignalBlocker(row.retry_check):
                row.retry_check.setChecked(state)
            changed = True
        if changed:
            self.checked_changed.emit()

    def select_file(self, index: int):
        if 0 <= index < len(self._files):
            with QSignalBlocker(self._list):
                self._list.setCurrentRow(index)
            self._selected_path = self._files[index]
            self.file_selected.emit(index)
            self._update_priority_button()
            self.selection_changed.emit()

    def set_status(self, index: int, status: str, *, reason: str = ""):
        if 0 <= index < len(self._statuses):
            self._update_status(index, status, reason)
            self._update_priority_button()
            if self._filter.currentIndex() > 0:
                self._filter_rows()

    def _update_status(self, index: int, status: str, reason: str = ""):
        self._statuses[index] = status
        path = self._files[index]
        self._reasons[path] = reason
        self._render_status(index)

    def set_stage_label(self, index: int, text: str):
        path = self._files[index]
        if text == self._stage_labels.get(path, ""):
            return
        if text:
            self._stage_labels[path] = text
        else:
            self._stage_labels.pop(path, None)
        self._render_status(index)
        if self._filter.currentText() in ("Спикеры в очереди", "Спикеры размечены", "Ждут памяти"):
            self._filter_rows()

    def set_processing_step(self, index, step, speakers_requested):
        if 0 <= index < len(self._rows):
            row = self._rows[index]
            row._step = step
            row._speakers_requested = speakers_requested
            self._render_status(index)

    def _render_status(self, index: int):
        path = self._files[index]
        row = self._rows[index]
        row.set_status(self._statuses[index], self._reasons.get(path, ""), self._stage_labels.get(path, ""))
        item = self._list.item(index)
        hint = item.sizeHint()
        height = 84 if not row._speaker_stage.isHidden() else 58
        if hint.height() != height:
            hint.setHeight(height)
            item.setSizeHint(hint)
        item.setToolTip(row.toolTip())
        item.setData(Qt.ItemDataRole.AccessibleDescriptionRole, row.accessibleDescription())

    def set_progress(self, index: int, frac: float):
        if 0 <= index < len(self._rows):
            self._rows[index].set_progress(frac)

    @property
    def statuses(self) -> list[str]:
        return list(self._statuses)

    def pending_indices(self) -> list[int]:
        return [i for i, s in enumerate(self._statuses)
                if s == FileStatus.PENDING]

    def failed_indices(self) -> list[int]:
        return [i for i, s in enumerate(self._statuses)
                if s == FileStatus.ERROR]

    def retry_indices(self) -> list[int]:
        return [i for i, status in enumerate(self._statuses)
                if status in (FileStatus.ERROR, FileStatus.DEFERRED)]

    def reset_to_pending(self, indices: list[int]):
        for i in indices:
            if 0 <= i < len(self._statuses):
                self._update_status(i, FileStatus.PENDING)
        self._update_priority_button()

    def set_enabled(self, enabled: bool):
        # While a run is in progress we still allow *adding* files (they simply
        # queue up and are picked up after the current pass), but disable
        # removing/clearing to avoid shifting indices the worker is using.
        self._remove_btn.setEnabled(enabled)
        self._clear_btn.setEnabled(enabled)

    # --------------------------------------------------------------- drag/drop
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.add_drop_urls(event.mimeData().urls())
        event.acceptProposedAction()

    def add_drop_urls(self, urls: list[QUrl]) -> bool:
        """Add dropped local media from the queue or window and report whether it grew."""
        initial_count = len(self._files)
        paths = []
        for url in urls:
            if not url.isLocalFile():
                continue
            p = Path(url.toLocalFile())
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                paths.append(p)
            elif p.is_dir():
                try:
                    paths.extend(sorted(
                        (child for child in p.iterdir()
                         if child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS),
                        key=lambda child: child.name.casefold(),
                    ))
                except OSError as exc:
                    logger.warning("Не удалось прочитать папку %s: %s", p, exc)
        self.add_paths(paths)
        return len(self._files) > initial_count

    def _on_add_files(self):
        exts = " ".join(f"*{e}" for e in sorted(SUPPORTED_EXTENSIONS))
        files, _ = QFileDialog.getOpenFileNames(
            self, "Выберите аудио/видео файлы", "",
            f"Медиа файлы ({exts});;Все файлы (*)",
        )
        self.add_paths([Path(f) for f in files])

    def _on_remove_selected(self):
        self._remove(sorted(self._list.row(item) for item in self._list.selectedItems()))

    def _on_clear(self):
        self._remove(list(range(len(self._files))))

    def _remove(self, indices: list[int]):
        if not indices:
            return
        removed = [self._files[i] for i in indices]
        if self.confirm_removal is not None and not self.confirm_removal(removed):
            return
        removed_paths = set(removed)
        checked_removed = any(self._rows[i].retry_check.isChecked() for i in indices)
        if self._selected_path in removed_paths:
            self._selected_path = None
        current_removed = self._list.currentRow() in indices
        self._append_animation.stop()
        self._reveal.hide()
        self._notice_timer.stop()
        self._header.setText("Файлы")
        with QSignalBlocker(self._list):
            if len(indices) == len(self._files):
                self._list.clear()
                self._files.clear()
                self._statuses.clear()
                self._rows.clear()
            else:
                for i in reversed(indices):
                    self._files.pop(i)
                    self._statuses.pop(i)
                    self._rows.pop(i)
                    self._list.takeItem(i)
                if current_removed:
                    self._list.setCurrentRow(-1)
        self._probe_queue = deque(p for p in self._probe_queue if p not in removed_paths)
        for path in removed_paths:
            self._durations.pop(path, None)
            self._stage_labels.pop(path, None)
            self._reasons.pop(path, None)
        self._priority_candidates.difference_update(removed_paths)
        self._update_priority_button()
        self.files_changed.emit()
        if checked_removed:
            self.checked_changed.emit()

    def _stop_following(self):
        self._follow_end = False

    def replace_missing_path(self, index: int, new: Path):
        """Retain this row's position, mark and focus when its file is located."""
        old = self._files[index]
        self._stage_labels.pop(old, None)
        self._reasons.pop(old, None)
        self._files[index] = new
        if self._selected_path == old:
            self._selected_path = new
        self._durations.pop(old, None)
        row = self._rows[index]
        row._name.setText(new.name)
        row.retry_check.setAccessibleName(f"Отметить запись: {new.name}")
        row.set_duration(0)
        self._list.item(index).setData(Qt.ItemDataRole.AccessibleTextRole, new.name)
        self._update_status(index, FileStatus.PENDING)
        self._enqueue_probe(index)
        self.files_changed.emit()

    def replace_renamed_path(self, index: int, new: Path):
        """Keep the existing row and its status after a disk rename."""
        old = self._files[index]
        self._files[index] = new
        if self._selected_path == old:
            self._selected_path = new
        for data in (self._stage_labels, self._reasons):
            if old in data:
                data[new] = data.pop(old)
        for paths in (self._priority_candidates, self._without_speakers, self._scheduled_speakers):
            if old in paths:
                paths.remove(old)
                paths.add(new)
        self._probe_queue = deque(path for path in self._probe_queue if path != old)
        old_stamp, seconds = self._durations.pop(old, (None, 0.0))
        new_stamp = _probe_stamp(new)
        row = self._rows[index]
        row._name.setText(new.name)
        row.retry_check.setAccessibleName(f"Отметить запись: {new.name}")
        self._list.item(index).setData(Qt.ItemDataRole.AccessibleTextRole, new.name)
        if old_stamp and new_stamp and old_stamp[:4] == new_stamp[:4] and seconds > 0:
            self._durations[new] = (new_stamp, seconds)
        else:
            row.set_duration(0)
            self._enqueue_probe(index)
        self._filter_rows()
        self._update_priority_button()

    def _animate_append(self, progress: float):
        scrollbar = self._list.verticalScrollBar()
        if self._follow_end:
            distance = scrollbar.maximum() - self._scroll_start
            scrollbar.setValue(self._scroll_start + round(distance * progress))
        viewport = self._list.viewport()
        first = self._list.item(self._first_new_row)
        if first is None:
            return
        top = max(0, self._list.visualItemRect(first).top())
        self._reveal.setGeometry(0, top, viewport.width(), max(0, viewport.height() - top))
        self._opacity.setOpacity(1.0 - progress)

    def add_paths(self, paths: list[Path], *, animate: bool = True):
        """Append new files, or restore a saved queue (including offline paths) silently."""
        scrollbar = self._list.verticalScrollBar()
        following = scrollbar.value() >= scrollbar.maximum() - 2
        if self._append_animation.state() == QVariantAnimation.State.Running:
            following = following or self._follow_end
        first_new = len(self._files)
        scroll_start = scrollbar.value()
        existing = set(self._files)
        for p in paths:
            p = p.resolve()
            if p in existing:
                continue
            if animate and p.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            try:
                info = p.stat()
            except OSError:
                if animate:
                    continue
                size_mb = -1
            else:
                if animate and not stat.S_ISREG(info.st_mode):
                    continue
                size_mb = info.st_size / 1e6
            logger.info("Очередь: добавлен файл %s (%.1f МБ, %s)",
                        p.name, size_mb, p.suffix.lower())
            self._files.append(p)
            self._statuses.append(FileStatus.PENDING)
            index = len(self._files) - 1

            row = _FileRow(p.name)
            row.retry_check.toggled.connect(self.checked_changed)
            self._rows.append(row)

            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.AccessibleTextRole, p.name)
            # Fixed, comfortable height: two text lines + room for the inline
            # progress bar, so names are readable and rows never collapse.
            hint = row.sizeHint()
            hint.setHeight(58)
            item.setSizeHint(hint)
            self._list.addItem(item)
            self._list.setItemWidget(item, row)
            self._update_status(index, FileStatus.PENDING)

            existing.add(p)
            self._enqueue_probe(index)
        added = len(self._files) - first_new
        if not added:
            return
        self._update_visibility()
        if animate:
            self._append_animation.stop()
            self._notice_timer.stop()
            self._header.setText("Файлы")
            self._follow_end = following
            self._scroll_start = scroll_start
            self._first_new_row = first_new
            self._list.doItemsLayout()
            scrollbar.setValue(scroll_start)
            if following:
                self._reveal.show()
                self._reveal.raise_()
                self._animate_append(0.0)
                self._append_animation.start()
            else:
                self._reveal.hide()
                self._header.setText(f"Файлы · Добавлено: {added}")
                self._notice_timer.start(2200)
        self.files_changed.emit()
