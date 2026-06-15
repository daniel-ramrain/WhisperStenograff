"""File queue panel with drag-and-drop, per-file progress and duration."""

from __future__ import annotations

from pathlib import Path

import logging
import shutil

from PySide6.QtCore import Signal, Qt, QProcess
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QWidget, QPushButton,
    QListWidget, QListWidgetItem, QFileDialog, QLabel, QProgressBar,
)

from transcribe import SUPPORTED_EXTENSIONS

logger = logging.getLogger(__name__)


class FileStatus:
    PENDING = "В очереди"
    PROCESSING = "Обработка..."
    DONE = "Готово"
    ERROR = "Ошибка"


_STATUS_ICONS = {
    FileStatus.PENDING: "•",
    FileStatus.PROCESSING: "▶",
    FileStatus.DONE: "✓",
    FileStatus.ERROR: "✗",
}
_STATUS_COLORS = {
    FileStatus.PENDING: "#6c7086",
    FileStatus.PROCESSING: "#89b4fa",
    FileStatus.DONE: "#a6e3a1",
    FileStatus.ERROR: "#f38ba8",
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


class _FileRow(QWidget):
    """Card-style row: status icon + file name, then status text + duration,
    with an inline progress bar while the file is being processed."""

    def __init__(self, name: str, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 7, 8, 7)
        layout.setSpacing(4)

        top = QHBoxLayout()
        top.setSpacing(8)
        self._icon = QLabel(_STATUS_ICONS[FileStatus.PENDING])
        self._icon.setFixedWidth(16)
        self._icon.setStyleSheet(f"color: {_STATUS_COLORS[FileStatus.PENDING]};")
        top.addWidget(self._icon)

        self._name = _ElidedLabel(name)
        self._name.setStyleSheet("font-size: 13px; font-weight: 600; color: #cdd6f4;")
        top.addWidget(self._name, stretch=1)
        layout.addLayout(top)

        meta = QHBoxLayout()
        meta.setSpacing(8)
        meta.setContentsMargins(24, 0, 0, 0)
        self._status = QLabel(FileStatus.PENDING)
        self._status.setStyleSheet(
            f"color: {_STATUS_COLORS[FileStatus.PENDING]}; font-size: 11px;"
        )
        meta.addWidget(self._status)
        meta.addStretch()
        self._dur = QLabel("")
        self._dur.setObjectName("subtext")
        meta.addWidget(self._dur)
        layout.addLayout(meta)

        self._bar = QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setValue(0)
        self._bar.setFixedHeight(4)
        self._bar.setTextVisible(False)
        self._bar.setVisible(False)
        layout.addWidget(self._bar)

    def set_status(self, status: str):
        color = _STATUS_COLORS.get(status, "#6c7086")
        self._icon.setText(_STATUS_ICONS.get(status, "•"))
        self._icon.setStyleSheet(f"color: {color};")
        self._status.setText(status)
        self._status.setStyleSheet(f"color: {color}; font-size: 11px;")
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
        if seconds > 0:
            self._dur.setText(_fmt_dur(seconds))


class FileQueuePanel(QWidget):
    files_changed = Signal()
    file_selected = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self._files: list[Path] = []
        self._statuses: list[str] = []
        self._rows: list[_FileRow] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 0)
        layout.setSpacing(8)

        header = QLabel("Файлы")
        header.setObjectName("heading")
        header.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        layout.addWidget(header)

        self._drop_hint = QLabel(
            '<div style="text-align: center; padding: 24px; color: #6c7086;">'
            '<span style="font-size: 28px;">📂</span><br><br>'
            '<b>Перетащите сюда</b><br>'
            'видео или аудио файлы<br>'
            '<span style="font-size: 11px; color: #585b70;">'
            'MP4, MP3, WAV, MKV, AVI, FLAC, OGG...</span>'
            '</div>'
        )
        self._drop_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._drop_hint.setStyleSheet(
            "border: 2px dashed #45475a; border-radius: 10px; "
            "margin: 4px; padding: 16px; background-color: #181825;"
        )
        layout.addWidget(self._drop_hint)

        self._list = QListWidget()
        self._list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self._list.setVisible(False)
        self._list.currentRowChanged.connect(self._on_row_changed)
        layout.addWidget(self._list, stretch=1)

        # Primary action gets its own full-width row so its label is never
        # clipped; secondary actions share the row below.
        self._add_btn = QPushButton("Добавить файлы")
        self._add_btn.clicked.connect(self._on_add_files)
        layout.addWidget(self._add_btn)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self._remove_btn = QPushButton("Удалить")
        self._remove_btn.clicked.connect(self._on_remove_selected)
        btn_row.addWidget(self._remove_btn)

        self._clear_btn = QPushButton("Очистить")
        self._clear_btn.clicked.connect(self._on_clear)
        btn_row.addWidget(self._clear_btn)
        layout.addLayout(btn_row)

        self._init_probe()

    # ----------------------------------------------------------- duration probe
    # Durations are probed with ffprobe (a subprocess), NOT QMediaPlayer. The Qt
    # multimedia ffmpeg plugin (ffmpegmediaplugin.dll) was crashing the whole app
    # with an access violation when loading some files on add; ffprobe is a plain
    # external process and cannot take the GUI down with it.
    def _init_probe(self):
        self._procs: set[QProcess] = set()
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
        proc = QProcess(self)
        proc.setProgram(self._ffprobe)
        proc.setArguments([
            "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path),
        ])
        proc.finished.connect(
            lambda _code, _status, p=proc, fp=path: self._on_probe_done(p, fp)
        )
        self._procs.add(proc)
        proc.start()

    def _on_probe_done(self, proc: QProcess, path: Path):
        out = bytes(proc.readAllStandardOutput()).decode("utf-8", "ignore").strip()
        try:
            seconds = float(out) if out else 0.0
        except ValueError:
            seconds = 0.0
        if seconds <= 0:
            err = bytes(proc.readAllStandardError()).decode("utf-8", "ignore").strip()
            logger.warning("ffprobe не дал длительность для %s: %s",
                           path.name, err or "(пустой вывод)")
        self._procs.discard(proc)
        proc.deleteLater()
        if seconds <= 0:
            return
        # Match by path: the row index may have shifted if files were removed.
        for i, f in enumerate(self._files):
            if f == path:
                self._rows[i].set_duration(seconds)
                break

    # ----------------------------------------------------------------- helpers
    def _on_row_changed(self, row: int):
        if 0 <= row < len(self._files):
            self.file_selected.emit(row)

    def _update_visibility(self):
        has_files = len(self._files) > 0
        self._drop_hint.setVisible(not has_files)
        self._list.setVisible(has_files)

    @property
    def files(self) -> list[Path]:
        return list(self._files)

    def set_status(self, index: int, status: str):
        if 0 <= index < len(self._statuses):
            self._statuses[index] = status
            self._rows[index].set_status(status)

    def set_progress(self, index: int, frac: float):
        if 0 <= index < len(self._rows):
            self._rows[index].set_progress(frac)

    def set_all_pending(self):
        for i in range(len(self._statuses)):
            self._statuses[i] = FileStatus.PENDING
            self._rows[i].set_status(FileStatus.PENDING)

    @property
    def statuses(self) -> list[str]:
        return list(self._statuses)

    def pending_indices(self) -> list[int]:
        return [i for i, s in enumerate(self._statuses)
                if s == FileStatus.PENDING]

    def failed_indices(self) -> list[int]:
        return [i for i, s in enumerate(self._statuses)
                if s == FileStatus.ERROR]

    def reset_to_pending(self, indices: list[int]):
        for i in indices:
            if 0 <= i < len(self._statuses):
                self._statuses[i] = FileStatus.PENDING
                self._rows[i].set_status(FileStatus.PENDING)

    def set_enabled(self, enabled: bool):
        # While a run is in progress we still allow *adding* files (they simply
        # queue up and are picked up after the current pass), but disable
        # removing/clearing to avoid shifting indices the worker is using.
        self._add_btn.setEnabled(True)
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
        paths = []
        for url in event.mimeData().urls():
            p = Path(url.toLocalFile())
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                paths.append(p)
            elif p.is_dir():
                for ext in SUPPORTED_EXTENSIONS:
                    paths.extend(p.glob(f"*{ext}"))
        self._add_paths(paths)
        event.acceptProposedAction()

    def _on_add_files(self):
        exts = " ".join(f"*{e}" for e in sorted(SUPPORTED_EXTENSIONS))
        files, _ = QFileDialog.getOpenFileNames(
            self, "Выберите аудио/видео файлы", "",
            f"Медиа файлы ({exts});;Все файлы (*)",
        )
        self._add_paths([Path(f) for f in files])

    def _on_remove_selected(self):
        indices = sorted(
            {self._list.row(item) for item in self._list.selectedItems()},
            reverse=True,
        )
        for i in indices:
            self._files.pop(i)
            self._statuses.pop(i)
            self._rows.pop(i)
            self._list.takeItem(i)
        self._update_visibility()
        self.files_changed.emit()

    def _on_clear(self):
        self._files.clear()
        self._statuses.clear()
        self._rows.clear()
        self._list.clear()
        self._update_visibility()
        self.files_changed.emit()

    def _add_paths(self, paths: list[Path]):
        existing = {f.resolve() for f in self._files}
        for p in paths:
            if p.resolve() in existing:
                continue
            try:
                size_mb = p.stat().st_size / 1e6
            except OSError:
                size_mb = -1
            logger.info("Очередь: добавлен файл %s (%.1f МБ, %s)",
                        p.name, size_mb, p.suffix.lower())
            self._files.append(p)
            self._statuses.append(FileStatus.PENDING)
            index = len(self._files) - 1

            row = _FileRow(p.name)
            row.set_status(FileStatus.PENDING)
            row.set_duration(0)
            self._rows.append(row)

            item = QListWidgetItem()
            # Fixed, comfortable height: two text lines + room for the inline
            # progress bar, so names are readable and rows never collapse.
            hint = row.sizeHint()
            hint.setHeight(58)
            item.setSizeHint(hint)
            self._list.addItem(item)
            self._list.setItemWidget(item, row)

            existing.add(p.resolve())
            self._enqueue_probe(index)
        self._update_visibility()
        self.files_changed.emit()
