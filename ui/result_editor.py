"""Result viewer/editor: editable table, search, speaker chips, click-to-seek."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QBrush
from PySide6.QtWidgets import (
    QComboBox, QVBoxLayout, QHBoxLayout, QWidget, QTableWidget, QTableWidgetItem,
    QAbstractItemDelegate, QAbstractItemView, QHeaderView, QLabel, QLineEdit,
    QPushButton, QInputDialog, QStackedWidget, QMenu, QSizePolicy,
)

from transcribe import TranscribeResult

# Distinct, readable speaker colors (dark text sits on top of these).
_SPEAKER_COLORS = [
    "#89b4fa", "#a6e3a1", "#f9e2af", "#f38ba8",
    "#cba6f7", "#fab387", "#89dceb", "#f5c2e7",
    "#94e2d5", "#eba0ac",
]
_HIGHLIGHT = QColor("#313244")
_EMPTY_HINT = (
    '<div style="text-align:center; color:#6c7086;">'
    '<span style="font-size:34px;">📝</span><br><br>'
    '<b style="font-size:15px;">Здесь появится транскрипт</b><br>'
    '<span style="font-size:12px;">Добавьте записи и нажмите «Транскрибировать».<br>'
    'Готовый текст можно редактировать, искать и слушать по фрагментам.</span></div>'
)


def _ts_short(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


class ResultEditor(QWidget):
    """Editable transcript with audio scrubbing and speaker management."""

    seek_requested = Signal(float)
    edited = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._result: TranscribeResult | None = None
        self._speaker_colors: dict[str, str] = {}
        self._highlight_row: int = -1
        self._source_path: Path | None = None
        self._dirty = False
        self._preview = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self._header = QLabel("Транскрипт")
        self._header.setTextFormat(Qt.TextFormat.PlainText)
        self._header.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._header.setObjectName("heading")
        layout.addWidget(self._header)

        self._stack = QStackedWidget()
        layout.addWidget(self._stack, stretch=1)

        # --- Empty state ---
        empty = QWidget()
        empty_layout = QVBoxLayout(empty)
        empty_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_hint = QLabel()
        self._empty_hint.setTextFormat(Qt.TextFormat.PlainText)
        self._empty_hint.setWordWrap(True)
        self._empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.addWidget(self._empty_hint)
        self._stack.addWidget(empty)

        # --- Content state ---
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(4)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)
        self._search = QLineEdit()
        self._search.setObjectName("searchBox")
        self._search.setPlaceholderText("Поиск по тексту или спикеру...")
        self._search.setClearButtonEnabled(True)
        self._search.textChanged.connect(self._apply_filter)
        toolbar.addWidget(self._search, stretch=1)
        content_layout.addLayout(toolbar)

        self._speaker_filter = QComboBox()
        self._speaker_filter.setAccessibleName("Фильтр по спикеру")
        self._speaker_filter.setMaximumWidth(185)
        self._speaker_filter.setMinimumContentsLength(10)
        self._speaker_filter.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self._speaker_filter.currentIndexChanged.connect(lambda _: self._apply_filter(self._search.text()))
        toolbar.addWidget(self._speaker_filter)
        self._all_speakers = QPushButton("Имена…")
        self._all_speakers.setToolTip("Выберите спикера для переименования")
        self._speaker_menu = QMenu(self._all_speakers)
        self._all_speakers.setMenu(self._speaker_menu)
        self._all_speakers.hide()
        toolbar.addWidget(self._all_speakers)

        self._table = QTableWidget()
        self._table.setStyleSheet("""
            QTableWidget::item { padding: 3px 6px; }
            QHeaderView::section { padding: 4px; }
        """)
        self._table.setColumnCount(3)
        self._table.setHorizontalHeaderLabels(["Время", "Спикер", "Текст"])
        self._table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self._table.verticalHeader().setVisible(False)
        self._table.setWordWrap(True)
        self._table.cellClicked.connect(self._on_cell_clicked)
        self._table.itemChanged.connect(self._on_item_changed)
        content_layout.addWidget(self._table)

        self._stack.addWidget(content)
        self.clear()

    # ------------------------------------------------------------------ load
    def load_result(self, result: TranscribeResult, *, source_path: Path | None = None,
                    dirty: bool = False, cell: tuple[int, int] | None = None):
        if self._table.state() == QAbstractItemView.State.EditingState:
            if self._source_path == source_path:
                # A background update must never replace uncommitted typing.
                return
            self.flush_edit()
        if source_path != self._source_path:
            self._search.clear()
            self._speaker_filter.setCurrentIndex(0)
        self._source_path = source_path
        self._dirty = dirty
        # Ignore item changes while populating the widget. Own the list so a
        # user's edits never mutate the original recognition result.
        self._result = None
        segments = result.segments
        self._assign_colors(dict.fromkeys(seg.speaker for seg in segments))
        self._rebuild_speaker_options()

        self._table.setRowCount(len(segments))
        for row, seg in enumerate(segments):
            time_item = QTableWidgetItem(f"{_ts_short(seg.start)} - {_ts_short(seg.end)}")
            time_item.setFlags(time_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            time_item.setForeground(QBrush(QColor("#89dceb")))
            time_item.setToolTip("Нажмите, чтобы прослушать фрагмент")
            self._table.setItem(row, 0, time_item)

            speaker_item = QTableWidgetItem("—" if seg.speaker in ("UNKNOWN", "") else seg.speaker)
            self._color_speaker_item(speaker_item, seg.speaker)
            self._table.setItem(row, 1, speaker_item)

            self._table.setItem(row, 2, QTableWidgetItem(seg.text))

        self._table.setCurrentItem(None)
        self._table.resizeRowsToContents()
        self._highlight_row = -1
        self._result = replace(result, segments=list(segments))
        self._update_header()
        if not segments:
            self._empty_hint.setTextFormat(Qt.TextFormat.PlainText)
            self._empty_hint.setText("Можно прослушать запись для проверки.")
        self._stack.setCurrentIndex(1 if segments else 0)
        self._apply_filter(self._search.text())
        if cell is not None:
            row, column = cell
            if 0 <= row < len(segments) and 0 <= column < self._table.columnCount():
                self._table.setCurrentCell(row, column)

    def set_preview(self, enabled: bool):
        if not hasattr(self, "_normal_edit_triggers"):
            self._normal_edit_triggers = self._table.editTriggers()
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers
                                    if enabled else self._normal_edit_triggers)
        self._preview = enabled
        self._fit_speaker_controls()
        self._table.setColumnHidden(1, enabled)

    def clear(self):
        self.set_file_status("", "")

    def set_file_status(self, filename: str, status: str):
        self.flush_edit()
        self._result = None
        self._source_path = None
        self._dirty = False
        self._table.setRowCount(0)
        self._header.setText(filename or "Транскрипт")
        self._header.setToolTip(self._header.text())
        self._empty_hint.setTextFormat(Qt.TextFormat.PlainText if status else Qt.TextFormat.RichText)
        self._empty_hint.setText(status or _EMPTY_HINT)
        self._speaker_colors.clear()
        with QSignalBlocker(self._speaker_filter):
            self._speaker_filter.clear()
        self._speaker_menu.clear()
        self._highlight_row = -1
        self._search.clear()
        self._stack.setCurrentIndex(0)

    def set_dirty(self, dirty: bool):
        self._dirty = dirty
        self._update_header()

    def rename_source(self, path: Path):
        self._source_path = path
        self.set_dirty(False)

    def _update_header(self):
        if self._result is None:
            return
        speakers = f"Спикеров: {len(self._speaker_colors)}" if self._speaker_colors else "Спикеры не размечены"
        details = "Речь не обнаружена" if self._result.no_speech else f"Реплик: {len(self._result.segments)} · {speakers}"
        title = self._source_path.name if self._source_path else "Транскрипт"
        self._header.setText(" · ".join(part for part in (
            title, details, "Есть правки" if self._dirty else "",
        ) if part))
        self._header.setToolTip(self._header.text())

    def current_cell(self) -> tuple[int, int] | None:
        index = self._table.currentIndex()
        return (index.row(), index.column()) if index.isValid() else None

    def flush_edit(self):
        """Commit even when navigation happens before Enter or focus-out."""
        if self._table.state() == QAbstractItemView.State.EditingState:
            editor = self._table.indexWidget(self._table.currentIndex())
            if editor is not None:
                self._table.commitData(editor)
                self._table.closeEditor(editor, QAbstractItemDelegate.EndEditHint.NoHint)

    def get_edited_result(self) -> TranscribeResult | None:
        if self._result is None:
            return None
        return replace(self._result, segments=list(self._result.segments))

    def _on_item_changed(self, item: QTableWidgetItem):
        if self._result is None or item.column() not in (1, 2):
            return
        row = item.row()
        segment = self._result.segments[row]
        value = item.text()
        if item.column() == 1:
            if value in ("—", ""):
                value = "UNKNOWN"
            if value == segment.speaker:
                return
            self._result.segments[row] = replace(segment, speaker=value)
            self._refresh_speakers()
        else:
            if value == segment.text:
                return
            self._result.segments[row] = replace(segment, text=value)
        self.set_dirty(True)
        self.edited.emit()

    def as_plain_text(self) -> str:
        self.flush_edit()
        lines = []
        for row in range(self._table.rowCount()):
            t = self._table.item(row, 0).text()
            sp = self._table.item(row, 1).text()
            txt = self._table.item(row, 2).text()
            lines.append(f"[{t}] {txt}" if sp in ("—", "", "UNKNOWN") else f"[{t}] {sp}: {txt}")
        return "\n".join(lines)

    # ------------------------------------------------------------ playback
    def _on_cell_clicked(self, row: int, column: int):
        if column == 0 and self._result and 0 <= row < len(self._result.segments):
            self.seek_requested.emit(self._result.segments[row].start)

    def highlight_at(self, seconds: float):
        if not self._result or self._table.state() == QAbstractItemView.State.EditingState:
            return
        target = -1
        for row, seg in enumerate(self._result.segments):
            if seg.start <= seconds < seg.end:
                target = row
                break
        if target == self._highlight_row:
            return
        self._set_row_highlight(self._highlight_row, False)
        self._set_row_highlight(target, True)
        self._highlight_row = target
        if target >= 0:
            self._table.scrollToItem(
                self._table.item(target, 2),
                QTableWidget.ScrollHint.PositionAtCenter,
            )

    def _set_row_highlight(self, row: int, on: bool):
        if row < 0 or row >= self._table.rowCount():
            return
        for col in (0, 2):
            item = self._table.item(row, col)
            if item:
                item.setBackground(QBrush(_HIGHLIGHT) if on else QBrush(QColor(Qt.GlobalColor.transparent)))

    # ------------------------------------------------------------- search
    def _apply_filter(self, text: str):
        needle = text.strip().lower()
        speaker = self._speaker_filter.currentData()
        for row in range(self._table.rowCount()):
            sp = self._table.item(row, 1).text()
            txt = self._table.item(row, 2).text().lower()
            matches = not speaker or speaker == sp
            self._table.setRowHidden(row, not matches or (needle not in sp.lower() and needle not in txt))

    # ------------------------------------------------------------- speakers
    def _assign_colors(self, speakers: Iterable[str]):
        self._speaker_colors.clear()
        for i, sp in enumerate(speakers):
            if sp and sp != "UNKNOWN":
                self._speaker_colors[sp] = _SPEAKER_COLORS[i % len(_SPEAKER_COLORS)]

    def _color_speaker_item(self, item: QTableWidgetItem, speaker: str):
        color = self._speaker_colors.get(speaker)
        if color:
            item.setForeground(QBrush(QColor(color)))

    def _rebuild_speaker_options(self):
        self._speaker_menu.clear()
        speakers = sorted(self._speaker_colors)
        previous = self._speaker_filter.currentData()
        with QSignalBlocker(self._speaker_filter):
            self._speaker_filter.clear()
            self._speaker_filter.addItem("Все спикеры", None)
            for name in speakers:
                self._speaker_filter.addItem(name, name)
            if previous in speakers:
                self._speaker_filter.setCurrentIndex(self._speaker_filter.findData(previous))
        for sp in speakers:
            action = self._speaker_menu.addAction(sp.replace("&", "&&"))
            action.triggered.connect(lambda _=False, name=sp: self._rename_speaker(name))
        self._fit_speaker_controls()

    def _fit_speaker_controls(self):
        show = bool(self._speaker_colors) and not self._preview
        self._speaker_filter.setVisible(show)
        self._all_speakers.setVisible(show)

    def _refresh_speakers(self):
        speakers = dict.fromkeys(segment.speaker for segment in self._result.segments)
        self._assign_colors(speakers)
        with QSignalBlocker(self._table):
            for row, segment in enumerate(self._result.segments):
                self._color_speaker_item(self._table.item(row, 1), segment.speaker)
        self._rebuild_speaker_options()
        self._apply_filter(self._search.text())

    def _rename_speaker(self, old_name: str):
        result = self._result
        if result is None:
            return
        new_name, ok = QInputDialog.getText(
            self, "Переименовать спикера",
            f"Новое имя для «{old_name}»:", text=old_name,
        )
        new_name = new_name.strip()
        if not ok or not new_name or new_name == old_name or result is not self._result:
            return
        with QSignalBlocker(self._table):
            for row, segment in enumerate(result.segments):
                if segment.speaker == old_name:
                    result.segments[row] = replace(segment, speaker=new_name)
                    self._table.item(row, 1).setText(new_name)
        self._refresh_speakers()
        self.set_dirty(True)
        self.edited.emit()
