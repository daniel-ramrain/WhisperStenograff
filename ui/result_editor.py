"""Result viewer/editor: editable table, search, speaker chips, click-to-seek."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QBrush
from PySide6.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QWidget, QTableWidget, QTableWidgetItem,
    QHeaderView, QLabel, QLineEdit, QPushButton, QInputDialog, QStackedWidget,
)

from transcribe import TranscribeResult, Segment

# Distinct, readable speaker colors (dark text sits on top of these).
_SPEAKER_COLORS = [
    "#89b4fa", "#a6e3a1", "#f9e2af", "#f38ba8",
    "#cba6f7", "#fab387", "#89dceb", "#f5c2e7",
    "#94e2d5", "#eba0ac",
]
_HIGHLIGHT = QColor("#313244")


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

    def __init__(self, parent=None):
        super().__init__(parent)
        self._result: TranscribeResult | None = None
        self._speaker_colors: dict[str, str] = {}
        self._highlight_row: int = -1

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self._header = QLabel("Результаты")
        self._header.setObjectName("heading")
        layout.addWidget(self._header)

        self._stack = QStackedWidget()
        layout.addWidget(self._stack, stretch=1)

        # --- Empty state ---
        empty = QWidget()
        empty_layout = QVBoxLayout(empty)
        empty_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint = QLabel(
            '<div style="text-align:center; color:#6c7086;">'
            '<span style="font-size:34px;">📝</span><br><br>'
            '<b style="font-size:15px;">Здесь появится транскрипт</b><br>'
            '<span style="font-size:12px;">'
            'Добавьте файлы слева и нажмите «Запустить».<br>'
            'Готовый текст можно редактировать, искать и слушать по фрагментам.'
            '</span></div>'
        )
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.addWidget(hint)
        self._stack.addWidget(empty)

        # --- Content state ---
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(6)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)
        self._search = QLineEdit()
        self._search.setObjectName("searchBox")
        self._search.setPlaceholderText("Поиск по тексту или спикеру...")
        self._search.setClearButtonEnabled(True)
        self._search.textChanged.connect(self._apply_filter)
        toolbar.addWidget(self._search, stretch=1)
        content_layout.addLayout(toolbar)

        self._chips = QHBoxLayout()
        self._chips.setSpacing(6)
        self._chips_container = QWidget()
        self._chips_container.setLayout(self._chips)
        content_layout.addWidget(self._chips_container)

        self._table = QTableWidget()
        self._table.setColumnCount(3)
        self._table.setHorizontalHeaderLabels(["Время", "Спикер", "Текст"])
        self._table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self._table.verticalHeader().setVisible(False)
        self._table.setWordWrap(True)
        self._table.cellClicked.connect(self._on_cell_clicked)
        content_layout.addWidget(self._table)

        self._stack.addWidget(content)
        self._stack.setCurrentIndex(0)

    # ------------------------------------------------------------------ load
    def load_result(self, result: TranscribeResult):
        self._result = result
        segments = result.segments
        self._header.setText(
            f"Результаты — {len(segments)} сегментов, "
            f"{len(result.speakers)} спикеров"
        )
        self._assign_colors(result.speakers)
        self._rebuild_chips()

        self._table.setRowCount(len(segments))
        for row, seg in enumerate(segments):
            time_item = QTableWidgetItem(f"{_ts_short(seg.start)} - {_ts_short(seg.end)}")
            time_item.setFlags(time_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            time_item.setForeground(QBrush(QColor("#89dceb")))
            time_item.setToolTip("Нажмите, чтобы прослушать фрагмент")
            self._table.setItem(row, 0, time_item)

            speaker_item = QTableWidgetItem(seg.speaker)
            self._color_speaker_item(speaker_item, seg.speaker)
            self._table.setItem(row, 1, speaker_item)

            self._table.setItem(row, 2, QTableWidgetItem(seg.text))

        self._table.resizeRowsToContents()
        self._highlight_row = -1
        self._stack.setCurrentIndex(1)
        self._apply_filter(self._search.text())

    def clear(self):
        self._table.setRowCount(0)
        self._header.setText("Результаты")
        self._result = None
        self._speaker_colors.clear()
        self._clear_chips()
        self._highlight_row = -1
        self._search.clear()
        self._stack.setCurrentIndex(0)

    def get_edited_result(self) -> TranscribeResult | None:
        if not self._result:
            return None
        segments = []
        for row in range(self._table.rowCount()):
            orig = self._result.segments[row]
            speaker = self._table.item(row, 1).text().strip()
            text = self._table.item(row, 2).text().strip()
            segments.append(Segment(
                start=orig.start, end=orig.end, text=text, speaker=speaker,
            ))
        return TranscribeResult(
            segments=segments,
            language=self._result.language,
            duration_audio=self._result.duration_audio,
            duration_processing=self._result.duration_processing,
        )

    def as_plain_text(self) -> str:
        lines = []
        for row in range(self._table.rowCount()):
            t = self._table.item(row, 0).text()
            sp = self._table.item(row, 1).text()
            txt = self._table.item(row, 2).text()
            lines.append(f"[{t}] {sp}: {txt}")
        return "\n".join(lines)

    # ------------------------------------------------------------ playback
    def _on_cell_clicked(self, row: int, column: int):
        if column == 0 and self._result and 0 <= row < len(self._result.segments):
            self.seek_requested.emit(self._result.segments[row].start)

    def highlight_at(self, seconds: float):
        if not self._result:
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
        for row in range(self._table.rowCount()):
            if not needle:
                self._table.setRowHidden(row, False)
                continue
            sp = self._table.item(row, 1).text().lower()
            txt = self._table.item(row, 2).text().lower()
            self._table.setRowHidden(row, needle not in sp and needle not in txt)

    # ------------------------------------------------------------- speakers
    def _assign_colors(self, speakers: list[str]):
        self._speaker_colors.clear()
        for i, sp in enumerate(speakers):
            self._speaker_colors[sp] = _SPEAKER_COLORS[i % len(_SPEAKER_COLORS)]

    def _color_speaker_item(self, item: QTableWidgetItem, speaker: str):
        color = self._speaker_colors.get(speaker)
        if color:
            item.setForeground(QBrush(QColor(color)))

    def _clear_chips(self):
        while self._chips.count():
            child = self._chips.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

    def _rebuild_chips(self):
        self._clear_chips()
        speakers = sorted(self._speaker_colors.keys())
        for sp in speakers:
            chip = QPushButton(sp)
            chip.setObjectName("speakerChip")
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.setToolTip("Переименовать спикера во всех репликах")
            color = self._speaker_colors[sp]
            chip.setStyleSheet(
                f"QPushButton#speakerChip {{ background-color: {color}; color: #1e1e2e; "
                f"border-radius: 10px; padding: 3px 12px; font-weight: 600; }}"
            )
            chip.clicked.connect(lambda _=False, name=sp: self._rename_speaker(name))
            self._chips.addWidget(chip)
        self._chips.addStretch()

    def _rename_speaker(self, old_name: str):
        new_name, ok = QInputDialog.getText(
            self, "Переименовать спикера",
            f"Новое имя для «{old_name}»:", text=old_name,
        )
        new_name = new_name.strip()
        if not ok or not new_name or new_name == old_name:
            return
        for row in range(self._table.rowCount()):
            item = self._table.item(row, 1)
            if item and item.text() == old_name:
                item.setText(new_name)
        # Re-key the color map so the new name keeps the same color.
        color = self._speaker_colors.pop(old_name, None)
        if color:
            self._speaker_colors[new_name] = color
        for row in range(self._table.rowCount()):
            item = self._table.item(row, 1)
            if item:
                self._color_speaker_item(item, item.text())
        self._rebuild_chips()
