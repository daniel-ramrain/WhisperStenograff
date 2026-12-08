"""Reusable collapsible section (a toggle header + hideable content)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QToolButton


class CollapsibleSection(QWidget):
    """A header button that shows/hides a content widget below it."""

    def __init__(self, title: str, content: QWidget,
                 collapsed: bool = True, parent=None):
        super().__init__(parent)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self._toggle = QToolButton()
        self._toggle.setObjectName("collapsibleToggle")
        self._toggle.setText(title)
        self._toggle.setCheckable(True)
        self._toggle.setChecked(not collapsed)
        self._toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._toggle.setArrowType(
            Qt.ArrowType.RightArrow if collapsed else Qt.ArrowType.DownArrow
        )
        self._toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self._toggle.clicked.connect(self._on_toggle)
        self._header = QHBoxLayout()
        self._header.addWidget(self._toggle)
        self._header.addStretch()
        layout.addLayout(self._header)

        self._content = content
        self._content.setVisible(not collapsed)
        layout.addWidget(self._content)

    def add_header_action(self, widget: QWidget):
        self._header.addWidget(widget)

    def _on_toggle(self, checked: bool):
        self._content.setVisible(checked)
        self._toggle.setArrowType(
            Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow
        )

    def set_expanded(self, expanded: bool):
        self._toggle.setChecked(expanded)
        self._on_toggle(expanded)
