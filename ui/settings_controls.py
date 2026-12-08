"""Settings fields that leave wheel navigation to their surrounding panel."""

from PySide6.QtCore import QEvent, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QHBoxLayout, QLabel, QScrollArea, QSpinBox, QWidget,
)


def _scroll_pixels(area, event: QWheelEvent) -> bool:
    # Qt's standard scroll bars consume angleDelta, but some touchpads send
    # pixelDelta alone. The area's scroll bars here both use pixel units.
    delta = event.pixelDelta()
    moved = False
    for bar, distance in ((area.verticalScrollBar(), delta.y()),
                          (area.horizontalScrollBar(), delta.x())):
        if distance:
            previous = bar.value()
            bar.setValue(previous - distance)
            if bar.value() != previous:
                moved = True
    return moved


def _scroll_panel(field, event: QWheelEvent):
    if not event.pixelDelta().isNull():
        parent = field.parentWidget()
        while parent is not None:
            if isinstance(parent, QScrollArea) and _scroll_pixels(parent, event):
                event.accept()
                return
            parent = parent.parentWidget()
    # Let Qt deliver ordinary wheel steps to the enclosing scroll area.
    event.ignore()


class WheelSafeComboBox(QComboBox):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        view = self.view()
        view.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        view.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        view.viewport().installEventFilter(self)

    def wheelEvent(self, event: QWheelEvent):
        _scroll_panel(self, event)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Wheel and not event.pixelDelta().isNull():
            view = self.view()
            if watched is view.viewport():
                _scroll_pixels(view, event)
                event.accept()
                return True
        return super().eventFilter(watched, event)


class WheelSafeSpinBox(QSpinBox):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event: QWheelEvent):
        _scroll_panel(self, event)


class SpeakerCountField(QWidget):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        label = QLabel("Спикеры")
        row.addWidget(label)
        self._mode = WheelSafeComboBox()
        label.setBuddy(self._mode)
        for caption, mode in (("Авто", "auto"), ("Точное число", "exact"), ("Диапазон", "range")):
            self._mode.addItem(caption, mode)
        row.addWidget(self._mode)
        self._count = WheelSafeSpinBox()
        self._minimum = WheelSafeSpinBox()
        self._maximum = WheelSafeSpinBox()
        for field, name, default in ((self._count, "Точное число спикеров", 2),
                                     (self._minimum, "Минимум спикеров", 2),
                                     (self._maximum, "Максимум спикеров", 4)):
            field.setRange(1, 20)
            field.setValue(default)
            field.setAccessibleName(name)
            row.addWidget(field)
        row.addStretch()
        self._mode.currentIndexChanged.connect(self._mode_changed)
        self._count.valueChanged.connect(self.changed)
        self._minimum.valueChanged.connect(self._min_changed)
        self._maximum.valueChanged.connect(self._max_changed)
        self._update_fields()

    def _mode_changed(self):
        self._update_fields()
        self.changed.emit()

    def _update_fields(self):
        mode = self._mode.currentData()
        self._count.setVisible(mode == "exact")
        self._minimum.setVisible(mode == "range")
        self._maximum.setVisible(mode == "range")

    def _min_changed(self, minimum):
        if minimum > self._maximum.value():
            with QSignalBlocker(self._maximum):
                self._maximum.setValue(minimum)
        self.changed.emit()

    def _max_changed(self, maximum):
        if maximum < self._minimum.value():
            with QSignalBlocker(self._minimum):
                self._minimum.setValue(maximum)
        self.changed.emit()

    def load(self, config: dict):
        count = config.get("speakers", 0)
        minimum = config.get("min_speakers")
        maximum = config.get("max_speakers")
        with (QSignalBlocker(self._mode), QSignalBlocker(self._count),
              QSignalBlocker(self._minimum), QSignalBlocker(self._maximum)):
            if type(count) is int and count > 0:
                self._count.setValue(count)
                self._mode.setCurrentIndex(self._mode.findData("exact"))
            elif type(minimum) is int and type(maximum) is int and 1 <= minimum <= maximum <= 20:
                self._minimum.setValue(minimum)
                self._maximum.setValue(maximum)
                self._mode.setCurrentIndex(self._mode.findData("range"))
            else:
                self._mode.setCurrentIndex(self._mode.findData("auto"))
        self._update_fields()

    def settings(self) -> dict:
        mode = self._mode.currentData()
        return {
            "speakers": self._count.value() if mode == "exact" else 0,
            "min_speakers": self._minimum.value() if mode == "range" else None,
            "max_speakers": self._maximum.value() if mode == "range" else None,
        }
