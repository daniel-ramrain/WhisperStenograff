"""Animated success overlay — a centred card with a check mark that pops in.

Used to confirm actions (like export) more visibly than a one-line status label.
"""

from __future__ import annotations

from PySide6.QtCore import (
    Qt, QTimer, QRect, QPropertyAnimation, QEasingCurve,
)
from PySide6.QtWidgets import (
    QWidget, QFrame, QVBoxLayout, QLabel, QGraphicsOpacityEffect,
)


class SuccessToast(QWidget):
    """A translucent full-window overlay showing an animated success card.

    Call `show_message(title, subtitle)`. The card fades + pops in, stays for a
    moment, then fades out. Clicking dismisses it early.
    """

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setStyleSheet("background-color: rgba(17, 17, 27, 0.45);")

        self._card = QFrame(self)
        self._card.setObjectName("toastCard")
        self._card.setStyleSheet(
            "#toastCard {"
            "  background-color: #1e1e2e;"
            "  border: 1px solid #45475a;"
            "  border-radius: 16px;"
            "}"
        )
        card_layout = QVBoxLayout(self._card)
        card_layout.setContentsMargins(24, 22, 24, 22)
        card_layout.setSpacing(12)
        card_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._badge = QLabel("✓")
        self._badge.setFixedSize(72, 72)
        self._badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._badge.setStyleSheet(
            "background-color: #a6e3a1; color: #11111b;"
            "border-radius: 36px; font-size: 40px; font-weight: bold;"
        )
        card_layout.addWidget(self._badge, alignment=Qt.AlignmentFlag.AlignHCenter)

        self._title = QLabel("Готово")
        self._title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._title.setStyleSheet(
            "color: #cdd6f4; font-size: 17px; font-weight: 600; background: transparent;"
        )
        card_layout.addWidget(self._title)

        self._subtitle = QLabel("")
        self._subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._subtitle.setWordWrap(True)
        self._subtitle.setStyleSheet(
            "color: #a6adc8; font-size: 12px; background: transparent;"
        )
        card_layout.addWidget(self._subtitle)

        self._opacity = QGraphicsOpacityEffect(self)
        self._opacity.setOpacity(0.0)
        self.setGraphicsEffect(self._opacity)

        self._fade_in = QPropertyAnimation(self._opacity, b"opacity", self)
        self._fade_in.setDuration(200)
        self._fade_in.setStartValue(0.0)
        self._fade_in.setEndValue(1.0)
        self._fade_in.setEasingCurve(QEasingCurve.Type.InOutQuad)

        self._fade_out = QPropertyAnimation(self._opacity, b"opacity", self)
        self._fade_out.setDuration(300)
        self._fade_out.setStartValue(1.0)
        self._fade_out.setEndValue(0.0)
        self._fade_out.setEasingCurve(QEasingCurve.Type.InOutQuad)
        self._fade_out.finished.connect(self.hide)

        self._pop = QPropertyAnimation(self._card, b"geometry", self)
        self._pop.setDuration(420)
        self._pop.setEasingCurve(QEasingCurve.Type.OutBack)

        self._dismiss_timer = QTimer(self)
        self._dismiss_timer.setSingleShot(True)
        self._dismiss_timer.timeout.connect(self._dismiss)

        self.hide()

    _CARD_W = 340
    _CARD_H = 180

    def show_message(self, title: str, subtitle: str = "", hold_ms: int = 1500):
        self._title.setText(title)
        self._subtitle.setText(subtitle)
        self._subtitle.setVisible(bool(subtitle))

        self.setGeometry(self.parentWidget().rect())
        self._layout_card(animated=True)

        self.show()
        self.raise_()
        self._opacity.setOpacity(0.0)
        self._fade_out.stop()
        self._fade_in.stop()
        self._fade_in.start()
        self._pop.start()
        self._dismiss_timer.start(hold_ms)

    def _layout_card(self, animated: bool):
        cx, cy = self.width() // 2, self.height() // 2
        w, h = self._CARD_W, self._CARD_H
        end = QRect(cx - w // 2, cy - h // 2, w, h)
        if animated:
            sw, sh = int(w * 0.85), int(h * 0.85)
            start = QRect(cx - sw // 2, cy - sh // 2, sw, sh)
            self._card.setGeometry(start)
            self._pop.stop()
            self._pop.setStartValue(start)
            self._pop.setEndValue(end)
        else:
            self._card.setGeometry(end)

    def _dismiss(self):
        self._fade_out.stop()
        self._fade_out.setStartValue(self._opacity.opacity())
        self._fade_out.start()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._layout_card(animated=False)

    def mousePressEvent(self, event):
        self._dismiss_timer.stop()
        self._dismiss()
