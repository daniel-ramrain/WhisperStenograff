"""Dark theme QSS styles for the application."""

from pathlib import Path

DARK_THEME = """
QMainWindow, QWidget {
    background-color: #1e1e2e;
    color: #cdd6f4;
    font-family: "Segoe UI", sans-serif;
    font-size: 13px;
}

QGroupBox {
    border: 1px solid #45475a;
    border-radius: 8px;
    margin-top: 12px;
    padding-top: 16px;
    font-weight: bold;
    color: #cdd6f4;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}

QPushButton {
    background-color: #45475a;
    color: #cdd6f4;
    border: none;
    border-radius: 6px;
    padding: 8px 18px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #585b70;
}
QPushButton:pressed {
    background-color: #313244;
}
QPushButton:disabled {
    background-color: #313244;
    color: #6c7086;
}
QPushButton#startBtn {
    background-color: #a6e3a1;
    color: #1e1e2e;
    font-weight: bold;
    font-size: 14px;
    padding: 10px 24px;
}
QPushButton#startBtn:hover {
    background-color: #94e2d5;
}
QPushButton#startBtn:disabled {
    background-color: #45475a;
    color: #6c7086;
}
QToolButton#exportBtn {
    background-color: #89b4fa;
    color: #1e1e2e;
    font-weight: bold;
    border: 0;
    border-radius: 6px;
    padding: 8px 26px 8px 14px;
}
QToolButton#exportBtn::menu-button {
    width: 20px;
    border-left: 1px solid #6c8cbd;
}
QToolButton#exportBtn:hover {
    background-color: #74c7ec;
}
QToolButton#exportBtn:disabled {
    background-color: #313244;
    color: #6c7086;
}

/* Cancel is a neutral, non-alarming action (not the bright red it used to be). */
QPushButton#cancelBtn {
    background-color: #45475a;
    color: #cdd6f4;
    padding: 6px 14px;
}
QPushButton#cancelBtn:hover {
    background-color: #585b70;
}
QPushButton#cancelBtn:disabled {
    background-color: #313244;
    color: #6c7086;
}

/* Quality/Balance/Speed segmented presets. */
QPushButton#presetBtn {
    background-color: #313244;
    border: 1px solid #45475a;
    border-radius: 6px;
    padding: 8px 6px;
    font-weight: 500;
}
QPushButton#presetBtn:hover {
    border-color: #89b4fa;
}
QPushButton#presetBtn:checked {
    background-color: #89b4fa;
    color: #1e1e2e;
    border-color: #89b4fa;
    font-weight: bold;
}

/* Audio transport play/pause. */
QPushButton#playBtn {
    background-color: #45475a;
    border-radius: 6px;
    font-size: 14px;
    padding: 6px;
}
QPushButton#playBtn:hover {
    background-color: #585b70;
}

QFrame#progressCard {
    background-color: #181825;
    border: 1px solid #313244;
    border-radius: 10px;
}

QWidget#audioPlayer {
    background-color: #181825;
    border: 1px solid #313244;
    border-radius: 8px;
}

QToolButton#collapsibleToggle {
    background: transparent;
    border: none;
    color: #a6adc8;
    font-weight: 600;
    padding: 4px 2px;
}
QToolButton#collapsibleToggle:hover {
    color: #cdd6f4;
}

QSlider::groove:horizontal {
    height: 6px;
    background: #313244;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #89b4fa;
    width: 14px;
    margin: -5px 0;
    border-radius: 7px;
}
QSlider::sub-page:horizontal {
    background: #89b4fa;
    border-radius: 3px;
}

QStackedWidget {
    border: none;
}

QComboBox {
    background-color: #313244;
    color: #cdd6f4;
    border: 1px solid #45475a;
    border-radius: 6px;
    padding: 6px 10px;
}
QComboBox:hover {
    border-color: #89b4fa;
}
QComboBox::drop-down {
    border: none;
    width: 24px;
}
QComboBox QAbstractItemView {
    background-color: #313244;
    color: #cdd6f4;
    selection-background-color: #45475a;
    border: 1px solid #45475a;
}

QSpinBox {
    background-color: #313244;
    color: #cdd6f4;
    border: 1px solid #45475a;
    border-radius: 6px;
    padding: 6px 10px;
}

QLineEdit {
    background-color: #313244;
    color: #cdd6f4;
    border: 1px solid #45475a;
    border-radius: 6px;
    padding: 6px 10px;
}
QLineEdit:focus {
    border-color: #89b4fa;
}

QPlainTextEdit {
    background-color: #11111b;
    color: #a6adc8;
    border: 1px solid #313244;
    border-radius: 6px;
    font-family: "Cascadia Code", "Consolas", monospace;
    font-size: 12px;
    padding: 8px;
}

QTableWidget {
    background-color: #1e1e2e;
    color: #cdd6f4;
    border: 1px solid #313244;
    border-radius: 6px;
    gridline-color: #313244;
    selection-background-color: #45475a;
}
QTableWidget::item {
    padding: 6px 8px;
    border-bottom: 1px solid #313244;
}
QTableWidget::item:selected {
    background-color: #45475a;
}
QHeaderView::section {
    background-color: #313244;
    color: #bac2de;
    border: none;
    border-right: 1px solid #45475a;
    border-bottom: 1px solid #45475a;
    padding: 8px;
    font-weight: bold;
}

QProgressBar {
    background-color: #313244;
    border: none;
    border-radius: 4px;
    height: 8px;
    text-align: center;
    color: transparent;
}
QProgressBar::chunk {
    border-radius: 4px;
    background-color: qlineargradient(
        x1:0, y1:0, x2:1, y2:0,
        stop:0    #f38ba8,
        stop:0.2  #fab387,
        stop:0.4  #f9e2af,
        stop:0.6  #a6e3a1,
        stop:0.8  #89dceb,
        stop:1    #cba6f7
    );
}

QListWidget {
    background-color: #181825;
    color: #cdd6f4;
    border: 1px solid #313244;
    border-radius: 6px;
    padding: 4px;
}
QListWidget::item {
    border-radius: 6px;
    margin: 3px 2px;
    background-color: #1e1e2e;
    border: 1px solid #313244;
}
QListWidget::item:hover {
    background-color: #262636;
    border-color: #45475a;
}
QListWidget::item:selected {
    background-color: #313a5a;
    border: 1px solid #89b4fa;
}

QCheckBox {
    color: #cdd6f4;
    spacing: 8px;
}
QCheckBox::indicator {
    width: 18px;
    height: 18px;
    border-radius: 4px;
    border: 2px solid #45475a;
    background-color: #313244;
}
QCheckBox::indicator:checked {
    background-color: #89b4fa;
    border-color: #89b4fa;
    image: url("__ASSETS__/checked.svg");
}
QCheckBox::indicator:indeterminate {
    background-color: #89b4fa;
    border-color: #89b4fa;
    image: url("__ASSETS__/partial.svg");
}

QSplitter::handle {
    background-color: #45475a;
    width: 2px;
    height: 2px;
}

QLabel#heading {
    font-size: 15px;
    font-weight: bold;
    color: #cdd6f4;
    min-height: 22px;
    padding: 2px 0;
}
QLabel#subtext {
    color: #6c7086;
    font-size: 11px;
}

QScrollBar:vertical {
    background-color: #1e1e2e;
    width: 10px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background-color: #45475a;
    border-radius: 5px;
    min-height: 20px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
""".replace("__ASSETS__", (Path(__file__).resolve().parents[1] / "assets").as_posix())
