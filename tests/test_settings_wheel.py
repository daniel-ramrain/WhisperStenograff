"""Exercise settings navigation through Qt's real wheel event dispatch."""

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import (
    QApplication, QComboBox, QLineEdit, QScrollArea, QSpinBox, QStyle,
    QStyleOptionSpinBox, QVBoxLayout, QWidget,
)

from ui.settings_controls import WheelSafeComboBox, WheelSafeSpinBox


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication(["wheel-tests", "-platform", "offscreen"])


@pytest.fixture
def panel(app):
    area = QScrollArea()
    content = QWidget()
    layout = QVBoxLayout(content)
    other = QLineEdit()
    layout.addWidget(other)
    area.setWidget(content)
    area.setWidgetResizable(True)
    area.resize(360, 220)

    def show(field):
        layout.addWidget(field)
        layout.addSpacing(900)
        area.show()
        app.processEvents()
        return area, other

    yield show
    area.close()
    area.deleteLater()


def send_wheel(widget, angle, pixels):
    window = widget.window()
    position = widget.mapTo(window, widget.rect().center())
    QTest.wheelEvent(window.windowHandle(), position, QPoint(0, angle), QPoint(0, pixels))
    QApplication.processEvents()


@pytest.mark.parametrize("focused", [False, True])
@pytest.mark.parametrize("angle,pixels", [(-120, 0), (0, -26)])
@pytest.mark.parametrize("kind", ["combo", "editable_combo", "spin"])
def test_closed_field_scrolls_its_panel_without_changing_value(panel, focused, angle, pixels, kind):
    if kind == "spin":
        field = WheelSafeSpinBox()
        field.setValue(5)
        changes = QSignalSpy(field.valueChanged)
    else:
        field = WheelSafeComboBox()
        field.setEditable(kind == "editable_combo")
        field.addItems(["Русский", "Английский", "Немецкий"])
        field.setCurrentIndex(1)
        changes = QSignalSpy(field.currentIndexChanged)
        text_changes = QSignalSpy(field.currentTextChanged)
    area, other = panel(field)
    (field if focused else other).setFocus()
    assert field.hasFocus() == focused
    bar = area.verticalScrollBar()
    assert bar.value() == 0

    send_wheel(field, angle, pixels)

    assert bar.value() > 0
    assert field.hasFocus() == focused
    assert changes.count() == 0
    if kind == "spin":
        assert field.value() == 5
    else:
        assert field.currentText() == "Английский"
        assert text_changes.count() == 0


@pytest.mark.parametrize("editable", [False, True])
@pytest.mark.parametrize("angle,pixels", [(-120, 0), (0, -26)])
def test_popup_scrolls_and_commits_on_click(panel, editable, angle, pixels):
    field = WheelSafeComboBox()
    field.setEditable(editable)
    field.addItems([str(i) for i in range(120)])
    area, _ = panel(field)
    field.showPopup()
    QApplication.processEvents()
    view = field.view()
    changes = QSignalSpy(field.currentIndexChanged)

    send_wheel(view.viewport(), angle, pixels)

    assert view.verticalScrollBar().value() > 0
    assert area.verticalScrollBar().value() == 0
    assert field.currentIndex() == 0
    assert changes.count() == 0
    point = view.viewport().rect().center()
    expected = view.indexAt(point).row()
    assert expected > 0
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=point)
    assert field.currentIndex() == expected
    assert changes.count() == 1


@pytest.mark.parametrize("kind", ["combo", "spin"])
def test_arrow_keys_still_edit_focused_field(panel, kind):
    if kind == "combo":
        field = WheelSafeComboBox()
        field.addItems(["a", "b", "c"])
        field.setCurrentIndex(1)
    else:
        field = WheelSafeSpinBox()
        field.setValue(5)
    panel(field)
    field.setFocus()
    QTest.keyClick(field, Qt.Key.Key_Down)
    if kind == "combo":
        assert field.currentText() == "c"
    else:
        assert field.value() == 4


def test_spin_arrow_click_still_changes_setting(panel):
    field = WheelSafeSpinBox()
    panel(field)
    options = QStyleOptionSpinBox()
    field.initStyleOption(options)
    arrow = field.style().subControlRect(
        QStyle.ComplexControl.CC_SpinBox, options, QStyle.SubControl.SC_SpinBoxUp, field,
    )
    QTest.mouseClick(field, Qt.MouseButton.LeftButton, pos=arrow.center())
    assert field.value() == 1


@pytest.mark.parametrize("confirm,expected", [(Qt.Key.Key_Escape, 0), (Qt.Key.Key_Return, 1)])
def test_popup_keyboard_commit_or_cancel(panel, confirm, expected):
    field = WheelSafeComboBox()
    field.addItems(["a", "b", "c"])
    panel(field)
    field.showPopup()
    view = field.view()
    QTest.keyClick(view, Qt.Key.Key_Down)
    assert field.currentIndex() == 0
    QTest.keyClick(view, confirm)
    assert field.currentIndex() == expected


def test_settings_and_wizard_fields_use_wheel_safe_controls(app, tmp_path, monkeypatch):
    from ui import settings_dialog, setup_wizard

    monkeypatch.setattr(settings_dialog, "CONFIG_PATH", tmp_path / "config.json")
    for form in (settings_dialog.SettingsDialog(), setup_wizard.SetupWizard()):
        combos = form.findChildren(QComboBox)
        spins = form.findChildren(QSpinBox)
        assert combos and all(isinstance(field, WheelSafeComboBox) for field in combos)
        assert spins and all(isinstance(field, WheelSafeSpinBox) for field in spins)
        form.deleteLater()
