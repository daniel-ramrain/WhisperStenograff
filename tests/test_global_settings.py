import json

import pytest
from PySide6.QtWidgets import QApplication

from ui import settings_dialog


@pytest.fixture
def dialog(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication(["settings-tests", "-platform", "offscreen"])
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"language": "de", "device": "cuda", "compute_type": "int8",
                                  "unknown_setting": "keep"}), encoding="utf-8")
    monkeypatch.setattr(settings_dialog, "CONFIG_PATH", config)
    window = settings_dialog.SettingsDialog()
    yield window
    window.close()
    window.deleteLater()
    app.processEvents()


def test_legacy_language_survives_saving_until_replaced(dialog):
    language = dialog._lang
    assert not language.isEditable()
    assert [language.itemText(i) for i in range(3)] == ["Русский", "Английский", "Сохранённый язык (de)"]
    assert not language.model().item(2).isEnabled()
    dialog.save_config()
    data = json.loads(settings_dialog.CONFIG_PATH.read_text(encoding="utf-8"))
    assert data["language"] == "de" and data["unknown_setting"] == "keep"
    language.setCurrentIndex(1)
    language.activated.emit(1)
    assert language.count() == 2 and dialog.get_config()["language"] == "en"


def test_precision_and_threads_follow_the_selected_processor(dialog):
    def enabled():
        return {dialog._compute.itemText(i) for i in range(dialog._compute.count())
                if dialog._compute.model().item(i).isEnabled()}

    assert enabled() == {"float16", "float32"} and dialog._compute.currentText() == "float16"
    assert not dialog._cpu_threads.isEnabled()
    dialog._device.setCurrentText("cpu")
    assert enabled() == {"int8", "float32"} and dialog._compute.currentText() == "int8"
    assert dialog._cpu_threads.isEnabled()
    dialog._compute.setCurrentText("float32")
    dialog._device.setCurrentText("cuda")
    assert dialog._compute.currentText() == "float32"
    dialog._background_cpu.setChecked(True)
    assert enabled() == {"int8"} and dialog._compute.currentText() == "int8"
    assert dialog._cpu_threads.isEnabled() and not dialog._device.isEnabled()
    dialog._background_cpu.setChecked(False)
    assert enabled() == {"float16", "float32"} and dialog._compute.currentText() == "float16"


def test_focus_token_opens_the_diarization_tab_before_show(dialog):
    dialog.focus_token()
    dialog.show()
    QApplication.processEvents()
    assert dialog._tabs.currentWidget() is dialog._diarize_tab
    assert dialog.focusWidget() is dialog._hf_token and dialog._hf_token.isVisible()


def test_speaker_fallback_persists_while_other_modes_disable_it(dialog):
    assert dialog._defer_speakers.isEnabled() and dialog._defer_speakers.isChecked()
    dialog._defer_speakers.setChecked(False)
    dialog.save_config()
    assert json.loads(settings_dialog.CONFIG_PATH.read_text(encoding="utf-8"))["defer_speakers_on_memory"] is False
    dialog._archive_mode.setChecked(True)
    assert not dialog._defer_speakers.isEnabled()
    dialog._archive_mode.setChecked(False)
    dialog._diarize.setChecked(False)
    assert not dialog._defer_speakers.isEnabled()
    dialog._diarize.setChecked(True)
    assert dialog._defer_speakers.isEnabled() and not dialog._defer_speakers.isChecked()
