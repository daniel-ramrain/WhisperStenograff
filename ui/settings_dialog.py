"""Full settings dialog with tabs."""

from __future__ import annotations

import json
import os
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QTabWidget, QWidget,
    QLabel, QLineEdit, QCheckBox,
    QPushButton, QFileDialog, QGroupBox, QMessageBox,
)

from ui.settings_controls import SpeakerCountField, WheelSafeComboBox, WheelSafeSpinBox
from ui.queue_state import atomic_write_json

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "output"

# Human-readable model captions (value kept as item userData).
MODEL_CHOICES = [
    ("large-v3", "large-v3 — макс. качество, медленно"),
    ("large-v3-turbo", "large-v3-turbo — быстро, качество близко к топу"),
    ("medium", "medium — компромисс"),
    ("small", "small — быстро, ниже качество"),
    ("base", "base — очень быстро"),
    ("tiny", "tiny — максимально быстро, черновик"),
]

# One-click presets shown in the main window. Changing model/batch manually in
# this dialog flips the active preset to "custom".
PRESETS = {
    "speed": {"model": "large-v3-turbo", "compute_type": "int8", "batch_size": 8},
    "balanced": {"model": "large-v3-turbo", "compute_type": "float16", "batch_size": 4},
    "quality": {"model": "large-v3", "compute_type": "float16", "batch_size": 4},
}
PRESET_LABELS = {"speed": "Скорость", "balanced": "Баланс", "quality": "Качество"}
PRESET_ORDER = ["speed", "balanced", "quality"]


def preset_from_config(cfg: dict) -> str | None:
    """Return the preset key matching the given config, or None (custom)."""
    for key, spec in PRESETS.items():
        if all(cfg.get(k) == v for k, v in spec.items()):
            return key
    return None


DEFAULTS = {
    "model": "large-v3",
    "language": "ru",
    "compute_type": "float16",
    "batch_size": 4,
    "diarize": True,
    "defer_speakers_on_memory": True,
    "speakers": 0,
    "min_speakers": None,
    "max_speakers": None,
    "archive_mode": False,
    "hf_token": "",
    "output_dir": str(DEFAULT_OUTPUT),
    "device": "cuda",
    "background_cpu": False,
    "cpu_threads": 4,
    "retry_smaller_batch": False,
    "preset": "quality",
}


def normalize_cpu_threads(value: object) -> int:
    count = value if type(value) is int else DEFAULTS["cpu_threads"]
    return min(max(1, count), os.cpu_count() or 1)


def load_language(combo: WheelSafeComboBox, value: str | None) -> None:
    """Keep a previous installation's language visible until a supported one is selected."""
    with QSignalBlocker(combo):
        if combo.count() == 0:
            combo.addItem("Русский", "ru")
            combo.addItem("Английский", "en")
        if combo.count() > 2 and combo.itemData(2) != value:
            combo.removeItem(2)
        index = combo.findData(value)
        if index < 0:
            combo.addItem(f"Сохранённый язык ({value or 'авто'})", value)
            index = combo.count() - 1
            combo.model().item(index).setEnabled(False)
        combo.setCurrentIndex(index)


def _link(url: str, text: str) -> str:
    return f'<a href="{url}" style="color: #89b4fa;">{text}</a>'


class SettingsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Настройки")
        self.setMinimumSize(550, 480)

        layout = QVBoxLayout(self)

        self._tabs = QTabWidget()
        layout.addWidget(self._tabs)

        self._tabs.addTab(self._build_model_tab(), "Модель")
        self._diarize_tab = self._build_diarize_tab()
        self._tabs.addTab(self._diarize_tab, "Диаризация")
        self._tabs.addTab(self._build_output_tab(), "Вывод")
        self._tabs.addTab(self._build_advanced_tab(), "Дополнительно")

        btn_row = QHBoxLayout()
        reset_btn = QPushButton("Сбросить")
        reset_btn.clicked.connect(self._reset_defaults)
        btn_row.addWidget(reset_btn)
        btn_row.addStretch()
        cancel_btn = QPushButton("Отмена")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)
        save_btn = QPushButton("Сохранить")
        save_btn.setObjectName("startBtn")
        save_btn.clicked.connect(self._save_and_accept)
        btn_row.addWidget(save_btn)
        layout.addLayout(btn_row)

        self._load_config()

    def _build_model_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setSpacing(12)

        row = QHBoxLayout()
        row.addWidget(QLabel("Модель:"))
        self._model = WheelSafeComboBox()
        for value, label in MODEL_CHOICES:
            self._model.addItem(label, value)
        row.addWidget(self._model, stretch=1)
        layout.addLayout(row)

        row = QHBoxLayout()
        row.addWidget(QLabel("Язык речи:"))
        self._lang = WheelSafeComboBox()
        self._lang.activated.connect(lambda: load_language(self._lang, self._lang.currentData()))
        row.addWidget(self._lang)
        layout.addLayout(row)

        row = QHBoxLayout()
        row.addWidget(QLabel("Точность:"))
        self._compute = WheelSafeComboBox()
        self._compute.addItems(["float16", "int8", "float32"])
        row.addWidget(self._compute)
        layout.addLayout(row)

        row = QHBoxLayout()
        row.addWidget(QLabel("Размер батча:"))
        self._batch = WheelSafeSpinBox()
        self._batch.setRange(1, 32)
        self._batch.setValue(4)
        self._batch.setToolTip("Уменьшите до 1 при нехватке видеопамяти")
        row.addWidget(self._batch)
        layout.addLayout(row)

        layout.addStretch()
        return w

    def _build_diarize_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setSpacing(12)

        self._diarize = QCheckBox("Разделять по спикерам")
        self._diarize.setChecked(True)
        layout.addWidget(self._diarize)

        self._archive_mode = QCheckBox("Архив: сначала только текст")
        self._archive_mode.setToolTip("Разделение по спикерам можно запустить позже для выбранных файлов.")
        layout.addWidget(self._archive_mode)

        self._speakers = SpeakerCountField()
        layout.addWidget(self._speakers)
        self._defer_speakers = QCheckBox("Если памяти мало — разметить спикеров позже")
        self._defer_speakers.setToolTip(
            "Сначала сохранить текст и таймкоды. Stenograff вернётся к спикерам автоматически."
        )
        layout.addWidget(self._defer_speakers)
        self._diarize.toggled.connect(self._sync_defer_speakers)
        self._archive_mode.toggled.connect(self._sync_defer_speakers)
        self._speakers.changed.connect(self._sync_defer_speakers)

        group = QGroupBox("Токен HuggingFace")
        g_layout = QVBoxLayout(group)

        link1 = _link("https://huggingface.co/join", "Создать аккаунт")
        link2 = _link(
            "https://huggingface.co/pyannote/speaker-diarization-community-1",
            "Принять условия",
        )
        link3 = _link("https://huggingface.co/settings/tokens", "Создать токен")
        links = QLabel(f"{link1} | {link2} | {link3}")
        links.setOpenExternalLinks(True)
        g_layout.addWidget(links)

        self._hf_token = QLineEdit()
        self._hf_token.setAccessibleName("Токен Hugging Face")
        self._hf_token.setPlaceholderText("hf_...")
        self._hf_token.setEchoMode(QLineEdit.EchoMode.Password)
        g_layout.addWidget(self._hf_token)

        show_btn = QPushButton("Показать / скрыть токен")
        show_btn.clicked.connect(self._toggle_token_visibility)
        g_layout.addWidget(show_btn)

        layout.addWidget(group)
        layout.addStretch()
        return w

    def _build_output_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setSpacing(12)

        layout.addWidget(QLabel("Папка результатов:"))
        row = QHBoxLayout()
        self._output_dir = QLineEdit()
        self._output_dir.setText(str(DEFAULT_OUTPUT))
        row.addWidget(self._output_dir)
        browse = QPushButton("Обзор...")
        browse.clicked.connect(self._browse_output)
        row.addWidget(browse)
        layout.addLayout(row)

        layout.addStretch()
        return w

    def _build_advanced_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setSpacing(12)

        row = QHBoxLayout()
        row.addWidget(QLabel("Устройство:"))
        self._device = WheelSafeComboBox()
        self._device.addItems(["cuda", "cpu"])
        row.addWidget(self._device)
        layout.addLayout(row)

        hint = QLabel(
            '<span style="color: #a6adc8; font-size: 11px;">'
            "<b>cuda</b> — ускорение на видеокарте NVIDIA. "
            "<b>cpu</b> — если нет совместимого GPU (значительно медленнее)."
            "</span>"
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self._background_cpu = QCheckBox("Фоновая обработка на CPU")
        self._background_cpu.setToolTip(
            "Для распознавания используется процессор с выбранным числом потоков."
        )
        layout.addWidget(self._background_cpu)

        row = QHBoxLayout()
        self._threads_label = QLabel("Потоки CPU:")
        row.addWidget(self._threads_label)
        self._cpu_threads = WheelSafeSpinBox()
        self._cpu_threads.setRange(1, os.cpu_count() or 1)
        self._threads_label.setBuddy(self._cpu_threads)
        row.addWidget(self._cpu_threads)
        row.addStretch()
        layout.addLayout(row)

        self._background_cpu.toggled.connect(self._sync_device_controls)
        self._device.currentIndexChanged.connect(self._sync_device_controls)

        self._retry_smaller_batch = QCheckBox("Уменьшать batch при нехватке памяти")
        self._retry_smaller_batch.setToolTip("Для следующей записи снова проверяется выбранный размер пакета.")
        layout.addWidget(self._retry_smaller_batch)
        layout.addStretch()
        return w

    def _sync_device_controls(self):
        background = self._background_cpu.isChecked()
        cpu = background or self._device.currentText() == "cpu"
        self._device.setDisabled(background)
        self._threads_label.setEnabled(cpu)
        self._cpu_threads.setEnabled(cpu)
        for index in range(self._compute.count()):
            precision = self._compute.itemText(index)
            allowed = precision == "int8" if background else precision != ("float16" if cpu else "int8")
            self._compute.model().item(index).setEnabled(allowed)
        if not self._compute.model().item(self._compute.currentIndex()).isEnabled():
            self._compute.setCurrentText("int8" if cpu else "float16")

    def focus_token(self) -> None:
        self._tabs.setCurrentWidget(self._diarize_tab)
        self._hf_token.setFocus(Qt.FocusReason.OtherFocusReason)

    def _toggle_token_visibility(self):
        if self._hf_token.echoMode() == QLineEdit.EchoMode.Password:
            self._hf_token.setEchoMode(QLineEdit.EchoMode.Normal)
        else:
            self._hf_token.setEchoMode(QLineEdit.EchoMode.Password)

    def _browse_output(self):
        path = QFileDialog.getExistingDirectory(
            self, "Выберите папку", self._output_dir.text()
        )
        if path:
            self._output_dir.setText(path)

    def _save_and_accept(self):
        token = self._hf_token.text().strip()
        if token and not token.startswith("hf_"):
            reply = QMessageBox.warning(
                self, "Похоже, это не токен Hugging Face",
                "Токен Hugging Face начинается с «hf_», а введённый — нет "
                "(например, «ghp_...» — это токен GitHub).\n\n"
                "С таким токеном диаризация выдаст ошибку 401.\n\n"
                "Создать токен: https://huggingface.co/settings/tokens\n\n"
                "Сохранить всё равно?",
                QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if reply != QMessageBox.StandardButton.Save:
                return
        try:
            self.save_config()
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Настройки не сохранены", str(exc))
            return
        self.accept()

    def _sync_defer_speakers(self):
        applicable = (self._diarize.isChecked() and not self._archive_mode.isChecked()
                      and self._speakers.settings()["speakers"] != 1)
        self._defer_speakers.setEnabled(applicable)

    def _reset_defaults(self):
        self._apply_data(DEFAULTS)

    def get_config(self) -> dict:
        data = {
            "model": self._model.currentData(),
            "language": self._lang.currentData(),
            "compute_type": self._compute.currentText(),
            "batch_size": self._batch.value(),
            "diarize": self._diarize.isChecked(),
            "defer_speakers_on_memory": self._defer_speakers.isChecked(),
            "archive_mode": self._archive_mode.isChecked(),
            **self._speakers.settings(),
            "hf_token": self._hf_token.text().strip(),
            "output_dir": self._output_dir.text(),
            "device": self._device.currentText(),
            "background_cpu": self._background_cpu.isChecked(),
            "cpu_threads": self._cpu_threads.value(),
            "retry_smaller_batch": self._retry_smaller_batch.isChecked(),
            "auto_batch": self._retry_smaller_batch.isChecked(),
        }
        # Keep the preset in sync: manual model/batch edits become "custom".
        data["preset"] = preset_from_config(data) or "custom"
        return data

    def save_config(self):
        # Merge into the existing file so unrelated keys (e.g. saved UI state
        # like the transcript/video splitter position) are not wiped out.
        data = {}
        try:
            data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except FileNotFoundError:
            pass
        if not isinstance(data, dict):
            raise ValueError("Формат существующего файла настроек не распознан.")
        data.update(self.get_config())
        atomic_write_json(CONFIG_PATH, data, indent=2)

    def _load_config(self):
        data = dict(DEFAULTS)
        if CONFIG_PATH.exists():
            try:
                data.update(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                pass
        self._apply_data(data)

    def _apply_data(self, data: dict):
        idx = self._model.findData(data.get("model", "large-v3"))
        if idx >= 0:
            self._model.setCurrentIndex(idx)
        load_language(self._lang, data.get("language", "ru"))
        self._batch.setValue(data.get("batch_size", 4))
        self._diarize.setChecked(data.get("diarize", True))
        self._archive_mode.setChecked(data.get("archive_mode") is True)
        self._speakers.load(data)
        self._defer_speakers.setChecked(data.get("defer_speakers_on_memory", True))
        self._sync_defer_speakers()
        self._hf_token.setText(data.get("hf_token", ""))
        self._output_dir.setText(data.get("output_dir", str(DEFAULT_OUTPUT)))
        idx = self._device.findText(data.get("device", "cuda"))
        if idx >= 0:
            self._device.setCurrentIndex(idx)
        self._cpu_threads.setValue(normalize_cpu_threads(data.get("cpu_threads")))
        self._background_cpu.setChecked(data.get("background_cpu") is True)
        self._compute.setCurrentText(data.get("compute_type", "float16"))
        self._sync_device_controls()
        self._retry_smaller_batch.setChecked(data.get("auto_batch", data.get("retry_smaller_batch")) is True)
