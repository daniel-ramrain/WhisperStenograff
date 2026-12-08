"""First-run Setup Wizard for WhisperStenograff."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWidgets import (
    QWizard, QWizardPage, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton,
    QFileDialog, QMessageBox,
)

from ui.settings_controls import WheelSafeComboBox, WheelSafeSpinBox

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "output"


def _link(url: str, text: str) -> str:
    return f'<a href="{url}" style="color: #89b4fa;">{text}</a>'


class TokenPage(QWizardPage):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setTitle("Токен HuggingFace")
        self.setSubTitle(
            "Для разделения по спикерам нужен бесплатный токен HuggingFace."
        )

        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        link1 = _link("https://huggingface.co/join", "Создайте аккаунт HuggingFace")
        link2 = _link(
            "https://huggingface.co/pyannote/speaker-diarization-community-1",
            "Примите условия модели",
        )
        link3 = _link(
            "https://huggingface.co/settings/tokens", "Создайте токен доступа"
        )
        steps = QLabel(
            "<b>Следуйте инструкции:</b><br><br>"
            f"1. {link1} (или войдите, если есть)<br><br>"
            f"2. {link2} — нажмите <b>Agree</b> на странице<br><br>"
            f"3. {link3} — тип <b>Read</b>, скопируйте <code>hf_...</code><br><br>"
            "4. Вставьте токен ниже:"
        )
        steps.setOpenExternalLinks(True)
        steps.setWordWrap(True)
        layout.addWidget(steps)

        row = QHBoxLayout()
        row.addWidget(QLabel("Токен:"))
        self._token = QLineEdit()
        self._token.setPlaceholderText("hf_...")
        self._token.setMinimumWidth(350)
        self.registerField("hf_token*", self._token)
        row.addWidget(self._token)
        layout.addLayout(row)

        skip_label = QLabel(
            '<span style="color: #6c7086; font-size: 11px;">'
            "Этот шаг можно пропустить и добавить токен позже в Настройках. "
            "Без него разделение по спикерам не будет работать.</span>"
        )
        skip_label.setWordWrap(True)
        layout.addWidget(skip_label)
        layout.addStretch()

    def isComplete(self) -> bool:
        return True


class ModelPage(QWizardPage):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setTitle("Модель и производительность")
        self.setSubTitle("Выберите модель и параметры транскрибации.")

        layout = QVBoxLayout(self)
        layout.setSpacing(14)

        row = QHBoxLayout()
        row.addWidget(QLabel("Модель:"))
        self._model = WheelSafeComboBox()
        self._model.addItems(["large-v3", "large-v3-turbo", "medium", "small", "base", "tiny"])
        row.addWidget(self._model)
        layout.addLayout(row)

        model_desc = QLabel(
            '<span style="color: #a6adc8; font-size: 11px;">'
            "<b>large-v3</b> — лучшая точность, ~5 ГБ VRAM, медленнее<br>"
            "<b>large-v3-turbo</b> — отличная точность, в 3-4х быстрее<br>"
            "<b>medium</b> — хорошее качество, меньше памяти<br>"
            "<b>small / base / tiny</b> — быстро, но менее точно"
            "</span>"
        )
        model_desc.setWordWrap(True)
        layout.addWidget(model_desc)

        row = QHBoxLayout()
        row.addWidget(QLabel("Язык:"))
        self._lang = WheelSafeComboBox()
        self._lang.addItems(["ru", "en", "de", "fr", "es", "zh", "ja", "ko", "uk", "ar"])
        self._lang.setEditable(True)
        row.addWidget(self._lang)
        layout.addLayout(row)

        row = QHBoxLayout()
        row.addWidget(QLabel("Точность:"))
        self._compute = WheelSafeComboBox()
        self._compute.addItems(["float16", "int8", "float32"])
        row.addWidget(self._compute)
        layout.addLayout(row)

        prec_desc = QLabel(
            '<span style="color: #a6adc8; font-size: 11px;">'
            "<b>float16</b> — рекомендуется для GPU (баланс скорости и качества)<br>"
            "<b>int8</b> — меньше памяти, чуть ниже качество<br>"
            "<b>float32</b> — для CPU или максимальной точности"
            "</span>"
        )
        prec_desc.setWordWrap(True)
        layout.addWidget(prec_desc)

        row = QHBoxLayout()
        row.addWidget(QLabel("Размер батча:"))
        self._batch = WheelSafeSpinBox()
        self._batch.setRange(1, 32)
        self._batch.setValue(4)
        row.addWidget(self._batch)
        layout.addLayout(row)

        batch_desc = QLabel(
            '<span style="color: #a6adc8; font-size: 11px;">'
            "Больше = быстрее, но требует больше памяти. "
            "Установите <b>1</b>, если не хватает видеопамяти.</span>"
        )
        batch_desc.setWordWrap(True)
        layout.addWidget(batch_desc)
        layout.addStretch()

    @property
    def model(self) -> str:
        return self._model.currentText()

    @property
    def language(self) -> str:
        return self._lang.currentText()

    @property
    def compute_type(self) -> str:
        return self._compute.currentText()

    @property
    def batch_size(self) -> int:
        return self._batch.value()


class OutputPage(QWizardPage):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setTitle("Папка результатов")
        self.setSubTitle("Выберите, куда сохранять результаты транскрибации.")

        layout = QVBoxLayout(self)
        layout.setSpacing(14)

        row = QHBoxLayout()
        self._output = QLineEdit()
        self._output.setText(str(DEFAULT_OUTPUT))
        row.addWidget(self._output)
        browse = QPushButton("Обзор...")
        browse.clicked.connect(self._browse)
        row.addWidget(browse)
        layout.addLayout(row)

        info = QLabel(
            '<span style="color: #a6adc8; font-size: 11px;">'
            "Результаты будут сохранены в форматах TXT, SRT, DOCX и JSON. "
            "Это можно изменить позже в Настройках.</span>"
        )
        info.setWordWrap(True)
        layout.addWidget(info)
        layout.addStretch()

    @property
    def output_dir(self) -> str:
        return self._output.text()

    def _browse(self):
        path = QFileDialog.getExistingDirectory(
            self, "Выберите папку", self._output.text()
        )
        if path:
            self._output.setText(path)


class SetupWizard(QWizard):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("WhisperStenograff — Настройка")
        self.setMinimumSize(600, 500)
        self.setWizardStyle(QWizard.WizardStyle.ModernStyle)

        self._token_page = TokenPage()
        self._model_page = ModelPage()
        self._output_page = OutputPage()

        self.addPage(self._token_page)
        self.addPage(self._model_page)
        self.addPage(self._output_page)

        self.setButtonText(QWizard.WizardButton.NextButton, "Далее >")
        self.setButtonText(QWizard.WizardButton.BackButton, "< Назад")
        self.setButtonText(QWizard.WizardButton.CancelButton, "Отмена")
        self.setButtonText(
            QWizard.WizardButton.FinishButton, "Сохранить и запустить"
        )

    def get_config(self) -> dict:
        return {
            "hf_token": self.field("hf_token") or "",
            "model": self._model_page.model,
            "language": self._model_page.language,
            "compute_type": self._model_page.compute_type,
            "batch_size": self._model_page.batch_size,
            "diarize": True,
            "speakers": 0,
            "output_dir": self._output_page.output_dir,
        }

    def save_config(self):
        data = self.get_config()
        Path(data["output_dir"]).mkdir(parents=True, exist_ok=True)
        CONFIG_PATH.write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
