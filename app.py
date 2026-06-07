"""WhisperStenograff — entry point."""

import sys
import os
import logging
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import paths  # noqa: F401  # redirect model caches into the project folder

from ui.app_logging import setup_logging

LOG_FILE = setup_logging()
logger = logging.getLogger(__name__)

from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QIcon

from ui.styles import DARK_THEME

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
APP_ICON = ROOT / "assets" / "app.ico"


def _set_windows_app_id():
    """Make Windows show our taskbar icon instead of the generic Python one."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "WhisperStenograff.App"
        )
    except Exception:
        pass


def main():
    logger.info(f"Запуск приложения, лог: {LOG_FILE}")

    _set_windows_app_id()

    app = QApplication(sys.argv)
    app.setApplicationName("WhisperStenograff")
    app.setStyle("Fusion")
    app.setStyleSheet(DARK_THEME)
    if APP_ICON.exists():
        app.setWindowIcon(QIcon(str(APP_ICON)))

    if not CONFIG_PATH.exists():
        logger.info("config.json не найден — запуск мастера настройки")
        from ui.setup_wizard import SetupWizard
        wizard = SetupWizard()
        result = wizard.exec()
        if result:
            wizard.save_config()
            logger.info("Мастер настройки завершён, конфигурация сохранена")
        else:
            logger.info("Мастер настройки отменён, выход")
            sys.exit(0)

    from ui.main_window import MainWindow
    window = MainWindow()
    window.show()
    logger.info("Главное окно открыто")

    exit_code = app.exec()
    logger.info(f"Приложение закрыто (код {exit_code})")
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
