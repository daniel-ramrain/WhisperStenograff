"""Stenograff — entry point."""

import sys
import os
import logging
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Media backend note: we use Qt's default (ffmpeg) backend because it actually
# renders video in QVideoWidget — the Windows (Media Foundation) backend shows a
# black frame in PySide6 6.11. The earlier crash (ffmpegmediaplugin.dll access
# violation) was triggered by the duration probe spawning several QMediaPlayers
# at once on add; that probe now uses ffprobe (a subprocess), so the single
# preview player on the ffmpeg backend is safe.

import paths  # noqa: F401  # redirect model caches into the project folder

from ui.app_logging import install_action_logging, setup_logging, install_qt_message_handler

LOG_FILE = setup_logging()
logger = logging.getLogger(__name__)

from PySide6.QtCore import Qt, QLockFile
from PySide6.QtWidgets import QApplication, QSplashScreen
from PySide6.QtGui import QIcon, QPixmap, QColor

from ui.styles import DARK_THEME

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
APP_ICON = ROOT / "assets" / "app.ico"
SPLASH_IMG = ROOT / "logo_stenograf.png"
# Each portable installation guards its own queue and recording cards.
_LOCK_PATH = ROOT / "tmp" / "whisperstenograff.lock"
# Module-level reference so the lock is held for the whole app lifetime.
_instance_lock: QLockFile | None = None


def _set_windows_app_id():
    """Make Windows show our taskbar icon instead of the generic Python one."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "Stenograff.App"
        )
    except Exception:
        pass


def _log_hardware_and_recommendation():
    """Log a full environment snapshot + a soft hint if the config looks risky."""
    try:
        from ui.diagnostics import collect_environment_text
        logger.info("Окружение:\n%s", collect_environment_text())
    except Exception as exc:
        logger.debug("Не удалось собрать окружение: %s", exc)

    try:
        import json
        from ui.hardware import get_memory_info, assess_config, format_memory_summary

        mem = get_memory_info()
        logger.info("Память: %s", format_memory_summary(mem))
        if CONFIG_PATH.exists():
            cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            rec = assess_config(cfg, mem)
            if not rec.fits:
                logger.warning(
                    "Оценка до добавления записей: нужно ≈%.1f ГБ, доступно с резервом ≈%.1f ГБ. "
                    "Очередь перепроверит память для каждого файла.",
                    rec.needed_gb, rec.budget_gb,
                )
    except Exception as exc:
        logger.debug("Не удалось оценить оборудование: %s", exc)


def _acquire_single_instance() -> bool:
    """Return True if we got the lock; False if another copy is already running.

    Only one process should own this installation's queue and model sessions.
    """
    global _instance_lock
    lock = QLockFile(str(_LOCK_PATH))
    lock.setStaleLockTime(120_000)  # treat a >2 min old lock as a dead instance
    if not lock.tryLock(50):
        return False
    _instance_lock = lock
    return True


def _make_splash() -> QSplashScreen:
    """A small 'loading…' window so the user gets instant feedback."""
    if SPLASH_IMG.exists():
        pix = QPixmap(str(SPLASH_IMG)).scaled(
            480, 300, Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
    else:
        pix = QPixmap(480, 220)
        pix.fill(QColor("#181825"))
    splash = QSplashScreen(pix)
    splash.showMessage(
        "Открываем Stenograff…",
        Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter,
        QColor("#cdd6f4"),
    )
    return splash


def main():
    logger.info(f"Запуск приложения, лог: {LOG_FILE}")

    _set_windows_app_id()

    app = QApplication(sys.argv)
    install_action_logging(app)
    install_qt_message_handler()
    app.setApplicationName("Stenograff")
    app.setApplicationVersion("1.7.1")
    app.setStyle("Fusion")
    app.setStyleSheet(DARK_THEME)
    if APP_ICON.exists():
        app.setWindowIcon(QIcon(str(APP_ICON)))

    if not _acquire_single_instance():
        from PySide6.QtWidgets import QMessageBox
        logger.warning("Обнаружен уже запущенный экземпляр — выход")
        QMessageBox.information(
            None, "Stenograff уже запущен",
            "Программа уже работает (или ещё загружается).\n\n"
            "Проверьте панель задач — запуск может занять до минуты. "
            "Не запускайте несколько копий: каждая занимает несколько ГБ "
            "памяти.",
        )
        sys.exit(0)

    if (ROOT / ".whisperstenograff-setup" / "uninstalling.json").exists():
        from PySide6.QtWidgets import QMessageBox
        QMessageBox.information(None, "Удаление Stenograff", "Сначала завершите удаление через настройки Windows.")
        sys.exit(0)

    splash = _make_splash()
    splash.show()
    app.processEvents()

    if not CONFIG_PATH.exists():
        from ui.hardware import cuda_device_available
        from ui.queue_state import atomic_write_json
        from ui.settings_dialog import DEFAULTS

        initial = dict(DEFAULTS)
        if not cuda_device_available():
            initial.update(device="cpu", compute_type="int8")
        try:
            atomic_write_json(CONFIG_PATH, initial, indent=2)
        except OSError as exc:
            logger.warning("Не удалось сохранить начальные параметры: %s", exc)
        logger.info("Первый запуск · открываем экран добавления записей")

    _log_hardware_and_recommendation()

    try:
        from ui.main_window import MainWindow
        window = MainWindow()
    except (OSError, MemoryError, ImportError) as exc:
        splash.close()
        _show_startup_failure(exc)
        sys.exit(1)

    window.show()
    window.raise_()
    window.activateWindow()
    splash.finish(window)
    logger.info("Главное окно открыто")

    exit_code = app.exec()
    logger.info(f"Приложение закрыто (код {exit_code})")
    sys.exit(exit_code)


def _show_startup_failure(exc: BaseException):
    """Explain common startup failures (low RAM / small page file) clearly."""
    from PySide6.QtWidgets import QMessageBox

    logger.error("Не удалось запустить приложение: %s", exc, exc_info=True)
    text = f"{type(exc).__name__}: {exc}".lower()

    page_file = ("1455" in text or "paging file" in text
                 or "файл подкачки" in text or "commitment limit" in text)
    if page_file or isinstance(exc, MemoryError):
        msg = (
            "Не хватило памяти для загрузки библиотек (PyTorch/CUDA).\n\n"
            "Сейчас на компьютере мало свободной оперативной памяти, а файл "
            "подкачки Windows слишком мал.\n\n"
            "Как починить:\n"
            "  1. Закройте лишние программы (браузер с вкладками, игры и т.п.).\n"
            "  2. Увеличьте файл подкачки Windows:\n"
            "     Параметры → Система → О системе → Дополнительные параметры "
            "системы → «Быстродействие» → Параметры → вкладка "
            "«Дополнительно» → Виртуальная память → Изменить.\n"
            "     Снимите «Автоматически», задайте размер вручную "
            "(например, 8192–16384 МБ) и перезагрузите компьютер.\n"
            "  3. Запустите программу снова.\n\n"
            "Подробности — в logs/crash.log."
        )
        title = "Недостаточно памяти для запуска"
    else:
        msg = (
            "Не удалось загрузить компоненты приложения.\n\n"
            f"{type(exc).__name__}: {exc}\n\n"
            "Подробности — в logs/crash.log."
        )
        title = "Ошибка запуска"

    try:
        QMessageBox.critical(None, title, msg)
    except Exception:
        print(msg)


if __name__ == "__main__":
    main()
