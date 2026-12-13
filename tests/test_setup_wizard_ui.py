"""Exercise the real Tk controls with isolated services and small offline packages."""

from contextlib import nullcontext
from pathlib import Path
import subprocess
import sys
import threading
import time
import tkinter as tk
from types import SimpleNamespace

import pytest

import setup_wizard_ui as ui
from setup_windows import SetupSpace
from tests.test_setup_windows import kit


@pytest.fixture(scope="module")
def interpreter():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def wizard(monkeypatch, tmp_path, interpreter):
    win = tk.Toplevel(interpreter)
    win.withdraw()
    monkeypatch.setattr(ui.engine, "full_space", lambda *_: SetupSpace(11*ui.GIB, 32*ui.GIB, 40*ui.GIB, 16*ui.GIB))
    monkeypatch.setattr(ui.engine, "cleanup_candidate", lambda *_: False)
    # These event/rendering tests use entirely synthetic services and target folders.
    # The multi-window and on-disk fixture tests below exercise the actual OS lock.
    monkeypatch.setattr(ui.engine, "install_lock", lambda _path: nullcontext())
    w = ui.SetupWizard(win, tmp_path, {})
    w.path.set(str(tmp_path / "Stenograff"))
    yield w
    if w.alive:
        w.close()
        if w.alive:
            wait(w, lambda: not w.alive)


def wait(w, condition):
    end = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < end, "Tk worker did not report its result"
        w.win.update()
        time.sleep(0.01)


def titlebar_close(wizard):
    """Deliver the same registered Tcl command as the native window manager."""
    callback = wizard.win.protocol("WM_DELETE_WINDOW")
    assert callback
    wizard.win.tk.call(callback)


def test_choose_parent_and_edit_full_path_dont_create_folders_before_install(interpreter, tmp_path, kit, monkeypatch):
    catalog, media = kit
    catalog["profiles"]["cuda"] = catalog["profiles"]["cpu"]
    parent = tmp_path / "Мои программы"
    parent.mkdir()
    suggested = parent / "Stenograff"
    target = tmp_path / "Другая папка" / "Тестовая версия"
    choices = []

    def choose_parent(**options):
        choices.append(options)
        return str(parent)

    monkeypatch.setattr(ui.filedialog, "askdirectory", choose_parent)
    win = tk.Toplevel(interpreter)
    win.withdraw()
    w = ui.SetupWizard(win, media, catalog)
    try:
        default_parent = Path("D:/") if Path("D:/").is_dir() else Path.home()
        assert Path(w.path.get()) == default_parent / "Stenograff"
        assert w.browse_btn.cget("text") == "Выбрать место…"

        w.browse_btn.invoke()
        wait(w, lambda: w.estimated_target == suggested and w.estimate is not None)
        assert choices[0]["mustexist"] is True
        assert Path(w.path.get()) == suggested
        assert "Папка будет создана после нажатия" in w.space_msg.cget("text")
        assert not suggested.exists()

        w.path_entry.delete(0, "end")
        w.path_entry.insert(0, str(target))
        wait(w, lambda: w.estimated_target == target and w.estimate is not None)
        assert not target.parent.exists()
        assert w.primary.cget("text") == "Скачать и установить"

        w.primary.invoke()
        wait(w, lambda: w.title.cget("text") == "Stenograff установлен")
        assert (target / ui.engine.STATE / "installed.json").is_file()
        assert not suggested.exists()
    finally:
        if w.alive:
            w.close()
            wait(w, lambda: not w.alive)


def test_preflight_blames_disk_and_rechecks_after_cleanup(wizard, monkeypatch):
    w = wizard
    monkeypatch.setattr(ui.engine, "full_space", lambda *_: SetupSpace(11*ui.GIB, 32*ui.GIB, 22*ui.GIB, 16*ui.GIB))
    wait(w, lambda: w.estimate is not None)
    assert "32,0 ГиБ" in w.values[1].cget("text")
    assert w.values[3].cget("text") == "≈ 16,0 ГиБ"
    assert "10,0 ГиБ" in w.space_msg.cget("text")
    assert w.primary.cget("text") == "Проверить место снова"
    assert w.target is None
    monkeypatch.setattr(ui.engine, "full_space", lambda *_: SetupSpace(11*ui.GIB, 32*ui.GIB, 40*ui.GIB, 16*ui.GIB))
    w.primary.invoke()
    wait(w, lambda: w.primary.cget("text") == "Скачать и установить")
    assert w.screen == "folder"


def test_continue_automatically_reclaims_interrupted_unpack(wizard, monkeypatch):
    w = wizard
    recovered = []
    monkeypatch.setattr(ui.engine, "full_space", lambda *_: SetupSpace(11*ui.GIB, 32*ui.GIB, 22*ui.GIB, 16*ui.GIB))
    monkeypatch.setattr(ui.engine, "has_interrupted_work", lambda *_: True)
    def recover(path, *_):
        recovered.append(path)
        return SetupSpace(11*ui.GIB, 32*ui.GIB, 40*ui.GIB, 16*ui.GIB)
    monkeypatch.setattr(ui.engine, "recover_space", recover)
    monkeypatch.setattr(ui.engine, "install_full", lambda target, *_: target)
    wait(w, lambda: w.estimate is not None)
    assert not recovered
    assert w.primary.cget("text") == "Продолжить загрузку"
    w.primary.invoke()
    wait(w, lambda: w.title.cget("text") == "Stenograff установлен")
    assert "≈ 16,0 ГиБ" in w.progress_msg.cget("text")
    assert recovered == [w.media / "Stenograff"]


def test_five_minutes_offline_offers_continue_or_cancel(wizard, monkeypatch):
    w = wizard
    requested = w.media / "Stenograff"
    actual = requested / ui.engine.STATE
    monkeypatch.setattr(ui.engine, "resolve_install_target", lambda path: actual if path == requested else path)
    remaining = set()
    def install(target, _catalog, _media, _notify, lock):
        assert target == actual
        lock(target / ui.engine.STATE / "install.lock")
        remaining.add(target)
        raise ui.engine.NetworkStall("Не удалось получить следующую часть файла.")
    monkeypatch.setattr(ui.engine, "install_full", install)
    monkeypatch.setattr(ui.engine, "cleanup_candidate", lambda path, _: path in remaining)
    confirmations = []
    def confirm(**kwargs):
        confirmations.append(kwargs)
        return len(confirmations) > 1
    monkeypatch.setattr(ui.messagebox, "askyesno", confirm)
    def discard(target, _catalog, _lock):
        remaining.remove(target)
        return True
    monkeypatch.setattr(ui.engine, "discard_failed_install", discard)
    wait(w, lambda: w.estimate is not None)
    w.primary.invoke()
    wait(w, lambda: not w.busy)
    assert "на паузе" in w.title.cget("text")
    assert "Пять минут" in w.lead.cget("text")
    assert "следующую часть" in w.progress_msg.cget("text")
    assert w.primary.cget("text") == "Продолжить загрузку"
    assert w.secondary.cget("text") == "Отменить установку"
    w.secondary.invoke()
    assert remaining == {actual} and w.screen == "load"
    assert str(actual) in confirmations[0]["message"]
    assert confirmations[0]["default"] == "no"
    assert "Журнал" in confirmations[0]["detail"]
    w.secondary.invoke()
    wait(w, lambda: w.screen == "folder" and w.estimate is not None)
    assert not remaining
    assert "удалены" in w.lead.cget("text")
    assert w.secondary.cget("text") == "Закрыть"
    assert w.primary.cget("text") == "Скачать и установить"


def test_reopened_folder_can_resume_and_survives_cleanup_failure(wizard, monkeypatch):
    w = wizard
    target = w.media / "Stenograff"
    monkeypatch.setattr(ui.engine, "cleanup_candidate", lambda path, _: path == target)
    monkeypatch.setattr(ui.messagebox, "askyesno", lambda **_: True)
    def locked(*_):
        raise ui.engine.SetupError("Другой мастер использует эту папку.")
    monkeypatch.setattr(ui.engine, "discard_failed_install", locked)
    wait(w, lambda: w.estimate is not None)
    assert w.primary.cget("text") == "Продолжить загрузку"
    assert w.secondary.cget("text") == "Отменить установку"
    w.secondary.invoke()
    wait(w, lambda: not w.busy and w.estimate is not None)
    assert "Другой мастер" in w.lead.cget("text")
    assert w.primary.cget("text") == "Продолжить загрузку"
    w.path.set(str(w.media / "Another"))
    assert w.secondary.cget("text") == "Закрыть"
    wait(w, lambda: w.estimate is not None)
    assert w.primary.cget("text") == "Скачать и установить"


def test_choice_of_old_path_does_not_finish_pending_cancel_until_continue(wizard, monkeypatch):
    w = wizard
    target = w.media / "Stenograff"
    pending = {target}
    def measure(path, *_):
        if path in pending:
            raise ui.engine.CancellationPending("Отмена прервалась.")
        return SetupSpace(17327, 20000, 33000, 15000)
    monkeypatch.setattr(ui.engine, "full_space", measure)
    monkeypatch.setattr(ui.engine, "cleanup_candidate", lambda path, _: path in pending)
    monkeypatch.setattr(ui.engine, "discard_failed_install", lambda path, *_: pending.remove(path) or True)
    monkeypatch.setattr(ui.messagebox, "askyesno", lambda **_: pytest.fail("Already confirmed cancellation"))
    wait(w, lambda: w.primary.cget("text") == "Продолжить")
    assert pending == {target} and w.secondary.cget("text") == "Закрыть"
    w.primary.invoke()
    wait(w, lambda: w.estimate is not None)
    assert not pending and w.primary.cget("text") == "Скачать и установить"
    assert w.values[0].cget("text") == "0,017 МиБ"


def test_fatal_error_reports_rollback_without_resuming_broken_attempt(wizard, monkeypatch):
    w = wizard
    def fatal(*_):
        raise ui.engine.FatalInstallError("Пакет повреждён. Файлы этой попытки удалены.")
    monkeypatch.setattr(ui.engine, "install_full", fatal)
    monkeypatch.setattr(ui.engine, "discard_failed_install", lambda *_: pytest.fail("Duplicate rollback"))
    wait(w, lambda: w.estimate is not None)
    w.primary.invoke()
    wait(w, lambda: not w.busy)
    assert "Пакет повреждён" in w.progress_msg.cget("text")
    assert w.primary.cget("text") == "К выбору папки"
    assert w.secondary.cget("text") == "Закрыть"
    w.primary.invoke()
    assert w.screen == "folder"


def test_close_during_confirmed_cancel_waits_for_cleanup(wizard, monkeypatch):
    w = wizard
    gate = threading.Event()
    finished = threading.Event()
    calls = []
    def discard(target, _catalog, _lock):
        calls.append(target)
        gate.wait(3)
        finished.set()
        return True
    monkeypatch.setattr(ui.engine, "cleanup_candidate", lambda *_: True)
    monkeypatch.setattr(ui.messagebox, "askyesno", lambda **_: True)
    monkeypatch.setattr(ui.engine, "discard_failed_install", discard)
    wait(w, lambda: w.estimate is not None)
    w.secondary.invoke()
    try:
        titlebar_close(w)
        titlebar_close(w)
        assert w.alive and w.busy
    finally:
        gate.set()
    wait(w, lambda: not w.alive)
    assert finished.is_set()
    assert calls == [w.media / "Stenograff"]


@pytest.mark.parametrize("when", ["active", "paused", "stalled", "error"])
def test_titlebar_removes_files_of_an_unfinished_install(interpreter, tmp_path, kit, monkeypatch, when):
    catalog, media = kit
    catalog["profiles"]["cuda"] = catalog["profiles"]["cpu"]
    target = tmp_path / "Stenograff"
    control = ui.engine.windows_long_path(target) / ui.engine.STATE
    cache = control / "downloads" / catalog["components"]["app"]["sha256"]
    partial = (control / "downloads" / catalog["components"]["cpu"]["sha256"]).with_suffix(".part")
    started = threading.Event()
    unpack = ui.engine.unpack_component

    def unpack_fixture(stage, key, item, source, downloads, report):
        if key != "cpu":
            return unpack(stage, key, item, source, downloads, report)
        cache.write_bytes((media / catalog["components"]["app"]["filename"]).read_bytes())
        partial.write_bytes((media / item["filename"]).read_bytes()[:12])
        started.set()
        if when == "stalled":
            raise ui.engine.NetworkStall("Тестовая пауза сети")
        if when == "error":
            raise ui.engine.SetupError("Тестовая ошибка записи")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            report("Загружаем тестовый пакет", 20)
            time.sleep(.01)
        raise AssertionError("install worker did not receive a stop request")

    monkeypatch.setattr(ui.engine, "unpack_component", unpack_fixture)
    monkeypatch.setattr(ui.messagebox, "askyesno", lambda **_: pytest.fail("Titlebar close is automatic"))
    win = tk.Toplevel(interpreter)
    win.withdraw()
    w = ui.SetupWizard(win, media, catalog)
    w.path.set(str(target))
    try:
        wait(w, lambda: w.estimate is not None)
        w.primary.invoke()
        wait(w, started.is_set)
        personal = target / "моя запись.wav"
        personal.write_bytes(b"keep")
        if when == "paused":
            w.secondary.invoke()
        if when != "active":
            wait(w, lambda: not w.busy)
            assert w.primary.cget("text") == "Продолжить загрузку"
        assert cache.is_file() and partial.is_file()
        assert (control / "ready/app/app.py").is_file()
        titlebar_close(w)
        titlebar_close(w)
        wait(w, lambda: not w.alive)
        assert personal.read_bytes() == b"keep"
        assert (control / "install.log").stat().st_size
        assert not any((control / name).exists() for name in
                       ("work", "ready", "stage", "progress.json", "discarding.json", "installed.json"))
        assert not cache.exists() and not partial.exists()
    finally:
        if w.alive:
            w.close()
            wait(w, lambda: not w.alive)


def test_second_window_cannot_discard_first_windows_paused_attempt(interpreter, tmp_path, kit, monkeypatch):
    catalog, media = kit
    catalog["profiles"]["cuda"] = catalog["profiles"]["cpu"]
    target = tmp_path / "Shared"
    started = threading.Event()
    unpack = ui.engine.unpack_component

    def unpack_fixture(stage, key, item, source, downloads, report):
        if key == "cpu" and not started.is_set():
            started.set()
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                report("Загружаем компонент", 20)
                time.sleep(.01)
            raise AssertionError("Expected the first window to pause")
        return unpack(stage, key, item, source, downloads, report)

    monkeypatch.setattr(ui.engine, "unpack_component", unpack_fixture)
    windows = []
    try:
        for _ in range(2):
            win = tk.Toplevel(interpreter)
            win.withdraw()
            wizard = ui.SetupWizard(win, media, catalog)
            windows.append(wizard)
            wizard.path.set(str(target))
            wait(wizard, lambda: wizard.estimate is not None)
        first, second = windows
        first.primary.invoke()
        wait(first, started.is_set)
        second.primary.invoke()
        wait(second, lambda: second.title.cget("text") == "Папка используется")
        first.secondary.invoke()
        wait(first, lambda: first.title.cget("text") == "Установка на паузе")
        assert first.session.owns(target) and not second.session.owns(target)
        with pytest.raises(ui.engine.InstallationInUse):
            ui.engine.discard_failed_install(target, catalog)
        with pytest.raises(ui.engine.InstallationInUse):
            ui.engine.install_full(target, catalog, media)
        # A newly reselected path must also stay protected in preflight.
        second.primary.invoke()
        wait(second, lambda: not second.space_pending)
        assert "другом окне" in second.space_msg.cget("text")
        assert second.unfinished_target is None
        titlebar_close(second)
        wait(second, lambda: not second.alive)
        assert (ui.engine.windows_long_path(target) / ui.engine.STATE / "ready/app/app.py").is_file()
        first.primary.invoke()
        wait(first, lambda: first.title.cget("text") == "Stenograff установлен")
    finally:
        for window in windows:
            if window.alive:
                titlebar_close(window)
                wait(window, lambda: not window.alive)


def test_new_window_can_resume_after_owner_process_exits(interpreter, tmp_path, kit):
    catalog, media = kit
    catalog["profiles"]["cuda"] = catalog["profiles"]["cpu"]
    target = tmp_path / "Recovery"
    def interrupt(label, _value):
        if label == "component:cpu:start":
            raise ui.Interrupted()
    with pytest.raises(ui.Interrupted):
        ui.engine.install_full(target, catalog, media, interrupt)
    lockpath = target / ui.engine.STATE / "install.lock"
    subprocess.run(
        [sys.executable, "-B", "-c",
         "import os,sys; from pathlib import Path; from setup_windows import InstallSession; "
         "s=InstallSession(); s.lock(Path(sys.argv[1])); os._exit(0)", str(lockpath)],
        cwd=Path(ui.engine.__file__).parent, check=True, timeout=10,
    )
    win = tk.Toplevel(interpreter)
    win.withdraw()
    w = ui.SetupWizard(win, media, catalog)
    try:
        w.path.set(str(target))
        wait(w, lambda: w.estimate is not None)
        assert w.session.owns(target)
        assert w.primary.cget("text") == "Продолжить загрузку"
        w.primary.invoke()
        wait(w, lambda: w.title.cget("text") == "Stenograff установлен")
    finally:
        titlebar_close(w)
        wait(w, lambda: not w.alive)


def test_close_uses_newly_selected_folder_even_before_space_estimate(wizard, monkeypatch):
    w = wizard
    old, new = w.media / "Stenograff", w.media / "Other"
    remaining = {old, new}
    monkeypatch.setattr(ui.engine, "cleanup_candidate", lambda path, _: path in remaining)
    monkeypatch.setattr(ui.engine, "discard_failed_install", lambda path, *_: remaining.remove(path) or True)
    wait(w, lambda: w.estimated_target == old)
    w.path.set(str(new))
    titlebar_close(w)
    wait(w, lambda: not w.alive)
    assert remaining == {old}


def test_close_on_empty_folder_preserves_previous_selection(wizard, monkeypatch):
    w = wizard
    old = w.media / "Stenograff"
    removed = []
    monkeypatch.setattr(ui.engine, "cleanup_candidate", lambda path, _: path == old)
    monkeypatch.setattr(ui.engine, "discard_failed_install", lambda path, _: removed.append(path) or True)
    wait(w, lambda: w.estimated_target == old)
    w.path.set(str(w.media / "Empty"))
    titlebar_close(w)
    wait(w, lambda: not w.alive)
    assert removed == []


def test_close_without_selecting_a_folder_leaves_old_attempt_alone(interpreter, tmp_path, monkeypatch):
    removed = []
    monkeypatch.setattr(ui.engine, "resolve_install_target", lambda _: tmp_path / "Previous")
    monkeypatch.setattr(ui.engine, "full_space", lambda *_: SetupSpace(1, 2, 3, 1))
    monkeypatch.setattr(ui.engine, "cleanup_candidate", lambda *_: True)
    monkeypatch.setattr(ui.engine, "discard_failed_install", lambda path, _: removed.append(path) or True)
    win = tk.Toplevel(interpreter)
    win.withdraw()
    w = ui.SetupWizard(win, tmp_path, {})
    wait(w, lambda: w.estimate is not None)
    titlebar_close(w)
    wait(w, lambda: not w.alive)
    assert not removed


def test_titlebar_cleanup_failure_is_visible_and_can_be_retried(wizard, monkeypatch):
    w = wizard
    calls = []
    def discard(path, _catalog, _lock):
        calls.append(path)
        if len(calls) == 1:
            raise PermissionError("test lock")
        return True
    monkeypatch.setattr(ui.engine, "cleanup_candidate", lambda *_: True)
    monkeypatch.setattr(ui.engine, "discard_failed_install", discard)
    wait(w, lambda: w.estimate is not None)
    titlebar_close(w)
    wait(w, lambda: w.primary.cget("text") == "Повторить очистку")
    assert w.alive
    assert "test lock" in w.lead.cget("text")
    w.primary.invoke()
    wait(w, lambda: not w.alive)
    assert calls == [w.media / "Stenograff"] * 2


def test_durable_pause_retry_and_continue_without_token(wizard, monkeypatch):
    w = wizard
    wait(w, lambda: w.estimate is not None)
    seen = []
    gate = threading.Event()
    def install(target, catalog, media, notify, lock):
        lock(target / ui.engine.STATE / "install.lock")
        seen.append(target)
        notify("component:runtime-cuda:start", 0)
        if len(seen) == 1:
            notify.download_progress(ui.engine.DownloadProgress(500, 1000, "downloading", 125))
            for _ in range(500):
                if gate.wait(.01):
                    break
                notify("Загружаем движок", 25)
        notify.download_progress(ui.engine.DownloadProgress(1000, 1000, "local", None))
        notify("component:runtime-cuda:done", 100)
        return target
    monkeypatch.setattr(ui.engine, "install_full", install)
    w.primary.invoke()
    try:
        wait(w, lambda: w.download_percent.cget("text") == "50 %")
        assert w.statuses[1].cget("text") == "Выполняется"
        assert "До конца загрузки около 3 мин" in w.download_note.cget("text")
        w.secondary.invoke()
        wait(w, lambda: not w.busy)
        assert w.primary.cget("text") == "Продолжить загрузку"
        assert w.download_bar["value"] == 50
        assert "приостановлена" in w.download_note.cget("text")
        assert "мин" not in w.download_note.cget("text")
        w.primary.invoke()
        assert w.download_bar["value"] == 50
        wait(w, lambda: w.primary.cget("text") == "Продолжить")
    finally:
        gate.set()
    assert len(seen) == 2 and seen[0] == seen[1]
    assert w.download_percent.cget("text") == "100 %"
    assert "Установка завершена" in w.download_note.cget("text")
    assert all(status.cget("text") == "Готово" for status in w.statuses)
    w.primary.invoke()
    assert w.screen == "speakers"
    assert w.primary.instate(["disabled"])
    launched = []
    monkeypatch.setattr(ui.engine, "launch_installed", launched.append)
    w.secondary.invoke()
    assert launched == [seen[0]]


@pytest.mark.parametrize(("checked", "continue_setup"), [(False, True), (True, False), (True, True)])
def test_desktop_shortcut_requires_checked_and_confirmed_installation(wizard, monkeypatch, checked, continue_setup):
    w = wizard
    target = Path(w.path.get())
    created = []
    monkeypatch.setattr(ui, "create_desktop_shortcut", created.append)
    monkeypatch.setattr(ui.engine, "complete_windows_registration", lambda *_: True)
    w.progress_screen()
    w._install_finished("done", target)
    assert not w.desktop_shortcut.get()
    if checked:
        w.shortcut_check.invoke()
    assert created == []

    if continue_setup:
        w.primary.invoke()
        wait(w, lambda: w.screen == "speakers")
    else:
        titlebar_close(w)
        wait(w, lambda: not w.alive)
    assert created == ([target] if checked and continue_setup else [])


def test_registration_can_be_retried_on_continue(wizard, monkeypatch):
    w = wizard
    attempts = []
    target = Path(w.path.get())

    def register(root, version):
        attempts.append(root)
        return len(attempts) > 1

    monkeypatch.setattr(ui.engine, "complete_windows_registration", register)
    w.progress_screen()
    w._install_finished("done", target)
    assert "список приложений" in w.integration_msg.cget("text")
    w.primary.invoke()
    assert w.screen == "speakers"
    assert attempts == [target, target]


@pytest.mark.parametrize(("received", "total", "phase", "eta", "status", "percent"), [
    (15, 4096, "downloading", None, "Оцениваем скорость", "0 %"),
    (901, 1000, "downloading", 30, "меньше минуты", "90 %"),
    (901, 1000, "downloading", 3900, "1 ч 5 мин", "90 %"),
    (901, 1000, "local", None, "Подготовка файлов на диске", "90 %"),
    (901, 1000, "waiting", None, "Ожидаем данные от сервера", "90 %"),
    (1000, 1000, "local", None, "Подготовка файлов на диске", "100 %"),
    (0, 0, "local", None, "Все файлы доступны локально", "100 %"),
])
def test_total_download_distinguishes_transfer_from_install(wizard, received, total, phase, eta, status, percent):
    w = wizard
    w.progress_screen()
    w._install_progress(ui.engine.DownloadProgress(received, total, phase, eta), 0)
    assert w.download_percent.cget("text") == percent
    note = w.download_note.cget("text")
    assert status in note
    if total:
        assert ui.transfer_progress(received, total, overall=True) in note
    assert " Б" not in note
    assert w.title.cget("text") == "Устанавливаем Stenograff"
    assert not w.diagnostic  # transfer updates never flood the details or hide the current component


def test_package_failure_keeps_the_cause_and_offers_the_log(wizard, monkeypatch):
    w = wizard
    detail = "Проверка компонентов завершилась ошибкой.\n" + "Processing wheel\n" * 100
    detail += "ERROR: could not write the file"
    def install(target, *_):
        control = target / ui.engine.STATE
        control.mkdir(parents=True)
        (control / "install.log").write_text(detail, encoding="utf-8")
        raise ui.engine.SetupError(detail)
    monkeypatch.setattr(ui.engine, "install_full", install)
    monkeypatch.setattr(ui.engine, "discard_failed_install", lambda *_: False)
    wait(w, lambda: w.estimate is not None)
    w.primary.invoke()
    wait(w, lambda: not w.busy)
    assert "could not write" in w.progress_msg.cget("text")
    assert "Processing wheel" not in w.progress_msg.cget("text")
    assert w.log_button.winfo_manager() == "pack"
    w.detail_btn.invoke()
    w.detail_btn.invoke()
    assert w.log_button.winfo_manager() == "pack"


@pytest.mark.parametrize("screen", ["complete", "speakers", "just_published"])
def test_titlebar_preserves_completed_installation(interpreter, tmp_path, kit, monkeypatch, screen):
    catalog, media = kit
    catalog["profiles"]["cuda"] = catalog["profiles"]["cpu"]
    target = tmp_path / "Installed"
    published = threading.Event()
    install = ui.engine.install_full

    def finish(*args):
        result = install(*args)
        published.set()
        return result

    monkeypatch.setattr(ui.engine, "install_full", finish)
    win = tk.Toplevel(interpreter)
    win.withdraw()
    w = ui.SetupWizard(win, media, catalog)
    w.path.set(str(target))
    try:
        wait(w, lambda: w.estimate is not None)
        w.primary.invoke()
        if screen == "just_published":
            # The worker has committed the installation but Tk hasn't drawn its success screen yet.
            assert published.wait(3)
            assert w.busy
        else:
            wait(w, lambda: not w.busy and w.title.cget("text") == "Stenograff установлен")
        if screen == "speakers":
            w.primary.invoke()
            assert w.screen == "speakers"
        receipt = target / ui.engine.STATE / "installed.json"
        saved_receipt = receipt.read_bytes()
        titlebar_close(w)
        wait(w, lambda: not w.alive)
        assert receipt.read_bytes() == saved_receipt
        assert (target / ui.engine.START).is_file()
        assert (target / "runtime/python.exe").read_text() == "cpu"
    finally:
        if w.alive:
            w.close()
            wait(w, lambda: not w.alive)


def test_paste_is_available_above_the_guide_in_a_small_window(wizard, monkeypatch):
    w = wizard
    wait(w, lambda: w.estimate is not None)
    w.win.attributes("-alpha", 0)
    w.win.geometry("590x390")
    w.win.deiconify()
    w.target = w.media
    w.speakers()
    w.win.update()
    field_bottom = w.secret.winfo_rooty() - w.viewport.winfo_rooty() + w.secret.winfo_height()
    assert 0 < field_bottom <= w.viewport.winfo_height()
    assert w.secret.instate(["!disabled"]) and w.paste.instate(["!disabled"])
    assert w.primary.instate(["disabled"])
    monkeypatch.setattr(w.win, "clipboard_get", lambda: "  demo-read-token\n")
    w.paste.invoke()
    assert w.token.get() == "demo-read-token"
    assert w.secret.cget("show") == "•" and w.primary.instate(["!disabled"])


def test_token_pastes_via_ctrl_v_and_right_click(wizard, monkeypatch):
    w = wizard
    wait(w, lambda: w.estimate is not None)
    w.win.attributes("-alpha", 0)
    w.win.deiconify()
    w.target = w.media
    w.speakers()
    w.win.update()
    w.secret.focus_force()
    w.win.update()

    monkeypatch.setattr(w.win, "clipboard_get", lambda: "  demo-read-token\n")
    if sys.platform == "win32":
        w.secret.event_generate("<Control-KeyPress>", keycode=0x56, when="now")
    else:
        w.secret.event_generate("<Control-KeyPress-v>", when="now")
    assert w.token.get() == "demo-read-token"
    assert w.primary.instate(["!disabled"]) and w.secret.cget("show") == "•"

    # Emulate the Windows keycode for the physical V under the Russian layout.
    monkeypatch.setattr(w.win, "clipboard_get", lambda: "another-demo-token")
    w.secret.selection_range(0, "end")
    assert w._token_shortcut(SimpleNamespace(keysym="Cyrillic_em", keycode=0x56)) == "break"
    assert w.token.get() == "another-demo-token"

    monkeypatch.setattr(w.win, "clipboard_get", lambda: "menu-demo-token")
    popup = []
    monkeypatch.setattr(w.token_menu, "tk_popup", lambda *position: popup.append(position))
    w.secret.selection_range(0, "end")
    w.secret.event_generate("<Button-3>", x=5, y=8)
    assert popup
    assert w.token_menu.entrycget(0, "label") == "Вставить"
    w.token_menu.invoke(0)
    assert w.token.get() == "menu-demo-token"
    w.secret.state(["disabled"])
    monkeypatch.setattr(w.win, "clipboard_get", lambda: pytest.fail("Disabled entry read the clipboard"))
    w.token_menu.invoke(0)
    assert w.token.get() == "menu-demo-token"


def test_speaker_guide_is_optional_and_shows_all_twenty_screens(wizard, monkeypatch):
    w = wizard
    wait(w, lambda: w.estimate is not None)
    w.win.attributes("-alpha", 0)
    w.win.geometry("590x390")
    w.win.deiconify()
    w.target = w.media
    w.speakers()
    w.win.update()

    assert not w.guide_panel.winfo_manager()
    assert len(w.guide) == 20
    opened = []
    monkeypatch.setattr(ui.webbrowser, "open", opened.append)
    w.token_link.invoke()
    assert opened == [ui.engine.TOKENS]
    assert not w.guide_panel.winfo_manager()

    w.guide_toggle.invoke()
    assert w.guide_prev.instate(["disabled"])
    w.guide_next.invoke()
    w.guide_prev.invoke()
    for i, step in enumerate(w.guide, 1):
        w.win.update()
        assert w.guide_counter.cget("text") == f"{i} из 20"
        assert w.guide_title.cget("text") == step["title"]
        assert w.guide_original is not None
        canvas_items = w.guide_canvas.find_all()
        assert w.guide_canvas.type(canvas_items[0]) == "image"
        if step.get("color") == "accent":
            assert w.guide_canvas.itemcget(canvas_items[-1], "outline") == "#9ac0ff"
        w.guide_next.invoke()
    assert not w.guide_panel.winfo_manager()


def test_speaker_token_error_download_and_success(wizard, monkeypatch):
    w = wizard
    wait(w, lambda: w.estimate is not None)
    w.target = w.media
    w.speakers()
    w.token.set("fake-example")
    def fail(_root, token, _report, _lock):
        raise ui.engine.SetupError("Недостаточно прав " + token)
    monkeypatch.setattr(ui.engine, "connect_speakers", fail)
    w.primary.invoke()
    wait(w, lambda: not w.busy)
    assert "fake-example" not in w.speaker_msg.cget("text")
    assert w.primary.instate(["!disabled"]) and w.secondary.instate(["!disabled"])
    assert w.secret.instate(["!disabled"]) and w.paste.instate(["!disabled"])
    done = threading.Event()
    def finish(_root, token, report, _lock):
        assert token == "fake-example"
        report("Доступ подтверждён. Загружаем модель спикеров…", 0)
        done.wait(3)
    monkeypatch.setattr(ui.engine, "connect_speakers", finish)
    w.primary.invoke()
    try:
        wait(w, lambda: w.secret_state == "downloading")
        assert "Загружаем модель" in w.title.cget("text")
        assert w.secret.instate(["disabled"]) and w.paste.instate(["disabled"])
    finally:
        done.set()
    wait(w, lambda: w.secret_state == "ready")
    assert not w.token.get()
    assert w.primary.cget("text") == "Открыть Stenograff"


def test_optional_model_can_be_deferred_during_download(wizard, monkeypatch):
    w = wizard
    wait(w, lambda: w.estimate is not None)
    w.target = w.media
    w.speakers()
    launched = []
    def downloading(root, _token, notify, lock):
        lock(root / ui.engine.STATE / "install.lock")
        for i in range(500):
            notify("Загружаем модель спикеров…", i % 100)
            time.sleep(.005)
    monkeypatch.setattr(ui.engine, "connect_speakers", downloading)
    monkeypatch.setattr(ui.engine, "launch_installed", launched.append)
    w.token.set("fake-example")
    w.primary.invoke()
    wait(w, lambda: w.secret_state == "downloading")
    w.secondary.invoke()
    wait(w, lambda: not w.alive)
    assert launched == [w.target]


def test_titlebar_waits_for_optional_download_and_discards_only_its_files(wizard, monkeypatch):
    w = wizard
    installed = w.media / "Installed"
    wait(w, lambda: w.estimate is not None)
    w.target = installed
    w.speakers()
    stopped = threading.Event()
    cleaned = []
    def downloading(root, _token, notify, lock):
        lock(root / ui.engine.STATE / "install.lock")
        try:
            for _ in range(500):
                notify("Загружаем модель спикеров…", 25)
                time.sleep(.01)
        finally:
            stopped.set()
    def cleanup_speakers(root, _lock):
        assert stopped.is_set()
        cleaned.append(root)
    monkeypatch.setattr(ui.engine, "connect_speakers", downloading)
    monkeypatch.setattr(ui.engine, "discard_unfinished_speakers", cleanup_speakers)
    monkeypatch.setattr(ui.engine, "discard_failed_install", lambda *_: pytest.fail("Published app"))
    w.token.set("fake-example")
    w.primary.invoke()
    wait(w, lambda: w.secret_state == "downloading")
    titlebar_close(w)
    wait(w, lambda: not w.alive)
    assert cleaned == [installed]
