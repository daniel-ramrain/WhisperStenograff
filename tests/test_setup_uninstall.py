"""Exercise uninstall ownership and retries in temporary directories only."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import setup_uninstall as uninstall
from setup_lock import InstallationInUse, SetupError, install_lock
from windows_paths import windows_long_path


def make_file(path, data="data"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data, encoding="utf-8")
    return path


def record_inventory(root, files, dirs):
    return make_file(root / uninstall.STATE / uninstall.INVENTORY, json.dumps({
        "schema": 1, "root": str(root), "files": files, "dirs": dirs,
    }))


@pytest.fixture
def installed(tmp_path):
    root = tmp_path / "Установка Stenograff"
    control = root / uninstall.STATE
    make_file(control / "owner", uninstall.OWNER)
    make_file(control / "installed.json", '{"edition":"full"}')
    files = [uninstall.UNINSTALL_EXE, "app.py", "runtime/pythonw.exe", "models-cache/whisper/model.bin"]
    dirs = ["runtime", "models-cache", "models-cache/whisper"]
    for path in files:
        make_file(root / path)
    record_inventory(root, files, dirs)
    return root


def test_removes_only_inventoried_files_and_leaves_playback_sources(installed, tmp_path):
    keep = [make_file(installed / name) for name in (
        "config.json", "tmp/queue.json", "result-state/versions/history.json", "output/Интервью.txt",
        "Запись.mp4", "runtime/Внутри.wav", "models-cache/whisper/личный файл.txt",
    )]
    keep.append(make_file(tmp_path / "Вне установки.wav"))
    adjacent = make_file(tmp_path / "Другой Stenograff" / uninstall.UNINSTALL_EXE)
    callbacks = []

    uninstall.remove_installation(installed, remove_integration=callbacks.append)

    assert callbacks == [installed]
    assert all(path.read_text(encoding="utf-8") == "data" for path in (*keep, adjacent))
    control = installed / uninstall.STATE
    assert json.loads((control / uninstall.COMPLETED).read_text(encoding="utf-8")) == {
        "schema": 1, "root": str(installed),
    }
    assert all(not (control / path).exists() for path in ("installed.json", uninstall.INVENTORY, uninstall.IN_PROGRESS))
    assert (control / "owner").is_file()
    assert (control / "install.lock").is_file()
    assert not (installed / "app.py").exists()
    assert not (installed / "runtime/pythonw.exe").exists()
    assert not (installed / "models-cache/whisper/model.bin").exists()
    assert not (installed / uninstall.UNINSTALL_EXE).exists()


def test_full_removal_clears_the_owned_folder_and_temporary_metadata(installed):
    control = installed / uninstall.STATE
    for path in ("config.json", "tmp/queue.json", "logs/app.log.1", "result-state/" + "a" * 64 + ".json",
                 "models-cache/matplotlib/fontlist-v390.json"):
        make_file(installed / path, "{}")
    make_file(control / "install.log")
    make_file(control / "downloads" / ("a" * 64 + ".part"))
    (control / "inventory").mkdir()
    callbacks = []

    assert uninstall.remove_installation(installed, purge_data=True, remove_integration=callbacks.append)
    assert callbacks == [installed]
    assert not installed.exists()


def test_full_removal_preserves_recordings_and_foreign_files(installed, tmp_path):
    keep = [make_file(installed / name) for name in (
        "runtime/Внутри.wav", "output/Мои заметки.txt", "result-state/Запись.mp4",
        "models-cache/whisper/личный файл.txt",
    )]
    keep.append(make_file(tmp_path / "Соседняя установка" / "config.json"))
    gone = make_file(installed / "config.json", "{}")

    assert not uninstall.remove_installation(installed, purge_data=True, remove_integration=lambda root: None)
    assert all(path.read_text(encoding="utf-8") == "data" for path in keep)
    assert not gone.exists()
    assert not (installed / uninstall.STATE).exists()
    assert not (installed / uninstall.UNINSTALL_EXE).exists()


@pytest.mark.parametrize("at_parent", [False, True])
@pytest.mark.parametrize("purge_data", [False, True])
def test_repository_folders_are_never_removed(installed, at_parent, purge_data):
    protected = installed.parent if at_parent else installed
    make_file(protected / ".git", "gitdir: some-worktree")
    with pytest.raises(SetupError, match="Git-репозитория"):
        uninstall.remove_installation(installed, purge_data=purge_data,
                                       remove_integration=lambda root: pytest.fail("unexpected cleanup"))
    assert (installed / "app.py").is_file()
    assert (installed / uninstall.UNINSTALL_EXE).is_file()
    assert (protected / ".git").is_file()


@pytest.mark.parametrize("mode, answer, expected", [
    ("ordinary", None, False), ("full", True, True), ("full", False, None), ("cancel", None, None),
])
def test_removal_dialog_requires_a_separate_confirmation_for_full_cleanup(tmp_path, monkeypatch, mode, answer, expected):
    import tkinter as tk
    from tkinter import messagebox, ttk

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    root.withdraw()
    prompts = []
    location = tmp_path / "Папка установки"

    def ask(title, text, **options):
        prompts.append((title, text, options["default"]))
        return answer

    def widgets(parent):
        for child in parent.winfo_children():
            yield child
            yield from widgets(child)

    def act():
        controls = list(widgets(root))
        checkbox = next(widget for widget in controls if isinstance(widget, ttk.Checkbutton))
        assert not checkbox.instate(["selected"])
        if mode == "full":
            checkbox.invoke()
        button = "Отмена" if mode == "cancel" else "Удалить"
        next(widget for widget in controls if isinstance(widget, ttk.Button) and widget.cget("text") == button).invoke()

    monkeypatch.setattr(messagebox, "askyesno", ask)
    monkeypatch.setattr(root, "deiconify", lambda: None)
    monkeypatch.setattr(root, "mainloop", act)
    try:
        assert uninstall._confirm_removal(root, location) is expected
        if mode == "full":
            (title, text, default), = prompts
            assert "локальные данные" in title
            assert str(location) in text and default == messagebox.NO
        else:
            assert not prompts
    finally:
        root.destroy()


@pytest.mark.parametrize("bad", [
    "../Вне.wav", "/D:/Вне.wav", "D:/Вне.wav", "runtime/../Вне.wav", "runtime\\файл", "runtime/CON.txt",
    "runtime/запись:поток", "runtime/папка.", "runtime/папка ", "tmp/queue.json", "result-state/editor.json",
    "CONFIG.JSON", ".git/config", "output/Экспорт.txt", uninstall.STATE + "/owner",
])
def test_unsafe_inventory_fails_before_deletion(installed, bad):
    record_inventory(installed, ["app.py", uninstall.UNINSTALL_EXE, bad], [])
    with pytest.raises(SetupError, match="небезопасный путь"):
        uninstall.remove_installation(installed, remove_integration=lambda root: pytest.fail("unexpected cleanup"))
    assert (installed / "app.py").is_file()
    assert (installed / uninstall.UNINSTALL_EXE).is_file()
    assert not (installed / uninstall.STATE / uninstall.IN_PROGRESS).exists()


def test_receipt_must_belong_to_exact_installation(installed, tmp_path):
    other = tmp_path / "Соседняя папка"
    receipt = installed / uninstall.STATE / uninstall.INVENTORY
    data = json.loads(receipt.read_text(encoding="utf-8"))
    data["root"] = str(other)
    receipt.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SetupError, match="не относится"):
        uninstall.remove_installation(installed, remove_integration=lambda root: pytest.fail("unexpected cleanup"))
    assert (installed / "app.py").is_file()


def test_reparse_directory_is_refused_before_any_file_removal(installed, monkeypatch):
    actual = Path.lstat
    junction = windows_long_path(installed / "runtime")

    def fake_lstat(path):
        entry = actual(path)
        if path == junction:
            return SimpleNamespace(st_mode=entry.st_mode, st_file_attributes=1024)
        return entry

    monkeypatch.setattr(Path, "lstat", fake_lstat)
    with pytest.raises(SetupError, match="Обнаружена ссылка"):
        uninstall.remove_installation(installed, remove_integration=lambda root: pytest.fail("unexpected cleanup"))
    assert (installed / "app.py").is_file()
    assert (installed / "runtime/pythonw.exe").is_file()


def test_removal_waits_for_same_installation_lock(installed):
    control = installed / uninstall.STATE
    with install_lock(windows_long_path(control / "install.lock")):
        with pytest.raises(InstallationInUse):
            uninstall.remove_installation(installed, remove_integration=lambda root: pytest.fail("unexpected cleanup"))
    assert (installed / "app.py").is_file()
    assert not (control / uninstall.IN_PROGRESS).exists()


def test_active_app_leaves_installation_usable(installed, monkeypatch):
    control = installed / uninstall.STATE
    make_file(installed / "tmp/whisperstenograff.lock", "123\npythonw.exe\n")

    def active(pid, root):
        assert pid == 123 and root == installed
        assert (control / uninstall.IN_PROGRESS).is_file()
        return True

    monkeypatch.setattr(uninstall, "_is_app_process", active)
    with pytest.raises(SetupError, match="Закройте Stenograff"):
        uninstall.remove_installation(installed, remove_integration=lambda root: pytest.fail("unexpected cleanup"))
    assert (installed / "app.py").is_file()
    assert not (control / uninstall.IN_PROGRESS).exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows process identity")
def test_stale_app_lock_does_not_prevent_removal(installed, monkeypatch):
    lock = make_file(installed / "tmp/whisperstenograff.lock", "123\npythonw.exe\n")
    monkeypatch.setattr(uninstall, "_is_app_process", lambda pid, root: False)
    uninstall.remove_installation(installed, remove_integration=lambda root: None)
    assert lock.is_file()
    assert not (installed / "app.py").exists()


def test_locked_payload_preserves_ledger_and_uninstaller_for_retry(installed, monkeypatch):
    actual = Path.unlink
    locked = windows_long_path(installed / "runtime/pythonw.exe")
    control = installed / uninstall.STATE

    def block(path, *args, **kwargs):
        if path == locked:
            raise PermissionError("locked by another process")
        return actual(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", block)
        with pytest.raises(PermissionError, match="locked"):
            uninstall.remove_installation(installed, remove_integration=lambda root: pytest.fail("unexpected cleanup"))
    assert (installed / uninstall.UNINSTALL_EXE).is_file()
    assert not (installed / "app.py").exists()
    assert (control / uninstall.INVENTORY).is_file()
    assert (control / uninstall.IN_PROGRESS).is_file()
    assert not (control / uninstall.COMPLETED).exists()
    uninstall.remove_installation(installed, remove_integration=lambda root: None)
    assert not (installed / "runtime").exists()
    assert not (installed / uninstall.UNINSTALL_EXE).exists()


def test_windows_integration_failure_keeps_uninstaller_available(installed):
    control = installed / uninstall.STATE

    def broken(root):
        raise PermissionError("registry access denied")

    with pytest.raises(PermissionError, match="registry access denied"):
        uninstall.remove_installation(installed, remove_integration=broken)
    assert (installed / uninstall.UNINSTALL_EXE).is_file()
    assert (control / uninstall.INVENTORY).is_file()
    assert (control / uninstall.IN_PROGRESS).is_file()
    assert not (control / uninstall.COMPLETED).exists()
    uninstall.remove_installation(installed, remove_integration=lambda root: None)
    assert not (installed / uninstall.UNINSTALL_EXE).exists()


def test_finalization_can_retry_after_receipts_were_removed(installed, monkeypatch):
    control = installed / uninstall.STATE

    def blocked(local):
        raise PermissionError("unable to delete launcher")

    with monkeypatch.context() as patch:
        patch.setattr(uninstall, "_remove_launcher", blocked)
        with pytest.raises(PermissionError, match="unable to delete launcher"):
            uninstall.remove_installation(installed, remove_integration=lambda root: None)
    assert (installed / uninstall.UNINSTALL_EXE).is_file()
    assert (control / uninstall.COMPLETED).is_file()
    assert (control / uninstall.IN_PROGRESS).is_file()
    assert not (control / uninstall.INVENTORY).exists()
    uninstall.remove_installation(installed, remove_integration=lambda root: pytest.fail("cleanup already completed"))
    assert not (installed / uninstall.UNINSTALL_EXE).exists()


@pytest.mark.parametrize("purge_data", [False, True])
def test_worker_uses_a_private_copy_and_fresh_pyinstaller_environment(installed, tmp_path, monkeypatch, purge_data):
    original = installed / uninstall.UNINSTALL_EXE
    directory = tmp_path / (uninstall.TEMP_PREFIX + "separate")
    directory.mkdir()
    spawns = []
    cleanup = []

    def spawn(args, **options):
        spawns.append((args, options))
        return SimpleNamespace(pid=4321)

    monkeypatch.setattr(uninstall.tempfile, "mkdtemp", lambda **options: str(directory))
    monkeypatch.setattr(uninstall.subprocess, "Popen", spawn)
    monkeypatch.setattr(uninstall, "_cleanup_temp_worker", lambda worker, pid: cleanup.append((worker, pid)))
    uninstall._start_worker(original, purge_data=purge_data)
    worker = directory / uninstall.UNINSTALL_EXE
    assert worker.read_bytes() == original.read_bytes()
    (args, options), = spawns
    assert args == [str(worker), "--remove-installed", str(installed)] + (["--purge-data"] if purge_data else [])
    assert options["cwd"] == directory
    assert options["env"]["PYINSTALLER_RESET_ENVIRONMENT"] == "1"
    assert cleanup == [(worker, 4321)]


@pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell path and process flags")
def test_temp_cleanup_uses_trusted_shell_and_literal_temp_filename(tmp_path, monkeypatch):
    windows = tmp_path / "Windows"
    worker = tmp_path / "имя с пробелами и '" / uninstall.UNINSTALL_EXE
    tasks = []
    monkeypatch.setenv("SystemRoot", str(windows))
    monkeypatch.setattr(uninstall.subprocess, "Popen", lambda args, **opts: tasks.append((args, opts)))
    uninstall._cleanup_temp_worker(worker, 123)
    (args, opts), = tasks
    assert Path(args[0]) == windows / "System32/WindowsPowerShell/v1.0/powershell.exe"
    assert "Remove-Item -LiteralPath" in args[-1]
    assert str(worker) not in args[-1]
    assert opts["env"]["STENOGRAFF_REMOVE_EXE"] == str(worker)
    assert opts["env"]["STENOGRAFF_REMOVE_PID"] == "123"
    assert opts["cwd"] == windows
