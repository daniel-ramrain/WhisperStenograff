"""Remove a verified Stenograff installation, optionally clearing its own local data."""

from __future__ import annotations

import errno
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path, PureWindowsPath
from queue import Empty, SimpleQueue

from setup_integration import UNINSTALL_EXE, remove_windows_integration
from setup_lock import SetupError, install_lock, is_reparse
from setup_remove_data import plan_local_cleanup
from windows_paths import windows_long_path


STATE = ".whisperstenograff-setup"
OWNER = "WhisperStenograff Setup 1"
INVENTORY = "uninstall.json"
IN_PROGRESS = "uninstalling.json"
COMPLETED = "uninstalled.json"
PROTECTED = {STATE, ".git", "config.json", "logs", "output", "result-state", "tmp"}
TEMP_PREFIX = "stenograff-uninstall-"
BAD_NAME = re.compile(r'[<>:"\\|?*\x00-\x1f]')


def _entry(root, path, *, directory=False):
    """Check every parent up to root before ever opening or removing a path."""
    for candidate in (*reversed(path.relative_to(root).parents), path.relative_to(root)):
        item = root / candidate
        try:
            found = item.lstat()
        except FileNotFoundError:
            return False
        if stat.S_ISLNK(found.st_mode) or getattr(found, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise SetupError(f"Обнаружена ссылка. Удаление остановлено: {candidate}")
        expected = stat.S_ISDIR if item != path or directory else stat.S_ISREG
        if not expected(found.st_mode):
            raise SetupError(f"Файл или папка изменились после установки: {candidate}")
    return True


def _installation(root):
    root = Path(root)
    if not root.is_absolute() or root == root.parent or ".." in root.parts or str(root).startswith("\\\\?\\"):
        raise SetupError("Не удалось определить отдельную папку установленной программы.")
    local = windows_long_path(root)
    if any(is_reparse(item) for item in (local, *local.parents)):
        raise SetupError("Обнаружена ссылка в пути к папке установки.")
    if any(os.path.lexists(item / ".git") for item in (local, *local.parents)):
        raise SetupError("Удаление заблокировано: папка находится внутри Git-репозитория.")
    control = local / STATE
    owner = control / "owner"
    if not _entry(local, owner) or owner.read_text(encoding="ascii") != OWNER:
        raise SetupError("Папка не принадлежит установщику Stenograff.")
    return local, control


def _read_receipt(root, path):
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise SetupError("Запись об установке повреждена.") from exc
    if (not isinstance(receipt, dict) or type(receipt.get("schema")) is not int or receipt["schema"] != 1
            or not isinstance(receipt.get("root"), str) or Path(receipt["root"]) != root):
        raise SetupError("Запись об установке не относится к этой папке.")
    return receipt


def _owned_paths(values):
    if not isinstance(values, list):
        raise SetupError("Повреждён список файлов установки.")
    result = []
    names = set()
    for name in values:
        parts = name.split("/") if isinstance(name, str) else [""]
        if (parts[0].casefold() in PROTECTED or any(
                not part or part in (".", "..") or part.endswith((".", " "))
                or BAD_NAME.search(part) or PureWindowsPath(part).is_reserved() for part in parts)):
            raise SetupError("Обнаружен небезопасный путь в списке файлов установки.")
        key = tuple(part.casefold() for part in parts)
        if key in names:
            raise SetupError("В списке файлов установки есть повторяющиеся пути.")
        names.add(key)
        result.append(Path(*parts))
    return result


def _load_inventory(root, local, control):
    if not _entry(local, control / "installed.json") or not _entry(local, control / INVENTORY):
        raise SetupError("Инвентарь файлов установки отсутствует. Удаление остановлено.")
    receipt = _read_receipt(root, control / INVENTORY)
    files = _owned_paths(receipt.get("files"))
    dirs = _owned_paths(receipt.get("dirs"))
    if Path(UNINSTALL_EXE) not in files or set(files).intersection(dirs):
        raise SetupError("Повреждён список файлов установки.")
    for path in files:
        _entry(local, local / path)
    for path in dirs:
        _entry(local, local / path, directory=True)
    return files, dirs


def _write_marker(path, root):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump({"schema": 1, "root": str(root)}, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _is_app_process(pid, root):
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    open_process = kernel.OpenProcess
    open_process.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    open_process.restype = wintypes.HANDLE
    handle = open_process(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return ctypes.get_last_error() != 87  # ERROR_INVALID_PARAMETER: PID is gone
    try:
        query = kernel.QueryFullProcessImageNameW
        query.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD))
        query.restype = wintypes.BOOL
        size = wintypes.DWORD(32768)
        buffer = ctypes.create_unicode_buffer(size.value)
        if not query(handle, 0, buffer, ctypes.byref(size)):
            return True
        return Path(buffer.value) in (root / "runtime/pythonw.exe", root / "runtime/python.exe")
    finally:
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.CloseHandle(handle)


def _app_is_running(root, local):
    locked = local / "tmp/whisperstenograff.lock"
    if not _entry(local, locked):
        return False
    try:
        with locked.open("rb") as stream:
            pid = int(stream.readline(32))
    except FileNotFoundError:
        return False  # The application closed between lstat and open.
    except ValueError:
        return True  # A starting application may not have written its PID yet.
    return os.name != "nt" or not 0 < pid < 2**32 or _is_app_process(pid, root)


def _remove_empty_dir(root, path):
    if not _entry(root, path, directory=True):
        return
    try:
        path.rmdir()
    except OSError as exc:
        if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST, errno.ENOENT) and getattr(exc, "winerror", None) != 145:
            raise


def _remove_launcher(local):
    executable = local / UNINSTALL_EXE
    deadline = time.monotonic() + 4
    while _entry(local, executable):
        try:
            executable.unlink(missing_ok=True)
            return
        except PermissionError:
            # The original one-file bootstrap releases the executable just after handoff.
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.1)


def _remove_cleanup_plan(local, plan):
    files, dirs = plan
    for path in files:
        if _entry(local, path):
            path.unlink(missing_ok=True)
    for path in sorted(dirs, key=lambda item: len(item.parts), reverse=True):
        _remove_empty_dir(local, path)


def _remove_private_cache(local, control):
    for name in ("install.log", "pending-cleanup.json", "progress.json", "discarding.json"):
        path = control / name
        if _entry(local, path):
            path.unlink(missing_ok=True)
    downloads = control / "downloads"
    if _entry(local, downloads, directory=True):
        for path in downloads.iterdir():
            if re.fullmatch(r"[0-9a-f]{64}(?:\.part)?", path.name) and _entry(local, path):
                path.unlink(missing_ok=True)
        _remove_empty_dir(local, downloads)
    for name in ("work", "ready", "stage", "inventory"):
        _remove_empty_dir(local, control / name)


def _finish_full_uninstall(root):
    # The Windows byte lock is released before its file can be removed. Keep
    # the in-progress marker until then so setup cannot reuse this target.
    local, control = _installation(root)
    for name in (IN_PROGRESS, COMPLETED):
        marker = control / name
        if not _entry(local, marker):
            raise SetupError("Не удалось подтвердить завершение удаления.")
        _read_receipt(root, marker)
    for name in ("install.lock", COMPLETED, IN_PROGRESS, "owner"):
        path = control / name
        if _entry(local, path):
            path.unlink(missing_ok=True)
    _remove_empty_dir(local, control)
    _remove_empty_dir(local, local)
    return not local.exists()


def remove_installation(root, *, purge_data=False, remove_integration=remove_windows_integration):
    root = Path(root)
    local, control = _installation(root)
    with install_lock(control / "install.lock"):
        completed = control / COMPLETED
        progress = control / IN_PROGRESS
        pending = _entry(local, progress)
        if pending:
            _read_receipt(root, progress)
        if _entry(local, completed):
            _read_receipt(root, completed)
            if purge_data:
                if not pending:
                    _write_marker(progress, root)
                _remove_cleanup_plan(local, plan_local_cleanup(local))
                _remove_private_cache(local, control)
        else:
            files, dirs = _load_inventory(root, local, control)
            if not pending:
                _write_marker(progress, root)
            try:
                if _app_is_running(root, local):
                    raise SetupError("Закройте Stenograff в этой папке и запустите удаление снова.")
                purge_plan = plan_local_cleanup(local) if purge_data else None
            except (OSError, SetupError, ValueError):
                if not pending:
                    progress.unlink(missing_ok=True)
                raise
            for path in files:
                target = local / path
                if path != Path(UNINSTALL_EXE) and _entry(local, target):
                    target.unlink(missing_ok=True)
            for path in sorted(dirs, key=lambda item: len(item.parts), reverse=True):
                _remove_empty_dir(local, local / path)
            if purge_plan is not None:
                _remove_cleanup_plan(local, purge_plan)
                _remove_private_cache(local, control)
            remove_integration(root)
            _write_marker(completed, root)

        receipts = ("installed.json", INVENTORY) if purge_data else ("installed.json", INVENTORY, IN_PROGRESS)
        for name in receipts:
            path = control / name
            if _entry(local, path):
                path.unlink(missing_ok=True)
        try:
            _remove_launcher(local)
        except (OSError, SetupError):
            _write_marker(progress, root)
            raise
    return _finish_full_uninstall(root) if purge_data else False


def _cleanup_temp_worker(worker, pid):
    # Windows releases the running file only after the one-file bootloader exits.
    # Pass paths via environment, keeping them out of the PowerShell source.
    script = (
        "$ErrorActionPreference = 'Stop'\n"
        "Wait-Process -Id ([int]$env:STENOGRAFF_REMOVE_PID) -ErrorAction SilentlyContinue\n"
        "for ($attempt = 0; $attempt -lt 40; $attempt++) {\n"
        "    try {\n"
        "        if (Test-Path -LiteralPath $env:STENOGRAFF_REMOVE_EXE) {\n"
        "            Remove-Item -LiteralPath $env:STENOGRAFF_REMOVE_EXE -Force\n"
        "        }\n"
        "        [IO.Directory]::Delete([IO.Path]::GetDirectoryName($env:STENOGRAFF_REMOVE_EXE))\n"
        "        break\n"
        "    } catch { Start-Sleep -Milliseconds 250 }\n"
        "}\n"
    )
    windows = Path(os.environ.get("SystemRoot", ""))
    if not windows.is_absolute():
        raise OSError("Не удалось определить системную папку Windows.")
    powershell = windows / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    env = {**os.environ, "STENOGRAFF_REMOVE_PID": str(pid), "STENOGRAFF_REMOVE_EXE": str(worker)}
    frozen = getattr(sys, "frozen", False)
    if frozen:
        import ctypes

        ctypes.windll.kernel32.SetDllDirectoryW(None)
    try:
        subprocess.Popen([str(powershell), "-NoProfile", "-NonInteractive", "-Command", script],
                         creationflags=subprocess.CREATE_NO_WINDOW, cwd=windows, env=env, close_fds=True)
    finally:
        if frozen:
            ctypes.windll.kernel32.SetDllDirectoryW(str(sys._MEIPASS))


def _start_worker(executable, *, purge_data=False):
    directory = Path(tempfile.mkdtemp(prefix=TEMP_PREFIX))
    worker = directory / UNINSTALL_EXE
    try:
        shutil.copyfile(executable, worker)
        env = {**os.environ, "PYINSTALLER_RESET_ENVIRONMENT": "1"}
        args = [str(worker), "--remove-installed", str(executable.parent)]
        if purge_data:
            args.append("--purge-data")
        process = subprocess.Popen(args, cwd=directory, env=env, close_fds=True)
    except OSError:
        worker.unlink(missing_ok=True)
        directory.rmdir()
        raise
    try:
        _cleanup_temp_worker(worker, process.pid)
    except OSError:
        # A PowerShell restriction can affect temporary cleanup alone.
        pass


def _run_worker(window, root, *, purge_data=False):
    from tkinter import messagebox, ttk

    status = ttk.Label(window, text="Удаляем программу и установленные модели…", padding=(24, 18))
    status.pack()
    progress = ttk.Progressbar(window, mode="indeterminate", length=320)
    progress.pack(padx=24, pady=(0, 20))
    progress.start(12)
    window.protocol("WM_DELETE_WINDOW", lambda: None)
    result = SimpleQueue()

    def remove():
        try:
            root_removed = remove_installation(root, purge_data=purge_data)
        except (OSError, SetupError, ValueError) as exc:
            result.put((False, exc))
        else:
            result.put((root_removed, None))

    def poll():
        try:
            root_removed, error = result.get_nowait()
        except Empty:
            window.after(100, poll)
            return
        progress.stop()
        window.withdraw()
        if error is None:
            if root_removed:
                detail = f"Программа, её локальные данные и папка установки удалены.\n\n{root}"
            elif purge_data:
                detail = f"Файлы Stenograff удалены. В папке остались исходные записи или другие файлы.\n\n{root}"
            else:
                detail = f"Сохранённые данные остались в папке\n{root}"
            messagebox.showinfo("Stenograff удалён", detail, parent=window)
        else:
            messagebox.showerror("Удаление не завершилось", str(error), parent=window)
        window.destroy()

    window.deiconify()
    threading.Thread(target=remove, daemon=True).start()
    window.after(100, poll)
    window.mainloop()


def _confirm_removal(window, root):
    import tkinter as tk
    from tkinter import messagebox, ttk

    selection = None
    purge = tk.BooleanVar(window, value=False)
    content = ttk.Frame(window, padding=22)
    content.pack(fill="both", expand=True)
    ttk.Label(content, text="Удалить Stenograff?", font=("Segoe UI", 14, "bold")).pack(anchor="w")
    ttk.Label(content, text=str(root), wraplength=460).pack(anchor="w", pady=(8, 12))
    ttk.Label(content, text="Будут удалены программа, модели и ярлык. Исходные записи сохранятся.",
              wraplength=460).pack(anchor="w")
    ttk.Checkbutton(content, text="Удалить также локальные данные Stenograff", variable=purge).pack(
        anchor="w", pady=(12, 4))
    ttk.Label(content, text="Очередь, правки, настройки, журналы, кэши и распознанные файлы экспорта в этой папке.",
              wraplength=460).pack(anchor="w")

    def submit():
        nonlocal selection
        if purge.get() and not messagebox.askyesno(
            "Удалить локальные данные?",
            "Сохранённые правки, настройки и другие данные Stenograff будут удалены без возможности восстановления.\n\n"
            f"Папка установки\n{root}\n\nИсходные записи и сторонние файлы сохранятся.",
            default=messagebox.NO, parent=window,
        ):
            return
        selection = purge.get()
        window.quit()

    buttons = ttk.Frame(content)
    buttons.pack(anchor="e", pady=(18, 0))
    cancel = ttk.Button(buttons, text="Отмена", command=window.quit)
    cancel.pack(side="left", padx=(0, 8))
    ttk.Button(buttons, text="Удалить", command=submit).pack(side="left")
    window.protocol("WM_DELETE_WINDOW", window.quit)
    window.bind("<Escape>", lambda _: window.quit())
    window.deiconify()
    cancel.focus_set()
    window.mainloop()
    return selection


def main():
    import tkinter as tk
    from tkinter import messagebox

    window = tk.Tk()
    window.title("Stenograff · Удаление")
    window.withdraw()
    executable = Path(sys.executable)
    try:
        if getattr(sys, "frozen", False) and sys.argv[1:2] == ["--remove-installed"]:
            if (executable.name != UNINSTALL_EXE or not executable.parent.name.startswith(TEMP_PREFIX)
                    or len(sys.argv) not in (3, 4) or sys.argv[3:] not in ([], ["--purge-data"])):
                raise SetupError("Запустите удаление из папки установленной программы.")
            _run_worker(window, Path(sys.argv[2]), purge_data=len(sys.argv) == 4)
            return
        if not getattr(sys, "frozen", False) or executable.name != UNINSTALL_EXE:
            raise SetupError("Запустите удаление из папки установленной программы.")
        root = executable.parent
        _installation(root)
        choice = _confirm_removal(window, root)
        if choice is not None:
            window.withdraw()
            _start_worker(executable, purge_data=choice)
    except (OSError, SetupError, ValueError) as exc:
        messagebox.showerror("Удаление не завершилось", str(exc), parent=window)
    window.destroy()


if __name__ == "__main__":
    main()
