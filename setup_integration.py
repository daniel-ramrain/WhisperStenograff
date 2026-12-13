"""Current-user Windows shortcuts and Installed Apps entries."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID


UNINSTALL_EXE = "Uninstall Stenograff.exe"
_UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall"
_OWNER_VALUE = "StenograffInstallId"
_DESKTOP_ID = UUID("B4BFCC3A-DB2C-424C-B029-7FE99A87C641")
_SHORTCUT_NAME = "Stenograff"
_APP_FLAGS = ("-E", "-s", "-B")
_APP_ARGUMENT_PREFIX = " ".join(_APP_FLAGS) + " "
_SHORTCUT_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$shell = New-Object -ComObject WScript.Shell
$link = $shell.CreateShortcut($env:STENOGRAFF_LINK_PATH)
if ($env:STENOGRAFF_LINK_OPERATION -eq 'write') {
    $item = $env:STENOGRAFF_LINK_DETAILS | ConvertFrom-Json
    $link.TargetPath = $item.target
    $link.Arguments = $item.arguments
    $link.WorkingDirectory = $item.directory
    $link.IconLocation = $item.icon
    $link.Description = $item.description
    $link.Save()
} else {
    @{ target = $link.TargetPath; arguments = $link.Arguments;
       directory = $link.WorkingDirectory; description = $link.Description } | ConvertTo-Json -Compress
}
"""


def _ordinary_path(path):
    raw = os.path.abspath(path)
    if raw.startswith("\\\\?\\UNC\\"):
        raw = "\\\\" + raw[8:]
    elif raw.startswith("\\\\?\\"):
        raw = raw[4:]
    return Path(raw)


def _path_key(path):
    return os.path.normcase(str(_ordinary_path(path)))


def _install_id(root):
    return hashlib.sha256(_path_key(root).encode("utf-8")).hexdigest()[:24]


def _desktop():
    guid = (ctypes.c_ubyte * 16).from_buffer_copy(_DESKTOP_ID.bytes_le)
    desktop = ctypes.c_void_p()
    get_folder = ctypes.windll.shell32.SHGetKnownFolderPath
    get_folder.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    get_folder.restype = ctypes.c_long
    free = ctypes.windll.ole32.CoTaskMemFree
    free.argtypes = [ctypes.c_void_p]
    free.restype = None
    try:
        status = get_folder(ctypes.byref(guid), 0, None, ctypes.byref(desktop))
        if status or not desktop.value:
            raise OSError("Не удалось определить папку рабочего стола Windows.")
        return Path(ctypes.wstring_at(desktop))
    finally:
        free(desktop)


@dataclass(frozen=True)
class _Shortcut:
    target: str
    arguments: str
    directory: str
    description: str

    @classmethod
    def for_install(cls, root):
        root = _ordinary_path(root)
        return cls(str(root / "runtime" / "pythonw.exe"),
                   subprocess.list2cmdline([*_APP_FLAGS, str(root / "app.py")]),
                   str(root), f"Stenograff {_install_id(root)}")


def _shortcut_script(path, details=None):
    env = {**os.environ, "STENOGRAFF_LINK_PATH": str(path),
           "STENOGRAFF_LINK_OPERATION": "read" if details is None else "write",
           "STENOGRAFF_LINK_DETAILS": json.dumps(details, ensure_ascii=False) if details is not None else ""}
    windows = Path(os.environ["SystemRoot"])
    executable = windows / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle is not None:
        # A frozen executable adds its bundle to the DLL search path inherited by children.
        ctypes.windll.kernel32.SetDllDirectoryW(None)
    try:
        output = subprocess.run([str(executable), "-NoProfile", "-NonInteractive", "-Command", _SHORTCUT_SCRIPT],
                                env=env, cwd=windows, stdin=subprocess.DEVNULL, capture_output=True,
                                encoding="utf-8", check=True, timeout=15,
                                creationflags=subprocess.CREATE_NO_WINDOW)
    except subprocess.SubprocessError as exc:
        raise OSError("Windows не удалось обработать ярлык Stenograff.") from exc
    finally:
        if bundle is not None:
            ctypes.windll.kernel32.SetDllDirectoryW(str(bundle))
    return output.stdout.strip()


def _owned_shortcut(path, shortcut):
    try:
        info = path.lstat()
        if (not stat.S_ISREG(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            return False
        saved = _Shortcut(**json.loads(_shortcut_script(path)))
    except (OSError, ValueError, TypeError):
        return False
    return (saved.description == shortcut.description and saved.arguments.startswith(_APP_ARGUMENT_PREFIX)
            and os.path.normcase(saved.arguments[len(_APP_ARGUMENT_PREFIX):])
            == os.path.normcase(shortcut.arguments[len(_APP_ARGUMENT_PREFIX):])
            and _path_key(saved.target) == _path_key(shortcut.target)
            and _path_key(saved.directory) == _path_key(shortcut.directory))


def create_desktop_shortcut(root):
    """Publish a new link without replacing another installation or user's link."""
    desktop = _desktop()
    root = _ordinary_path(root)
    shortcut = _Shortcut.for_install(root)
    if not Path(shortcut.target).is_file() or not (root / "app.py").is_file():
        raise OSError("Файлы для запуска Stenograff не найдены.")
    for existing in desktop.glob(f"{_SHORTCUT_NAME}*.lnk"):
        if _owned_shortcut(existing, shortcut):
            return existing
    details = {**vars(shortcut), "icon": f"{root / 'assets' / 'app.ico'},0"}
    with tempfile.NamedTemporaryFile(dir=desktop, prefix=".stenograff-", suffix=".lnk", delete=False) as file:
        temporary = Path(file.name)
    try:
        _shortcut_script(temporary, details)
        names = (_SHORTCUT_NAME, f"{_SHORTCUT_NAME} ({root.name[:60]})",
                 f"{_SHORTCUT_NAME} ({root.name[:60]} {_install_id(root)[:8]})")
        for name in names:
            destination = desktop / f"{name}.lnk"
            try:
                # Windows rename refuses an existing destination, including a concurrent creation.
                return temporary.rename(destination)
            except FileExistsError:
                if _owned_shortcut(destination, shortcut):
                    return destination
        raise OSError("Имена ярлыков Stenograff уже заняты.")
    finally:
        temporary.unlink(missing_ok=True)


def _registry_entry(root):
    return _UNINSTALL_KEY + "\\Stenograff-" + _install_id(root)


def _uninstall_command(root):
    return subprocess.list2cmdline([str(root / UNINSTALL_EXE)])


def _registered_for(registry, key, root):
    try:
        owner, _ = registry.QueryValueEx(key, _OWNER_VALUE)
        location, _ = registry.QueryValueEx(key, "InstallLocation")
        command, _ = registry.QueryValueEx(key, "UninstallString")
    except FileNotFoundError:
        return False
    return (owner == _install_id(root) and isinstance(location, str) and isinstance(command, str)
            and _path_key(location) == _path_key(root)
            and os.path.normcase(command) == os.path.normcase(_uninstall_command(root)))


def register_installation(root, version):
    """Make the verified installation removable from Windows Installed Apps."""
    import winreg

    root = _ordinary_path(root)
    if not (root / UNINSTALL_EXE).is_file():
        raise OSError("Файл удаления Stenograff отсутствует.")
    name = _registry_entry(root)
    created = False
    try:
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, name, 0, winreg.KEY_READ | winreg.KEY_SET_VALUE)
    except FileNotFoundError:
        key = winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, name, 0, winreg.KEY_SET_VALUE)
        created = True
    else:
        if not _registered_for(winreg, key, root):
            key.Close()
            raise OSError("Запись Windows для удаления Stenograff уже занята.")
    display = "Stenograff" if root.name.casefold() == "stenograff" else f"Stenograff ({root.name})"
    values = {_OWNER_VALUE: _install_id(root), "InstallLocation": str(root),
              "UninstallString": _uninstall_command(root), "DisplayVersion": version,
              "DisplayIcon": f'"{root / "assets" / "app.ico"}",0', "DisplayName": display}
    try:
        with key:
            for field, value in values.items():
                winreg.SetValueEx(key, field, 0, winreg.REG_SZ, value)
            for field in ("NoModify", "NoRepair"):
                winreg.SetValueEx(key, field, 0, winreg.REG_DWORD, 1)
    except OSError:
        if created:
            try:
                winreg.DeleteKey(winreg.HKEY_CURRENT_USER, name)
            except OSError:
                pass
        raise


def remove_windows_integration(root):
    """Remove only the verified entry and shortcuts that this installation owns."""
    import winreg

    root = _ordinary_path(root)
    shortcut = _Shortcut.for_install(root)
    for path in _desktop().glob(f"{_SHORTCUT_NAME}*.lnk"):
        if _owned_shortcut(path, shortcut):
            path.unlink(missing_ok=True)

    name = _registry_entry(root)
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, name) as key:
            owned = _registered_for(winreg, key, root)
        if owned:
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, name)
    except FileNotFoundError:
        pass
