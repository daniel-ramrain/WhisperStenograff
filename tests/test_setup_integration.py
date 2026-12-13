"""Exercise Windows installer integration without using the real registry or Desktop."""

import os
import subprocess
import sys

import pytest

import setup_integration as integration


class _Registry:
    HKEY_CURRENT_USER = object()
    KEY_READ, KEY_SET_VALUE = 1, 2
    REG_SZ, REG_DWORD = 1, 4

    def __init__(self):
        self.keys = {}

    class Key:
        def __init__(self, values):
            self.values = values

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.Close()

        def Close(self):
            pass

    def OpenKey(self, hive, name, *_):
        assert hive is self.HKEY_CURRENT_USER
        if name not in self.keys:
            raise FileNotFoundError(name)
        return self.Key(self.keys[name])

    def CreateKeyEx(self, hive, name, *_):
        assert hive is self.HKEY_CURRENT_USER
        return self.Key(self.keys.setdefault(name, {}))

    def SetValueEx(self, key, field, _, kind, value):
        key.values[field] = (value, kind)

    def QueryValueEx(self, key, field):
        if field not in key.values:
            raise FileNotFoundError(field)
        return key.values[field]

    def DeleteKey(self, hive, name):
        assert hive is self.HKEY_CURRENT_USER
        del self.keys[name]


@pytest.fixture
def registry(tmp_path, monkeypatch):
    mock = _Registry()
    monkeypatch.setitem(sys.modules, "winreg", mock)
    desktop = tmp_path / "Redirected Desktop"
    desktop.mkdir()
    monkeypatch.setattr(integration, "_desktop", lambda: desktop)
    return mock, desktop


def _installation(root):
    (root / "runtime").mkdir(parents=True)
    (root / "runtime" / "pythonw.exe").touch()
    (root / "app.py").touch()
    (root / integration.UNINSTALL_EXE).touch()
    return root


def test_registration_is_per_user_and_bound_to_install_directory(tmp_path, registry):
    mock, _ = registry
    first = _installation(tmp_path / "Stenograff")
    second = _installation(tmp_path / "Другая установка")
    integration.register_installation(first, "1.7.1")
    integration.register_installation(second, "1.7.1")
    integration.register_installation(first, "1.7.2")
    assert len(mock.keys) == 2
    first_values = mock.keys[integration._registry_entry(first)]
    assert first_values["DisplayName"][0] == "Stenograff"
    assert first_values["DisplayVersion"][0] == "1.7.2"
    assert first_values["UninstallString"][0] == f'"{first / integration.UNINSTALL_EXE}"'
    assert first_values["NoModify"] == (1, mock.REG_DWORD)
    if os.name == "nt":
        first_values["UninstallString"] = (first_values["UninstallString"][0].upper(), mock.REG_SZ)
    integration.remove_windows_integration(first)
    assert list(mock.keys) == [integration._registry_entry(second)]
    integration.remove_windows_integration(first)


def test_replaced_windows_entry_is_not_overwritten_or_removed(tmp_path, registry):
    mock, _ = registry
    root = _installation(tmp_path / "Stenograff")
    integration.register_installation(root, "1.7.1")
    values = mock.keys[integration._registry_entry(root)]
    values["UninstallString"] = ("Foreign.exe", mock.REG_SZ)
    with pytest.raises(OSError, match="уже занята"):
        integration.register_installation(root, "1.7.1")
    integration.remove_windows_integration(root)
    assert values["UninstallString"] == ("Foreign.exe", mock.REG_SZ)
    assert len(mock.keys) == 1


def test_failed_registration_can_be_retried_without_orphaned_key(tmp_path, registry, monkeypatch):
    mock, _ = registry
    root = _installation(tmp_path / "Stenograff")
    set_value = mock.SetValueEx

    def interrupted(key, field, *args):
        if field == "UninstallString":
            raise PermissionError(field)
        return set_value(key, field, *args)

    monkeypatch.setattr(mock, "SetValueEx", interrupted)
    with pytest.raises(PermissionError):
        integration.register_installation(root, "1.7.1")
    assert mock.keys == {}
    monkeypatch.setattr(mock, "SetValueEx", set_value)
    integration.register_installation(root, "1.7.1")
    assert mock.keys[integration._registry_entry(root)]["DisplayVersion"][0] == "1.7.1"


@pytest.mark.skipif(os.name != "nt", reason="Windows shell shortcuts")
def test_real_windows_shortcuts_use_the_installed_runtime_and_preserve_unrelated_files(tmp_path, registry):
    _, desktop = registry
    original = desktop / "Stenograff.lnk"
    original.write_bytes(b"not an installer shortcut")
    first = _installation(tmp_path / "Тестовая установка")
    second = _installation(tmp_path / "Вторая установка")

    first_link = integration.create_desktop_shortcut(first)
    second_link = integration.create_desktop_shortcut(second)
    assert len({first_link, second_link, original}) == 3
    assert integration.create_desktop_shortcut(first) == first_link
    expected = integration._Shortcut.for_install(first)
    assert integration._owned_shortcut(first_link, expected)
    assert expected.arguments == subprocess.list2cmdline(["-E", "-s", "-B", str(first / "app.py")])
    assert original.read_bytes() == b"not an installer shortcut"

    (first / "runtime" / "pythonw.exe").unlink()
    (first / "app.py").unlink()
    integration.remove_windows_integration(first.with_name(first.name.upper()))
    assert not first_link.exists()
    assert second_link.is_file()
    assert original.read_bytes() == b"not an installer shortcut"
