"""Extended-length paths on Windows, including UNC shares."""

import os
from pathlib import Path


def windows_long_path(path):
    path = Path(os.path.abspath(path))
    raw = str(path)
    if os.name != "nt" or raw.startswith("\\\\?\\"):
        return path
    return Path("\\\\?\\UNC\\" + raw[2:] if raw.startswith("\\\\") else "\\\\?\\" + raw)


def volume_supports_hardlinks(path):
    """Query the actual target volume, including mounted volumes and network shares."""
    if os.name != "nt":
        return False
    import ctypes

    path = Path(path)
    existing = next((p for p in (path, *path.parents) if p.is_dir()), None)
    if existing is None:
        return False
    kernel = ctypes.windll.kernel32
    mount = ctypes.create_unicode_buffer(32768)
    flags = ctypes.c_uint32()
    if not kernel.GetVolumePathNameW(str(existing), mount, len(mount)):
        return False
    if not kernel.GetVolumeInformationW(mount.value, None, 0, None, None, ctypes.byref(flags), None, 0):
        return False
    return bool(flags.value & 0x00400000)  # FILE_SUPPORTS_HARD_LINKS
