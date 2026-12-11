"""Read installer media from a Windows PE resource, without a temporary ZIP."""
import ctypes
import hashlib
import io
import os
import sys
import zipfile
from contextlib import contextmanager
from pathlib import Path


RESOURCE_ID = 301
PYTHON_RESOURCE_ID = 302
CHUNK = 1024 * 1024
FILES = (
    "bin/ffmpeg.exe", "bin/ffprobe.exe", "LICENSE.txt", "COPYING.GPLv3.txt", "SOURCES.txt",
)


class _ResourceStream(io.RawIOBase):
    """Seekable read-only window onto the resource mapped by Windows."""

    def __init__(self, address, size):
        super().__init__()
        self.address = address
        self.size = size
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        origins = {os.SEEK_SET: 0, os.SEEK_CUR: self.position, os.SEEK_END: self.size}
        if whence not in origins or origins[whence] + offset < 0:
            raise ValueError("Invalid seek in Windows resource")
        self.position = origins[whence] + offset
        return self.position

    def readinto(self, buffer):
        length = max(0, min(len(buffer), self.size - self.position))
        if length:
            out = (ctypes.c_char * length).from_buffer(buffer)
            ctypes.memmove(out, self.address + self.position, length)
            self.position += length
        return length


@contextmanager
def media_stream(executable, resource_id=RESOURCE_ID):
    """Mapping as a data file also permits checking a finished EXE without executing it."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    ptr = ctypes.c_void_p
    for name, result, arguments in (
        ("LoadLibraryExW", ptr, (ctypes.c_wchar_p, ptr, ctypes.c_uint32)),
        ("FindResourceW", ptr, (ptr, ptr, ptr)),
        ("LoadResource", ptr, (ptr, ptr)),
        ("SizeofResource", ctypes.c_uint32, (ptr, ptr)),
        ("LockResource", ptr, (ptr,)),
        ("FreeLibrary", ctypes.c_int, (ptr,)),
    ):
        function = getattr(kernel, name)
        function.argtypes, function.restype = arguments, result
    module = kernel.LoadLibraryExW(str(Path(executable).resolve()), None, 2)  # LOAD_LIBRARY_AS_DATAFILE
    if not module:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        label = "Python" if resource_id == PYTHON_RESOURCE_ID else "FFmpeg"
        resource = kernel.FindResourceW(module, resource_id, 10)  # RT_RCDATA
        if not resource:
            raise ValueError(f"В установщике отсутствует встроенный комплект {label}.")
        address = kernel.LockResource(kernel.LoadResource(module, resource))
        size = kernel.SizeofResource(module, resource)
        if not address or not size:
            raise ValueError(f"Не удалось прочитать встроенный комплект {label}.")
        with io.BufferedReader(_ResourceStream(address, size)) as stream:
            yield stream
    finally:
        kernel.FreeLibrary(module)


def install_bundled_ffmpeg(item, stage, notify):
    with media_stream(sys.executable) as source:
        digest = hashlib.sha256()
        read = 0
        while chunk := source.read(CHUNK):
            digest.update(chunk)
            read += len(chunk)
            notify("Проверяем встроенный комплект FFmpeg", read * 100 // item["size"])
        if read != item["size"] or digest.hexdigest() != item["sha256"]:
            raise ValueError("Повреждён встроенный комплект FFmpeg. Скачайте установщик заново.")
        source.seek(0)
        with zipfile.ZipFile(source) as archive:
            if sorted(archive.namelist()) != sorted(FILES):
                raise ValueError("Неполный комплект FFmpeg.")
            written = 0
            for name in FILES:
                # Only copier-owned paths from FILES are used as destinations.
                destination = stage / "ffmpeg" / name
                destination.parent.mkdir(exist_ok=True, parents=True)
                with archive.open(name) as stream, destination.open("xb") as out:
                    while chunk := stream.read(CHUNK):
                        out.write(chunk)
                        written += len(chunk)
                        notify("Устанавливаем FFmpeg и ffprobe", written * 100 // item["installed_size"])
