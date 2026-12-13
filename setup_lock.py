"""Per-installation filesystem ownership checks shared by setup and removal."""

import os
import stat
from contextlib import contextmanager


class SetupError(Exception):
    pass


class InstallationInUse(SetupError):
    """Another installation or removal operation already owns this folder."""


def is_reparse(path):
    if not os.path.lexists(path):
        return False
    entry = path.lstat()
    return stat.S_ISLNK(entry.st_mode) or bool(
        getattr(entry, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


@contextmanager
def install_lock(path):
    if is_reparse(path):
        raise SetupError("Вместо файла блокировки установки обнаружена ссылка.")
    with path.open("a+b") as file:
        if os.name == "nt":
            import msvcrt

            file.seek(0)
            try:
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise InstallationInUse("Эта установка уже открыта в другом окне.") from exc
        else:
            import fcntl

            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise InstallationInUse("Эта установка уже открыта в другом окне.") from exc
        yield
