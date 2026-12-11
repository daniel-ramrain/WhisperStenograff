"""Formatting for the installer; all byte counts remain integers until display."""

MIB = 1024 ** 2
GIB = 1024 ** 3


def _unit(count, overall):
    return (GIB, 1, "ГиБ") if overall and count >= GIB else (MIB, 2, "МиБ")


def _number(count, divisor, places):
    if divisor == MIB and 0 < count * 10 < divisor:
        places = 3
    # Keep even a handful of bytes visible after rounding to the chosen unit.
    while 0 < 2 * count * 10 ** places < divisor:
        places += 1
    return f"{count / divisor:.{places}f}".replace(".", ",")


def transfer_size(count, *, overall=False):
    divisor, places, unit = _unit(count, overall)
    return f"{_number(count, divisor, places)} {unit}"


def transfer_progress(received, total, *, overall=False):
    divisor, places, unit = _unit(total, overall)
    return f"{_number(received, divisor, places)} из {_number(total, divisor, places)} {unit}"
