"""Install the optional, gated Community-1 model into this copy of Stenograff."""

import hashlib
import http.client
import re
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request

from setup_sizes import transfer_progress
from windows_paths import windows_long_path


REVISION = "3533c8cf8e369892e6b79ff1bf80f7b0286a54ee"
BASE = "https://huggingface.co/pyannote/speaker-diarization-community-1/resolve/" + REVISION + "/"
HF_MODEL_FILE = BASE + "config.yaml"
FILES = (
    ("config.yaml", 444, "5ce2bfa9a938dc132cec1172592d65173cbb8f444ea1e4133f10f9391de155be"),
    ("embedding/pytorch_model.bin", 26646242, "6f10ff60898a1d185fa22e1d11e0bfa8a92efec811f11bca48cb8cafebefd929"),
    ("plda/plda.npz", 133852, "9b77bcd840692710dd3496f62ecfeed8d8e5f002fd991b785079b244eab7d255"),
    ("plda/xvec_transform.npz", 134376, "325f1ce8e48f7e55e9c8aa47e05d2766b7c48c4b25b8de8dd751e7a4cc5fbe8f"),
    ("segmentation/pytorch_model.bin", 5906507, "7ad24338d844fb95985486eb1a464e32d229f6d7a03c9abe60f978bacf3f816e"),
)
ACCESS_OK = "Доступ к модели спикеров подтверждён."


class ModelAccessError(Exception):
    status = None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def _request(url, token, method, opener, offset=0, *, timeout=25, retry_network=False):
    # Follow the signed download redirect, keeping the bearer at its origin.
    deadline = time.monotonic() + timeout
    for _ in range(6):
        parsed = urllib.parse.urlsplit(url)
        host = parsed.hostname or ""
        if (parsed.scheme != "https" or parsed.netloc != host
                or not (host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co", ".cloudfront.net")))):
            break
        if host == "huggingface.co" and parsed.path.startswith("/login"):
            raise ModelAccessError("Hugging Face запросил вход. Проверьте токен в том же аккаунте.")
        request = urllib.request.Request(url, method=method)
        if host == "huggingface.co":
            request.add_unredirected_header("Authorization", "Bearer " + token)
        if offset:
            request.add_header("Range", f"bytes={offset}-")
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError()
            return opener.open(request, timeout=remaining)
        except urllib.error.HTTPError as error:
            with error:
                if error.code in (301, 302, 303, 307, 308) and error.headers.get("Location"):
                    url = urllib.parse.urljoin(url, error.headers["Location"])
                    continue
                if error.code == 401:
                    raise ModelAccessError("Токен не принят. Проверьте значение и аккаунт Hugging Face.") from None
                if error.code == 403:
                    raise ModelAccessError("Доступ запрещён. Примите условия модели и проверьте право Read.") from None
                if retry_network:
                    raise
                failure = ModelAccessError(f"Hugging Face вернул HTTP {error.code}. Попробуйте позже.")
                failure.status = error.code
                raise failure from None
        except (OSError, http.client.HTTPException):
            if retry_network:
                raise
            raise ModelAccessError("Не удалось связаться с Hugging Face. Проверьте сеть или продолжите без спикеров.") from None
        except ValueError:
            break
    raise ModelAccessError("Проверка ссылки не завершена. Продолжите без токена или повторите позже.")


def _check_access(token, opener, notify=None, check_headers=None):
    if not re.fullmatch(r"hf_[A-Za-z0-9]+", token):
        raise ModelAccessError("Укажите токен Hugging Face на чтение или продолжите без него.")
    if check_headers is None:
        with _request(HF_MODEL_FILE, token, "HEAD", opener) as response:
            status = response.status
    else:
        def open_response(_offset, timeout):
            return _request(HF_MODEL_FILE, token, "HEAD", opener, timeout=timeout, retry_network=True)
        status = check_headers(HF_MODEL_FILE, "Community-1", open_response, notify)
    if status != 200:
        raise ModelAccessError("Проверка доступа не завершена.")


def hf_access_status(token, opener=None):
    try:
        _check_access(token, opener or urllib.request.build_opener(_NoRedirect()))
        return ACCESS_OK
    except ModelAccessError as error:
        return str(error)


def _directory(root):
    return windows_long_path(root) / "models-cache" / "pyannote" / REVISION


def prepared_model(root, *, report_damage=False):
    """A local pipeline path lets pyannote resolve nested models without the network."""
    directory = _directory(root)
    ready = directory / ".ready"
    if ready.is_file():
        try:
            if all((directory / name).is_file() and (directory / name).stat().st_size == size
                   for name, size, _ in FILES):
                return directory
        except OSError:
            pass
        if report_damage:
            raise ModelAccessError(
                "Файлы модели спикеров повреждены. Откройте мастер Stenograff той же версии, "
                "выберите папку этой установки и на шаге «Разметка спикеров» нажмите "
                "«Проверить и сохранить». Мастер проверит модель и загрузит только недостающие данные."
            )
    return None


def _matches(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def _fetch(path, name, size, digest, token, opener, progress):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    offset = part.stat().st_size if part.exists() else 0
    if offset and offset >= size:
        if _matches(part, size, digest):
            part.replace(path)
            return
        part.unlink()
        offset = 0
    if shutil.disk_usage(path.parent).free < size - offset:
        raise ModelAccessError("Недостаточно места для модели спикеров. Освободите место в папке установки.")
    restarted = False
    while offset < size:
        try:
            response = _request(BASE + name, token, "GET", opener, offset)
        except ModelAccessError as error:
            if error.status != 416 or not offset or restarted:
                raise
            part.unlink(missing_ok=True)
            offset, restarted = 0, True
            continue
        expected_end = size
        with response as src:
            if src.status == 206:
                limits = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", src.headers.get("Content-Range", ""))
                if not limits:
                    raise ModelAccessError("Сервер не подтвердил диапазон файла модели спикеров.")
                start, last, total = map(int, limits.groups())
                if start != offset or not start <= last < size or total != size:
                    raise ModelAccessError("Сервер вернул другой диапазон данных для модели спикеров.")
                expected_end = last + 1
            elif src.status == 200:
                offset = 0
            else:
                raise ModelAccessError(f"Модель спикеров не получена (HTTP {src.status}).")
            with part.open("ab" if offset else "wb") as out:
                while True:
                    try:
                        block = src.read(256 * 1024)
                    except (OSError, http.client.HTTPException):
                        raise ModelAccessError("Загрузка модели спикеров прервана. Повторите с сохранённого места.") from None
                    if not block:
                        break
                    offset += len(block)
                    if offset > expected_end:
                        raise ModelAccessError("Размер файла модели спикеров отличается от ожидаемого.")
                    out.write(block)
                    progress(offset)
        if offset < expected_end:
            raise ModelAccessError("Сервер передал часть файла модели. Повторите загрузку.")
    if not _matches(part, size, digest):
        part.unlink()
        raise ModelAccessError("Контрольная сумма файла модели спикеров не совпала. Повторите загрузку.")
    part.replace(path)


def _fetch_with_installer(path, name, size, digest, token, opener, fetch_file, report):
    # Keep the application-side model lookup independent of the standalone installer.
    # The wizard supplies its shared inactivity deadline, byte counter and retry policy.
    url = BASE + name
    part = path.with_suffix(path.suffix + ".part")
    path.parent.mkdir(parents=True, exist_ok=True)
    item = {"url": url, "filename": name, "size": size, "sha256": digest}

    def open_response(offset, timeout):
        return _request(url, token, "GET", opener, offset, timeout=timeout, retry_network=True)

    for attempt in range(2):
        fetch_file(item, part, report, open_response=open_response)
        if _matches(part, size, digest):
            part.replace(path)
            return
        part.unlink(missing_ok=True)
        if not attempt:
            report(f"Повторно скачиваем {name} с начала после ошибки проверки.", 0)
    raise ModelAccessError(f"Контрольная сумма {name} повторно не совпала. Остальные файлы модели сохранены.")


def download_speakers(root, token, notify, opener=None, *, fetch_file=None, check_headers=None):
    opener = opener or urllib.request.build_opener(_NoRedirect())
    notify("Проверяем доступ к Community-1…", 0)
    _check_access(token, opener, notify, check_headers)
    notify("Доступ подтверждён. Загружаем модель спикеров…", 0)
    directory = _directory(root)
    directory.mkdir(parents=True, exist_ok=True)
    ready = directory / ".ready"
    total = sum(size for _, size, _ in FILES)
    done = 0
    def progress(received):
        amount = transfer_progress(done + received, total)
        notify("Загружаем модель спикеров · " + amount, (done + received) * 100 // total)
    for name, size, digest in FILES:
        path = directory / name
        if not _matches(path, size, digest):
            ready.unlink(missing_ok=True)
            if fetch_file is None:
                _fetch(path, name, size, digest, token, opener, progress)
            else:
                def report(label, percent):
                    notify(label, (done * 100 + size * percent) // total)
                _fetch_with_installer(path, name, size, digest, token, opener, fetch_file, report)
        progress(size)
        done += size
    ready.touch()
