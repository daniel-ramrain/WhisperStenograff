"""Windows setup: install verified components into a user-selected private directory."""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import math
import os
import queue
import re
import shutil
import socket
import ssl
import stat
import subprocess
import sys
import tempfile
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from http.client import HTTPException, IncompleteRead
from pathlib import Path, PureWindowsPath
from typing import NamedTuple

from setup_sizes import transfer_progress, transfer_size
from setup_speakers import HF_MODEL_FILE, hf_access_status
from setup_integration import UNINSTALL_EXE, register_installation
from setup_lock import InstallationInUse, SetupError, install_lock, is_reparse
from runtime_install import RuntimeCommandError, check_runtime_workdir
import setup_tls
from windows_paths import volume_supports_hardlinks, windows_long_path

MANIFEST = "setup-manifest.json"
STATE = ".whisperstenograff-setup"
START = "Stenograff.cmd"
REQUIRED = ("app.py", "runtime/python.exe", "runtime/pythonw.exe", "ffmpeg/bin/ffmpeg.exe",
            "ffmpeg/bin/ffprobe.exe")
TERMS = "https://huggingface.co/pyannote/speaker-diarization-community-1"
TOKENS = "https://huggingface.co/settings/tokens/new?tokenType=read&displayName=Stenograff"
CHUNK = 1024 * 1024
NETWORK_TIMEOUT = 75
DOWNLOAD_IDLE_LIMIT = 5 * 60
RETRY_DELAYS = (2, 5, 10, 20, 30)


class FatalInstallError(SetupError):
    """This build cannot finish with the supplied component."""


class IntegrityError(FatalInstallError):
    pass


class CancellationPending(SetupError):
    """A prior rollback was committed but could not yet finish."""
    pass


class NetworkStall(SetupError):
    """The current file has made no forward progress for five minutes."""


class TemporaryDownloadError(SetupError):
    """A network failure that permits another attempt using the partial file."""

    def __init__(self, message, retry_after=0):
        super().__init__(message)
        self.retry_after = retry_after


def bundle_dir():
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))


def read_catalog():
    frozen = getattr(sys, "frozen", False)
    media = Path(sys.executable if frozen else __file__).resolve().parent
    source = bundle_dir()
    data = json.loads((source / MANIFEST).read_text(encoding="utf-8-sig"))
    if data["format"] != 1 or not data["common"]:
        raise SetupError("Неизвестный формат комплекта установки.")
    return media, data


def auto_profile():
    try:
        # Use the signed Windows system installation rather than the current directory.
        smi = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/nvidia-smi.exe"
        result = subprocess.run([str(smi), "--query-gpu=name", "--format=csv,noheader"],
                                capture_output=True, timeout=4, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode == 0 and result.stdout.strip():
            return "cuda"
    except (OSError, subprocess.TimeoutExpired):
        pass
    return "cpu"


def selection(catalog, profile, model, language):
    if model not in catalog["models"] or language not in catalog["languages"]:
        raise SetupError("Неизвестная модель или язык.")
    return select_packages(catalog, profile, [model], [language])


def full_selection(catalog):
    return select_packages(catalog, "cuda", catalog["models"], catalog["languages"])


def select_packages(catalog, profile, models, languages):
    components = catalog["components"]
    runtime = catalog["profiles"].get(profile)
    if not runtime or runtime not in components or components[runtime].get("deferred"):
        raise SetupError(f"В этом комплекте отсутствует движок {profile.upper()}. Выберите другой профиль или комплект.")
    asr = [catalog["models"][model] for model in models]
    align = [catalog["languages"][language] for language in languages]
    selected = [*catalog["common"], runtime, *asr, *align]
    packages = {}
    for key in dict.fromkeys(selected):
        item = components[key]
        if key == runtime and item.get("kind") == "runtime-wheels" and item["profile"] == profile:
            packages[key] = item
            continue
        if key in align and item.get("kind") == "alignment-files":
            for file in item["files"]:
                model_destination(file["destination"])
                check_artifact(file)
            packages[key] = item
            continue
        if key in asr and item.get("kind") == "asr-files":
            model_files(item)
            packages[key] = item
            continue
        name = item["filename"]
        if (not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*\.zip", name)
                or PureWindowsPath(name).is_reserved() or type(item["size"]) is not int or item["size"] <= 0
                or not re.fullmatch(r"[0-9a-fA-F]{64}", item["sha256"])):
            raise SetupError("Некорректное описание компонента " + key)
        packages[key] = item
    return packages


def safe_member(info):
    name = info.filename.rstrip("/")
    parts = name.split("/")
    for part in parts:
        if (not part or part in (".", "..") or part[-1] in ". " or
                re.search(r'[<>:"\\|?*\x00-\x1f]', part) or PureWindowsPath(part).is_reserved()):
            raise FatalInstallError("Небезопасный путь в архиве.")
    if stat.S_ISLNK(info.external_attr >> 16):
        raise FatalInstallError("Архив содержит ссылку.")
    if parts[0].lower() in (STATE, START.lower(), "config.json", ".git", "output", "result-state", "logs", "tmp"):
        raise FatalInstallError("Компонент пытается записать пользовательские данные.")
    return Path(*parts)


def atomic_json(path, data):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        except Exception:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class InstallSession:
    """One wizard keeps the same OS lock across pauses, retries and final cleanup."""

    def __init__(self):
        self._held = ExitStack()
        self._path = None

    def lock(self, path):
        path = windows_long_path(path)
        if self._path is None:
            self._held.enter_context(install_lock(path))
            self._path = path
        elif self._path != path:
            raise SetupError("Сначала завершите работу с предыдущей папкой установки.")
        return nullcontext()  # The worker may finish; the window still owns the attempt.

    def owns(self, root):
        return root is not None and self._path == windows_long_path(root) / STATE / "install.lock"

    def release(self):
        self._held.close()
        self._path = None


def trusted_url(url):
    address = urllib.parse.urlsplit(url)
    local = address.scheme == "http" and address.hostname in ("localhost", "127.0.0.1", "::1")
    return (address.scheme == "https" or local) and address.hostname and not address.username and not address.password


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not trusted_url(newurl):
            raise SetupError("Небезопасное перенаправление при скачивании.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def copy_checked(source, dest, item, report):
    digest = hashlib.sha256()
    size = 0
    while chunk := source.read(CHUNK):
        size += len(chunk)
        if size > item["size"]:
            raise IntegrityError("Размер пакета превышает указанный в манифесте.")
        if dest is not None:
            dest.write(chunk)
        digest.update(chunk)
        report(size * 100 // item["size"])
    if size != item["size"] or digest.hexdigest() != item["sha256"].lower():
        raise IntegrityError(f"Не совпала контрольная сумма или размер {item['filename']}.")


def retry_after_seconds(header):
    if not header:
        return 0
    if header.isascii() and header.isdigit() and len(header) <= 10:
        return int(header)
    from email.utils import parsedate_to_datetime
    try:
        return max(0, math.ceil(parsedate_to_datetime(header).timestamp() - time.time()))
    except (ValueError, TypeError, OverflowError, OSError):
        return 0


def network_failure(error, phase):
    reason = error.reason if isinstance(error, urllib.error.URLError) else error
    if isinstance(reason, TimeoutError):
        return TemporaryDownloadError, f"истекло время ожидания {phase}"
    if isinstance(reason, (ssl.SSLEOFError, ssl.SSLSyscallError, ssl.SSLZeroReturnError)):
        return TemporaryDownloadError, "защищённое соединение прервалось: " + setup_tls.describe_tls(reason)
    if isinstance(reason, ssl.SSLError):
        return SetupError, setup_tls.describe_tls(reason)
    if isinstance(reason, socket.gaierror):
        return TemporaryDownloadError, "не удалось определить адрес сервера (DNS)"
    if isinstance(reason, (ConnectionError, IncompleteRead)):
        return TemporaryDownloadError, "соединение прервалось"
    if getattr(reason, "errno", None) in (errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN,
                                          10050, 10051, 10060, 10065):
        return TemporaryDownloadError, "сеть или сервер недоступны"
    return SetupError, "ошибка сетевого соединения"


class _DownloadWatch:
    """Track forward progress across connections and repeated prefixes of the same file."""

    def __init__(self, url, name, size, saved, notify, transfer=None):
        self.name = name
        self.host = urllib.parse.urlsplit(url).hostname
        self.size = size
        self.saved = saved
        self.last_data = time.monotonic()
        self.stream_data = None
        self.reason = ""
        self.notify = notify
        self.transfer = transfer

    def remaining(self):
        last = self.last_data if self.stream_data is None else self.stream_data
        left = last + DOWNLOAD_IDLE_LIMIT - time.monotonic()
        if left <= 0:
            detail = f" {self.reason}." if self.reason else ""
            saved = f" Сохранено {transfer_progress(self.saved, self.size)}." if self.size else ""
            raise NetworkStall(f"За 5 минут с {self.host} не получено новых данных для {self.name}.{saved}{detail}")
        return left

    def received(self, offset):
        self.stream_data = time.monotonic()
        if offset > self.saved:
            self.saved = offset
            self.last_data = self.stream_data
            self.reason = ""

    def report(self, label, phase="downloading"):
        if self.transfer is not None:
            self.transfer(self.saved, phase)
        self.notify(label, self.saved * 100 // self.size if self.size else 0)

    def report_wait(self, label):
        last = self.last_data if self.stream_data is None else self.stream_data
        quiet = int(time.monotonic() - last)
        self.report(f"{label} · без новых данных {quiet // 60}:{quiet % 60:02d} из 5:00", "waiting")


@contextmanager
def _response_parts(open_response, offset, watch, *, headers_only=False):
    """Only this daemon touches the network. A blocked DNS lookup or read cannot hold
    the install lock past the deadline, and a late response cannot write to disk.
    """
    messages = queue.Queue(maxsize=2)
    stopped = threading.Event()
    timeout = min(NETWORK_TIMEOUT, watch.remaining())

    def send(kind, value):
        while not stopped.is_set():
            try:
                messages.put((kind, value), timeout=0.25)
                return True
            except queue.Full:
                continue
        return False

    def receive():
        try:
            with open_response(offset, timeout) as stream:
                status = getattr(stream, "status", 200)
                content_range = getattr(stream, "headers", {}).get("Content-Range", "")
                if not send("headers", (status, content_range)) or headers_only:
                    return
                read = getattr(stream, "read1", stream.read)
                while not stopped.is_set():
                    try:
                        chunk = read(CHUNK)
                    except ssl.SSLError as exc:
                        setup_tls.record_tls_host(exc, getattr(stream, "url", "") or "")
                        raise
                    if not send("data", chunk) or not chunk:
                        return
        except Exception as exc:
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()
            send("error", exc)

    def take(label):
        while True:
            try:
                kind, value = messages.get(timeout=min(0.5, watch.remaining()))
            except queue.Empty:
                watch.remaining()
                watch.report_wait(label)
                continue
            watch.remaining()
            if kind == "error":
                raise value
            return value

    threading.Thread(target=receive, name="Stenograff download", daemon=True).start()
    try:
        yield take
    finally:
        stopped.set()
        # A live replay can last longer than five minutes. After disconnect,
        # repeated responses covering only the old prefix cannot extend retries.
        watch.stream_data = None


def _with_retries(watch, operation, control=None):
    attempt = 0
    while True:
        try:
            return operation()
        except urllib.error.HTTPError as error:
            if error.code not in (408, 425, 429, 500, 502, 503, 504):
                failure = FatalInstallError if error.code in (404, 410) else SetupError
                raise failure(f"Источник {watch.host} вернул HTTP {error.code} для {watch.name}.") from error
            retry_after = retry_after_seconds((error.headers or {}).get("Retry-After"))
            reason = f"Источник {watch.host} вернул HTTP {error.code} для {watch.name}"
        except TemporaryDownloadError as error:
            retry_after = error.retry_after
            reason = str(error)
        watch.reason = reason
        watch.remaining()
        delay = max(RETRY_DELAYS[min(attempt, len(RETRY_DELAYS) - 1)], retry_after)
        attempt += 1
        if control is not None:
            counts = f" Получено {watch.saved} из {watch.size} байт." if watch.size else ""
            log_install_event(control, "download", f"{reason}. Следующая попытка через {delay} с.{counts}")
        retry_at = time.monotonic() + delay
        while (wait := retry_at - time.monotonic()) > 0:
            left = watch.remaining()
            watch.report_wait(f"{reason}. Следующая попытка через {math.ceil(wait)} с")
            time.sleep(min(1, wait, left))
        watch.remaining()


def _take_network(take, watch, phase, label):
    try:
        return take(label)
    except urllib.error.HTTPError:
        raise
    except (OSError, HTTPException) as error:
        error_type, cause = network_failure(error, phase)
        reason = error.reason if isinstance(error, urllib.error.URLError) else error
        host = getattr(reason, "stenograff_host", watch.host)
        raise error_type(f"При загрузке {watch.name} с {host} {cause}") from error


def wait_for_headers(url, name, open_response, notify):
    watch = _DownloadWatch(url, name, 0, 0, notify)
    def attempt():
        label = f"Проверяем доступ к {watch.host}"
        watch.report_wait(label)
        with _response_parts(open_response, 0, watch, headers_only=True) as take:
            status, _ = _take_network(take, watch, "соединения или заголовков ответа", label)
            return status
    return _with_retries(watch, attempt)


def fetch_partial(item, partial, notify, *, open_response=None):
    """Retry until the current file has made no forward progress for five minutes."""
    url, size, name = item["url"], item["size"], item["filename"]
    if not trusted_url(url):
        raise SetupError("Для загрузки нужен источник HTTPS.")
    saved = partial.stat().st_size if partial.exists() else 0
    if saved > size:
        partial.unlink()
        saved = 0
    if saved == size:
        return
    if open_response is None:
        opener = setup_tls.build_opener(SafeRedirect())
        def open_response(offset, timeout):
            request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"}) if offset else url
            return opener.open(request, timeout=timeout)
    transfer = None
    if isinstance(notify, _InstallDownloads):
        digest = item["sha256"].lower()
        def transfer(count, phase):
            notify.update(digest, size, count, phase)
    watch = _DownloadWatch(url, name, size, saved, notify, transfer)
    control = partial.parent.parent
    journal = control if partial.parent.name == "downloads" and control.name == STATE else None
    _with_retries(watch, lambda: fetch_once(partial, open_response, watch), journal)
    if transfer is not None:
        transfer(watch.saved, "local")


def fetch_once(partial, open_response, watch):
    name, host, size = watch.name, watch.host, watch.size
    offset = watch.saved
    needed = size - offset - shutil.disk_usage(partial.parent).free
    if needed > 0:
        raise SetupError(f"Для {name} освободите ещё {transfer_size(needed)}.")

    def report_bytes():
        watch.report(f"Загружаем {name} · {transfer_progress(watch.saved, size)}")

    retried_full = False
    while watch.saved < size:
        connecting = f"Подключаемся к {host} · {name}"
        watch.report_wait(connecting)
        with _response_parts(open_response, offset, watch) as take:
            try:
                status, content_range = _take_network(take, watch, "соединения или заголовков ответа", connecting)
            except urllib.error.HTTPError as error:
                if error.code == 416 and offset and not retried_full:
                    retried_full = True
                    offset = 0
                    continue
                raise
            end = size
            if status == 206:
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                if not match or int(match[1]) != offset or int(match[3]) != size or not offset <= int(match[2]) < size:
                    if offset and not retried_full:
                        retried_full = True
                        offset = 0
                        continue
                    raise SetupError(f"Источник {host} вернул неверный диапазон для {name}.")
                end = int(match[2]) + 1
            elif status == 200:
                offset = 0  # Keep the existing prefix when a server replays it instead of honoring Range.
            else:
                raise SetupError(f"Источник {host} вернул HTTP {status} для {name}.")
            report_bytes()
            last_report = None
            label = f"Ждём данные от {host} · {name}"
            with partial.open("ab") as target:
                while chunk := _take_network(take, watch, "данных от сервера", label):
                    offset += len(chunk)
                    if offset > end:
                        raise IntegrityError(f"Размер ответа для {name} превышает ожидаемый.")
                    new_bytes = offset - watch.saved
                    if new_bytes > 0:
                        target.write(chunk[-new_bytes:])
                    watch.received(offset)
                    now = time.monotonic()
                    if last_report is None or offset == end or now - last_report >= 0.25:
                        report_bytes()
                        last_report = now
                    if offset == end:
                        # The manifest and SHA-256 define the payload; no need to wait for a trailing HTTP EOF.
                        break
            if offset != end:
                raise TemporaryDownloadError(f"Источник {host} прервал передачу {name}. "
                                             f"Сохранено {transfer_progress(watch.saved, size)}")
            offset = watch.saved


def _verify_payload(path, item, notify):
    label = "Проверяем " + item["filename"]
    notify(label, 0)
    with path.open("rb") as source:
        copy_checked(source, None, item, lambda percent: notify(label, percent))


@contextmanager
def verified_file(item, media, downloads, notify, *, local=True):
    name = item["filename"]
    digest = item["sha256"].lower()
    cached = downloads / digest
    partial = cached.with_suffix(".part")
    if is_reparse(cached) or is_reparse(partial):
        raise SetupError("Недопустимая ссылка в папке загрузки.")
    for folder in (bundle_dir(), media) if local else ():
        path = folder / name
        if not path.is_file():
            continue
        try:
            _verify_payload(path, item, notify)
        except IntegrityError as error:
            if folder == bundle_dir():
                raise IntegrityError(f"{error} Скачайте установщик заново.") from error
            if not item.get("url"):
                raise SetupError(f"{error} Замените файл рядом с установщиком и продолжите.") from error
            notify(f"Неверная копия {name} рядом с установщиком. Проверяем кэш и источник.", 0)
            break
        with path.open("rb") as source:
            yield source
        return

    url = item.get("url")
    for attempt in range(2):
        path = cached if cached.is_file() else partial
        try:
            if path == partial:
                if not url:
                    raise SetupError(f"Положите {name} рядом с установщиком и повторите.")
                fetch_partial(item, partial, notify)
            _verify_payload(path, item, notify)
            break
        except IntegrityError as error:
            path.unlink(missing_ok=True)
            partial.unlink(missing_ok=True)
            if isinstance(notify, _InstallDownloads):
                notify.update(digest, item["size"], 0, "local")
            if not url or attempt:
                raise SetupError(f"{error} Остальные проверенные файлы сохранены.") from error
            message = f"Повторно скачиваем {name} с начала после ошибки проверки."
            if downloads.name == "downloads" and downloads.parent.name == STATE:
                log_install_event(downloads.parent, "download", message)
            notify(message, 0)
    if path == partial:
        partial.replace(cached)
    with cached.open("rb") as source:
        yield source


MODEL_FILES = {"config.json", "model.bin", "tokenizer.json", "vocabulary.txt", "vocabulary.json",
               "preprocessor_config.json"}


def model_files(item):
    if (not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+", item["repo"])
            or not re.fullmatch(r"[0-9a-f]{40}", item["revision"])):
        raise SetupError("Некорректная модель в манифесте.")
    names = set()
    for file in item["files"]:
        name = file["filename"]
        if (name not in MODEL_FILES or name in names or type(file["size"]) is not int or file["size"] <= 0
                or not re.fullmatch(r"[a-fA-F0-9]{64}", file["sha256"]) or not trusted_url(file["url"])):
            raise SetupError("Некорректный файл модели.")
        names.add(name)
    if not {"config.json", "model.bin", "tokenizer.json"}.issubset(names):
        raise SetupError("В описании модели отсутствуют обязательные файлы.")


def component_id(item):
    if item.get("kind") == "runtime-wheels":
        return hashlib.sha256((bundle_dir() / "packaging/runtime-manifest.json").read_bytes()).hexdigest()
    if item.get("kind") == "alignment-files":
        return hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()
    if item.get("kind") == "asr-files":
        return {"repo": item["repo"], "revision": item["revision"],
                "files": {file["filename"]: file["sha256"] for file in item["files"]}}
    return item["sha256"]


@contextmanager
def verified_zip(item, media, downloads, notify):
    with verified_file(item, media, downloads, notify) as source, zipfile.ZipFile(source) as archive:
        yield archive


def install_cached_file(file, media, downloads, to, notify):
    with verified_file(file, media, downloads, notify, local=False) as source:
        # The download cache and staging area share a volume. NTFS hard links avoid
        # holding two physical copies of each multi-gigabyte model during setup.
        try:
            os.link(source.name, to)
            return
        except FileExistsError:
            raise
        except OSError:
            pass
        checkpoint = downloads.parent / "progress.json"
        if checkpoint.is_file():
            saved = json.loads(checkpoint.read_text(encoding="utf-8"))
            if not saved.get("copy_models"):
                saved["copy_models"] = True
                atomic_json(checkpoint, saved)
                log_install_event(downloads.parent, "setup", "Для моделей требуется копирование. Пересчитываем место на диске.")
        free = shutil.disk_usage(to.parent).free
        if file["size"] > free:
            raise SetupError(f"Для копирования {to.name} освободите ещё {transfer_size(file['size'] - free)}.")
        notify("Копируем модель на выбранный диск · " + transfer_size(file["size"]), 0)
        with to.open("xb") as dest:
            copy_checked(source, dest, file, lambda percent: notify("Копируем " + to.name, percent))


def model_cache_root(item):
    return Path("models-cache/huggingface/hub") / ("models--" + item["repo"].replace("/", "--"))


def install_model(item, media, downloads, stage, notify):
    folder = stage / model_cache_root(item)
    snapshot = folder / "snapshots" / item["revision"]
    snapshot.mkdir(parents=True, exist_ok=True)
    for file in item["files"]:
        install_cached_file(file, media, downloads, snapshot / file["filename"], notify)
    (folder / "refs").mkdir(exist_ok=True)
    (folder / "refs/main").write_text(item["revision"], encoding="ascii")



def check_artifact(file):
    name = file["filename"]
    if (not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._+-]*", name) or PureWindowsPath(name).is_reserved()
            or type(file["size"]) is not int or file["size"] <= 0
            or not re.fullmatch(r"[0-9a-fA-F]{64}", file["sha256"]) or not trusted_url(file["url"])):
        raise SetupError("Некорректный источник компонента.")


def component_files(item):
    if item.get("kind") == "runtime-wheels":
        import runtime_install
        return runtime_install.runtime_files(bundle_dir() / "packaging", item["profile"])
    return item.get("files", [item])


def _local_payload(component, file, media):
    """Return whether Python is embedded and the path of any other offline payload."""
    kind = component.get("kind")
    if kind == "runtime-wheels" and component.get("embedded_python") == file["sha256"].lower():
        return True, None
    if kind in ("alignment-files", "asr-files"):
        return False, None  # These components read exclusively from the digest cache.
    for folder in (bundle_dir(), media):
        path = folder / file["filename"]
        if path.is_file():
            return False, path
    return False, None


def _cached_bytes(downloads, digest, size):
    if downloads is None:
        return 0
    cached = downloads / digest
    if not is_reparse(cached) and cached.is_file() and cached.stat().st_size == size:
        return size
    partial = cached.with_suffix(".part")
    if not is_reparse(partial) and partial.is_file():
        length = partial.stat().st_size
        if length <= size:
            return length
    return 0


@dataclass(frozen=True)
class DownloadProgress:
    downloaded: int
    total: int
    phase: str
    eta_seconds: int | None = None


class _InstallDownloads:
    """Count each network artifact once, including bytes retained from earlier attempts."""

    def __init__(self, notify, packages, media, downloads, ready):
        self.notify = notify
        sizes = {}
        pending = set()
        for key, component in packages.items():
            if component.get("embedded") and component.get("kind") == "ffmpeg-zip":
                continue
            prepared = (ready / key).is_dir()
            for file in component_files(component):
                embedded, local = _local_payload(component, file, media)
                if embedded or local is not None:
                    continue
                digest = file["sha256"].lower()
                sizes[digest] = file["size"]
                if not prepared:
                    pending.add(digest)
        self.saved = {digest: _cached_bytes(downloads, digest, size) if digest in pending else size
                      for digest, size in sizes.items()}
        self.total = sum(sizes.values())
        self.downloaded = sum(self.saved.values())
        self.received = 0
        self.network_seconds = 0.0
        self.sample_time = time.monotonic()
        self.last = DownloadProgress(self.downloaded, self.total, "local")
        self.notify.download_progress(self.last)

    def __call__(self, label, percent):
        self.notify(label, percent)

    def update(self, digest, size, saved, phase):
        if digest not in self.saved:  # An offline sidecar may have disappeared after the scan.
            self.total += size
            self.saved[digest] = saved
            self.downloaded += saved
        now = time.monotonic()
        if self.last.phase != "local":
            self.network_seconds += now - self.sample_time
        self.sample_time = now
        delta = saved - self.saved[digest]
        self.saved[digest] = saved
        self.received += max(0, delta)
        self.downloaded += delta
        eta = None
        if phase == "downloading" and self.received and self.network_seconds >= 2 and self.downloaded < self.total:
            eta = math.ceil((self.total - self.downloaded) * self.network_seconds / self.received)
        event = DownloadProgress(self.downloaded, self.total, phase, eta)
        if event != self.last:
            self.notify.download_progress(event)
            self.last = event


def storage_estimate(selected, media, downloads=None, *, model_links=False):
    download = 0
    peak = 0
    seen = set()
    for component in selected.values():
        if component.get("embedded") and component.get("kind") == "ffmpeg-zip":
            peak += component["installed_size"]
            continue
        for file in component_files(component):
            size = file["size"]
            sha = file["sha256"].lower()
            bundled_python, local = _local_payload(component, file, media)
            if local is None and sha not in seen:
                cached_bytes = _cached_bytes(downloads, sha, size)
                if not bundled_python:
                    download += size - cached_bytes
                peak += size - cached_bytes  # Download cache stays on disk until publication.
                seen.add(sha)
            if bundled_python:
                peak += component["python_installed_size"]
            elif local and local.suffix.lower() == ".zip":
                with zipfile.ZipFile(local) as archive:
                    peak += sum(entry.file_size for entry in archive.infolist())
            elif component.get("kind") == "runtime-wheels":
                # During pip install both wheel/temporary data and the unpacked libraries can coexist.
                peak += size * 4
            elif component.get("kind") in ("alignment-files", "asr-files"):
                if not model_links:
                    peak += size
            else:
                peak += size * 3
    return download, peak


def resolve_install_target(target):
    """Recognize the interrupted layout created by selecting setup's own directory."""
    entered = Path(target).expanduser()
    if not entered.is_absolute():
        raise SetupError("Укажите полный путь к папке установки.")
    path = Path(os.path.abspath(entered))
    if path == path.parent or any(is_reparse(entry) for entry in (path, *path.parents)):
        raise SetupError("Выберите отдельную папку программы без ссылок в пути.")
    if path.name.casefold() == STATE:
        if valid_owner(path):
            return path.parent
        if not is_reparse(path / STATE) and valid_owner(path / STATE):
            return path
        raise SetupError("Это служебная папка мастера. Выберите папку программы на уровень выше.")
    control = path / STATE
    nested = control / STATE
    if (control.is_dir() and not is_reparse(control) and not valid_owner(control)
            and not is_reparse(nested) and valid_owner(nested)
            and all(entry == control for entry in path.iterdir())):
        return control
    return path


class SetupSpace(NamedTuple):
    download: int
    needed: int
    free: int
    installed: int | None


def installed_size(packages, media):
    """Estimate the finished payload independently of cached and staged files."""
    total = 0
    for item in packages.values():
        kind = item.get("kind")
        if "installed_size" in item:
            total += item["installed_size"]
        elif kind in ("asr-files", "alignment-files"):
            total += sum(file["size"] for file in item["files"])
            if kind == "asr-files":
                total += len(item["revision"])
            elif ref := item.get("reference"):
                total += len(ref["revision"])
        elif kind == "runtime-wheels":
            # Wheel sizes describe downloads. Without a runtime measurement we
            # can't derive the unpacked size accurately.
            return None
        else:
            _, source = _local_payload(item, item, media)
            if source is None or source.suffix.lower() != ".zip":
                return None
            with zipfile.ZipFile(source) as archive:
                total += sum(entry.file_size for entry in archive.infolist())
    return total


def full_space(target, catalog, media):
    requested = resolve_install_target(target)
    path = windows_long_path(requested)
    existing = next((p for p in (path, *path.parents) if p.exists()), None)
    if existing is None or not existing.is_dir():
        raise SetupError("Диск или папка недоступны.")
    control = path / STATE
    if path.exists() and not control.exists() and any(path.iterdir()):
        raise SetupError("Папка не пуста. Выберите пустую папку для установки.")
    if control.exists() and (is_reparse(control) or not valid_owner(control)):
        raise SetupError("Эта папка занята. Выберите пустую папку.")
    if os.path.lexists(control / "uninstalling.json"):
        raise SetupError("Сначала завершите начатое удаление Stenograff через настройки Windows.")
    if os.path.lexists(control / "discarding.json"):
        raise CancellationPending("Предыдущая очистка прервалась. Мастер завершит её при продолжении.")
    packages = full_selection(catalog)
    installed = installed_size(packages, media)
    free = shutil.disk_usage(existing).free
    receipt = control / "installed.json"
    if receipt.is_file():
        if json.loads(receipt.read_text(encoding="utf-8")) != full_identity(packages):
            raise SetupError("Здесь установлен другой комплект. Для новой установки выберите другую папку.")
        check_installed_files(path, packages)
        return SetupSpace(0, 0, free, installed)
    if (control / "publishing.json").is_file():
        return SetupSpace(0, 0, free, installed)  # Publication uses atomic renames on this volume.
    if path.exists() and any(entry != control for entry in path.iterdir()) and not previously_uninstalled(control, requested):
        raise SetupError("Папка не пуста. Выберите пустую папку для установки.")
    remaining, peak = remaining_space(control, packages, media, full_identity(packages))
    return SetupSpace(remaining, peak, free, installed)


def model_destination(name):
    path = safe_member(zipfile.ZipInfo(name))
    if len(path.parts) < 2 or path.parts[0] != "models-cache":
        raise SetupError("Некорректный каталог языковой модели.")
    return path


def install_alignment(item, media, downloads, stage, notify):
    for file in item["files"]:
        to = stage / model_destination(file["destination"])
        to.parent.mkdir(parents=True, exist_ok=True)
        install_cached_file(file, media, downloads, to, notify)
    if ref := item.get("reference"):
        if not re.fullmatch(r"[a-fA-F0-9]{40}", ref["revision"]):
            raise SetupError("Неверная версия языковой модели.")
        path = stage / model_destination(ref["destination"])
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="ascii") as output:
            output.write(ref["revision"])


def install_ffmpeg(item, media, downloads, stage, notify):
    if item.get("embedded"):
        from setup_media import install_bundled_ffmpeg
        install_bundled_ffmpeg(item, stage, notify)
        return
    target = stage / "ffmpeg/bin"
    target.mkdir(parents=True, exist_ok=True)
    with verified_zip(item, media, downloads, notify) as archive:
        for record in archive.infolist():
            member = safe_member(record)
            if (record.is_dir() or member.parent.name.lower() != "bin" or
                    (member.name.lower() not in ("ffmpeg.exe", "ffprobe.exe") and member.suffix.lower() != ".dll")):
                continue
            with archive.open(record) as source, (target / member.name).open("xb") as dest:
                shutil.copyfileobj(source, dest, length=CHUNK)


def cache_digests(packages, checkpoint):
    """Include older revisions recorded before replacing the interrupted checkpoint."""
    digests = {file["sha256"].lower() for item in packages.values() for file in component_files(item)}
    previous = checkpoint.get("cache_digests", [])
    if not isinstance(previous, list) or any(not isinstance(d, str) or not re.fullmatch(r"[a-f0-9]{64}", d)
                                             for d in previous):
        raise SetupError("Повреждён список файлов кэша установки.")
    digests.update(previous)
    if "cache_digests" not in checkpoint:
        # Older checkpoints identify ZIP payloads and ASR files directly. Leave anything
        # that can't be attributed to an installer manifest alone.
        for item in checkpoint.get("identity", {}).get("components", {}).values():
            candidates = item.get("files", {}).values() if isinstance(item, dict) else (item,)
            digests.update(d for d in candidates if isinstance(d, str) and re.fullmatch(r"[a-f0-9]{64}", d))
    return digests


def owned_cache_files(downloads, digests):
    if is_reparse(downloads):
        raise SetupError("В папке загрузки обнаружена ссылка.")
    if not downloads.is_dir():
        return []
    files = []
    for entry in downloads.iterdir():
        if entry.name.removesuffix(".part") in digests:
            if is_reparse(entry) or not entry.is_file():
                raise SetupError("В кеше загрузки обнаружен посторонний объект. Очистка остановлена.")
            files.append(entry)
    return files


def drop_downloads(control, packages):
    downloads = control / "downloads"
    pending = control / "pending-cleanup.json"
    checkpoint = control / "progress.json"
    digests = cache_digests(packages, {})
    for ledger in (checkpoint, pending):
        if is_reparse(ledger):
            raise SetupError("В служебной папке установки обнаружена ссылка.")
        if ledger.is_file():
            digests.update(cache_digests({}, json.loads(ledger.read_text(encoding="utf-8"))))
    blocked = []
    for entry in owned_cache_files(downloads, digests):
        try:
            entry.unlink(missing_ok=True)
        except OSError:
            blocked.append(entry.name.removesuffix(".part"))
    if blocked:
        atomic_json(pending, {"cache_digests": sorted(set(blocked))})
        log_install_event(control, "setup", f"Осталось файлов кэша: {len(blocked)}. "
                          "Мастер повторит очистку при следующем запуске установки в эту папку.")
    else:
        pending.unlink(missing_ok=True)


def previously_uninstalled(control, requested):
    marker = control / "uninstalled.json"
    if not os.path.lexists(marker):
        return False
    if is_reparse(marker) or not marker.is_file():
        raise SetupError("Не удалось проверить сохранённые данные предыдущей установки.")
    try:
        state = json.loads(marker.read_text(encoding="utf-8"))
        valid = state["schema"] == 1 and Path(state["root"]) == requested
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise SetupError("Не удалось проверить папку предыдущей установки.") from error
    if not valid:
        raise SetupError("Не удалось проверить папку предыдущей установки.")
    return True


def uninstall_inventory(stage, requested):
    """Remember exact installed files, so later recordings in the same folders survive removal."""
    files = []
    directories = []
    for folder, dirs, names in os.walk(stage, onerror=_raise_walk_error):
        relative = Path(folder).relative_to(stage)
        for name in sorted(dirs + names):
            path = Path(folder) / name
            if is_reparse(path):
                raise SetupError("В подготовленных компонентах обнаружена ссылка.")
            if path.is_dir():
                directories.append((relative / name).as_posix())
            elif path.is_file():
                if relative / name != Path("config.json"):
                    files.append((relative / name).as_posix())
            else:
                raise SetupError("В подготовленных компонентах обнаружен неизвестный файл.")
    return {"schema": 1, "root": str(requested), "files": files, "dirs": directories}


def check_reinstall_conflicts(stage, target):
    for source in stage.iterdir():
        dest = target / source.name
        if not os.path.lexists(dest):
            continue
        if is_reparse(source) or is_reparse(dest) or not (source.is_dir() and dest.is_dir()):
            raise SetupError(f"В папке уже есть {dest.name}. Ваш файл сохранён. Выберите другую папку.")
        check_reinstall_conflicts(source, dest)


def finish_install(target, control, plan, identity, verify=None, *, inventory=None, reinstall=False):
    stage = control / "stage"
    if reinstall and stage.is_dir():
        check_reinstall_conflicts(stage, target)
    for name in plan:
        if name != Path(name).name or name in (STATE, ".", "..") or not name:
            raise SetupError("Повреждён список файлов установки.")
        src, dst = stage / name, target / name
        if src.exists():
            if dst.exists():
                if not reinstall or not (src.is_dir() and dst.is_dir()):
                    raise SetupError(f"В папке уже есть {name}. Ваш файл сохранён. Выберите другую папку.")
                merge_prepared(src, dst)
                src.rmdir()
            else:
                src.rename(dst)
        elif not dst.exists() and verify is None:
            raise SetupError("Неполная установка. Выберите другую пустую папку.")
    if verify is not None:
        verify()
    if inventory is not None:
        require_installed(target, UNINSTALL_EXE)
        atomic_json(control / "uninstall.json", inventory)
    atomic_json(control / "installed.json", identity)
    (control / "publishing.json").unlink(missing_ok=True)
    if reinstall:
        (control / "uninstalled.json").unlink(missing_ok=True)
    # The receipt is durable. Remaining empty staging directories can be cleaned
    # together with the cache (and retried if a scanner is still holding them).


def install(target, catalog, media, profile, model, language, notify=lambda label, value: None, token=""):
    packages = selection(catalog, profile, model, language)
    identity = {"profile": profile, "model": model, "language": language,
                "components": {key: component_id(value) for key, value in packages.items()}}
    return install_packages(target, packages, media, identity, profile, model, language, notify, token)


def full_identity(packages):
    return {"edition": "full", "components": {key: component_id(value) for key, value in packages.items()}}


class IncompleteComponent(SetupError):
    """A missing or truncated installed file that can be reconstructed from its package."""


def require_installed(root, relative, size=None, revision=None):
    path = root / relative
    try:
        info = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        info = None
    valid = info is not None and stat.S_ISREG(info.st_mode) and (size is None or info.st_size == size)
    if valid and revision is not None:
        valid = info.st_size == len(revision) and path.read_bytes() == revision.encode("ascii")
    if not valid:
        raise IncompleteComponent(f"Установка неполна. Проверьте файл {relative}. Для новой установки выберите пустую папку.")


def check_component(root, item):
    kind = item.get("kind")
    if kind == "asr-files":
        folder = model_cache_root(item)
        require_installed(root, folder / "refs/main", revision=item["revision"])
        for entry in item["files"]:
            require_installed(root, folder / "snapshots" / item["revision"] / entry["filename"], size=entry["size"])
    elif kind == "alignment-files":
        for entry in item["files"]:
            require_installed(root, model_destination(entry["destination"]), size=entry["size"])
        if ref := item.get("reference"):
            require_installed(root, model_destination(ref["destination"]), revision=ref["revision"])
    elif kind == "runtime-wheels":
        site = Path("runtime/Lib/site-packages")
        for entry in ("msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "vcomp140.dll",
                      "python.exe", "pythonw.exe"):
            require_installed(root, Path("runtime") / entry)
        for entry in ("ctranslate2/ctranslate2.dll", "torch/lib/torch_cpu.dll", "PySide6/Qt6Core.dll",
                      "PySide6/plugins/platforms/qwindows.dll"):
            require_installed(root, site / entry)
        if item["profile"] == "cuda":
            for entry in ("torch_cuda.dll", "cublas64_12.dll", "cudnn64_9.dll"):
                require_installed(root, site / "torch/lib" / entry)
    elif item.get("embedded") and kind == "ffmpeg-zip":
        from setup_media import FILES
        for name in FILES:
            require_installed(root, Path("ffmpeg") / name)


def check_installed_files(root, packages):
    """Check release paths, lengths and small revision refs without rereading model blobs."""
    for relative in (*REQUIRED, START, "config.json"):
        require_installed(root, relative)
    for item in packages.values():
        check_component(root, item)


def archive_sizes(item, media, downloads, notify):
    """Derive expected lengths from the original release, including valid empty assets."""
    if item.get("embedded") and item.get("kind") == "ffmpeg-zip":
        from setup_media import media_stream
        with media_stream(sys.executable) as source, zipfile.ZipFile(source) as archive:
            return {("ffmpeg/" + safe_member(entry).as_posix()): entry.file_size for entry in archive.infolist()}
    sizes = {}
    with verified_zip(item, media, downloads, notify) as archive:
        for entry in archive.infolist():
            path = safe_member(entry)
            if entry.is_dir():
                continue
            if item.get("kind") == "ffmpeg-zip":
                if path.parent.name.lower() != "bin" or (path.name.lower() not in ("ffmpeg.exe", "ffprobe.exe")
                                                         and path.suffix.lower() != ".dll"):
                    continue
                path = Path("ffmpeg/bin") / path.name
            sizes[path.as_posix()] = entry.file_size
    return sizes


def save_inventory(control, key, item, work, media, notify):
    if item.get("kind") in ("asr-files", "alignment-files"):
        return  # These already carry their own released file list and sizes.
    directory = control / "inventory"
    if is_reparse(directory) or is_reparse(directory / (key + ".json")):
        raise SetupError("В служебной папке установки обнаружена ссылка.")
    directory.mkdir(exist_ok=True)
    if item.get("kind") == "runtime-wheels":
        # pip generates Windows launchers, RECORDs and native-library helpers in
        # addition to the files listed in wheels. Capture its verified installation.
        sizes = {}
        for folder, _dirs, names in os.walk(work, onerror=_raise_walk_error):
            relative = Path(folder).relative_to(work)
            for name in names:
                path = relative / name
                sizes[path.as_posix()] = (work / path).stat().st_size
            notify("Запоминаем состав компонента " + key, 0)
    else:
        sizes = archive_sizes(item, media, control / "downloads", notify)
    atomic_json(directory / (key + ".json"), {"component": component_id(item), "sizes": sizes})


def _raise_walk_error(error):
    raise error


def check_staged_component(root, key, item, media, control, notify):
    inventory = control / "inventory" / (key + ".json")
    if is_reparse(inventory.parent) or is_reparse(inventory):
        raise SetupError("В служебной папке установки обнаружена ссылка.")
    if inventory.is_file():
        state = json.loads(inventory.read_text(encoding="utf-8"))
        if state.get("component") == component_id(item):
            for index, (name, size) in enumerate(state["sizes"].items()):
                path = Path(name)
                if path.anchor or ".." in path.parts or not path.parts:
                    raise SetupError("Повреждён список файлов компонента.")
                require_installed(root, path, size=size)
                if index % 256 == 0:
                    notify("Проверяем состав компонента " + key, index * 100 // len(state["sizes"]))
            check_component(root, item)
            return
    # Older installers did not record file sizes. Use the release metadata instead.
    if item.get("kind") in ("asr-files", "alignment-files", "runtime-wheels"):
        check_component(root, item)
        return
    for path, size in archive_sizes(item, media, control / "downloads", notify).items():
        require_installed(root, path, size)


def reusable_components(control, previous, identity):
    ready = control / "ready"
    if not isinstance(previous, dict) or is_reparse(ready) or not ready.is_dir():
        return set()
    if previous != identity and (identity.get("edition") != "full" or previous.get("edition") != "full"
                                 or (control / "stage").exists()):
        # Once assembly starts, ready and stage together hold the complete components.
        return set()
    old = previous.get("components", {})
    return {key for key, spec in identity["components"].items()
            if old.get(key) == spec and not is_reparse(ready / key) and (ready / key).is_dir()}


def remaining_space(control, packages, media, identity):
    if any(item.get("kind") == "runtime-wheels" for item in packages.values()):
        check_runtime_workdir(control / "work")
    checkpoint = control / "progress.json"
    state = {}
    if checkpoint.is_file() and not is_reparse(checkpoint):
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        reusable = reusable_components(control, state.get("identity"), identity)
        packages = {key: value for key, value in packages.items() if key not in reusable}
    model_links = not state.get("copy_models") and volume_supports_hardlinks(control.parent)
    return storage_estimate(packages, media, control / "downloads", model_links=model_links)


def has_interrupted_work(target, catalog):
    """Read-only hint; revalidate under the installer lock before removing any files."""
    path = Path(target).expanduser()
    if not path.is_absolute():
        return False
    requested = Path(os.path.abspath(path))
    path = windows_long_path(requested)
    control = path / STATE
    work = control / "work"
    checkpoint = control / "progress.json"
    lock = control / "install.lock"
    if path == path.parent or any(is_reparse(entry) for entry in (work, *work.parents, checkpoint, lock)):
        return False
    if not work.is_dir() or not lock.is_file() or not checkpoint.is_file() or not valid_owner(control):
        return False
    if any(os.path.lexists(control / name) for name in ("installed.json", "publishing.json", "uninstalling.json")):
        return False
    try:
        if any(entry != control for entry in path.iterdir()) and not previously_uninstalled(control, requested):
            return False
        progress = json.loads(checkpoint.read_text(encoding="utf-8"))
    except (ValueError, OSError, SetupError):
        return False
    return isinstance(progress, dict) and progress.get("identity") == full_identity(full_selection(catalog))


def recover_space(target, catalog, media, lock=install_lock):
    """Explicit retry may discard only an incomplete unpack; the download cache remains resumable."""
    if has_interrupted_work(target, catalog):
        control = windows_long_path(Path(os.path.abspath(Path(target).expanduser()))) / STATE
        with lock(control / "install.lock"):
            if has_interrupted_work(target, catalog):
                shutil.rmtree(control / "work")
    return full_space(target, catalog, media)


def _cleanup_checkpoint(target, packages):
    """Recognise only a full installation that has not started publishing files."""
    target = Path(target).expanduser()
    if not target.is_absolute():
        return None
    root = windows_long_path(Path(os.path.abspath(target)))
    control = root / STATE
    if root == root.parent or any(is_reparse(entry) for entry in (control, *control.parents)):
        return None
    if any(os.path.lexists(control / name) for name in ("installed.json", "publishing.json", "uninstalling.json")):
        return None
    lock = control / "install.lock"
    if is_reparse(lock) or not lock.is_file() or not valid_owner(control):
        return None
    checkpoints = [control / name for name in ("progress.json", "discarding.json")
                   if os.path.lexists(control / name)]
    if len(checkpoints) != 1 or is_reparse(checkpoints[0]) or not checkpoints[0].is_file():
        return None
    state = json.loads(checkpoints[0].read_text(encoding="utf-8"))
    identity = state.get("identity") if isinstance(state, dict) else None
    if (not isinstance(identity, dict) or identity.get("edition") != "full"
            or not isinstance(identity.get("components"), dict)
            or set(identity["components"]) != set(packages)):
        return None
    return checkpoints[0]


def cleanup_candidate(target, catalog):
    """Cheap, read-only hint for the wizard. Recheck under lock after confirmation."""
    try:
        return _cleanup_checkpoint(target, full_selection(catalog)) is not None
    except (KeyError, OSError, ValueError, SetupError):
        return False


def _check_private_tree(path):
    """Refuse links or junctions at any depth before deleting an installer staging area."""
    with os.scandir(path) as entries:
        for entry in entries:
            info = entry.stat(follow_symlinks=False)
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                raise SetupError("В служебной папке обнаружена ссылка. Очистка остановлена.")
            if stat.S_ISDIR(info.st_mode):
                _check_private_tree(entry.path)
            elif not stat.S_ISREG(info.st_mode):
                raise SetupError("В служебной папке обнаружен посторонний объект. Очистка остановлена.")


def discard_failed_install(target, catalog, lock=install_lock):
    """Discard a recognized, unpublished attempt when the user cancels or closes the wizard."""
    packages = full_selection(catalog)
    checkpoint = _cleanup_checkpoint(target, packages)
    if checkpoint is None:
        return False
    control = checkpoint.parent
    with lock(control / "install.lock"):
        checkpoint = _cleanup_checkpoint(target, packages)
        if checkpoint is None:
            return False
        discard_locked(checkpoint, packages, "Установка отменена. Временные файлы удалены.")
    return True


def discard_locked(checkpoint, packages, message):
    """Called under install.lock, before publishing. Retain the diagnostic journal."""
    control = checkpoint.parent
    downloads = control / "downloads"
    ready = control / "ready"
    areas = [control / name for name in ("work", "ready", "stage", "inventory")]
    for path in [downloads, *areas]:
        if is_reparse(path) or (path.exists() and not path.is_dir()):
            raise SetupError("Изменилась служебная папка. Очистка остановлена.")
    if ready.is_dir() and any(p.name not in packages or not p.is_dir() for p in ready.iterdir()):
        raise SetupError("В подготовленных компонентах есть неизвестные файлы. Очистка остановлена.")
    for path in areas:
        if path.is_dir():
            _check_private_tree(path)
    digests = cache_digests(packages, json.loads(checkpoint.read_text(encoding="utf-8")))
    cache_files = owned_cache_files(downloads, digests)
    # Detach the resume checkpoint before touching ready components. A crash or
    # locked file can then never make a half-erased component appear resumable.
    marker = control / "discarding.json"
    if checkpoint != marker:
        checkpoint.rename(marker)
    for path in areas:
        if path.is_dir():
            shutil.rmtree(path)
    for entry in cache_files:
        entry.unlink()
    marker.unlink()
    log_install_event(control, "setup", message)


def merge_prepared(source, target, *, repair=False):
    """Same-volume renames make assembly restartable, without a second copy of the models."""
    for path in source.iterdir():
        dest = target / path.name
        if is_reparse(dest) or is_reparse(path):
            raise SetupError("В папке компонентов обнаружена ссылка.")
        if not dest.exists():
            path.rename(dest)
        elif path.is_dir() and dest.is_dir():
            merge_prepared(path, dest, repair=repair)
            path.rmdir()
        elif repair and path.is_file() and dest.is_file():
            path.replace(dest)
        else:
            raise FatalInstallError(f"Два компонента содержат один и тот же файл: {dest.name}")


def verify_assembled(root, packages, media, control, notify):
    """Repair a single incomplete component while verified downloads are still available."""
    downloads = control / "downloads"
    work = control / "work"
    for key, item in packages.items():
        try:
            check_staged_component(root, key, item, media, control, notify)
        except IncompleteComponent as exc:
            log_install_event(control, key, str(exc))
            notify(f"Восстанавливаем компонент {key}…", 0)
            # A previous interrupted repair may have left only part of its staging tree.
            if work.is_dir():
                _check_private_tree(work)
                shutil.rmtree(work)
            work.mkdir()
            unpack_component(work, key, item, media, downloads, notify)
            check_staged_component(work, key, item, media, control, notify)
            merge_prepared(work, root, repair=True)
            work.rmdir()
            check_staged_component(root, key, item, media, control, notify)
            log_install_event(control, key, "Компонент восстановлен.")
    check_installed_files(root, packages)


def clear_preparation(control, *, keep_checkpoint=False):
    for name in ("work", "ready", "stage", "inventory"):
        path = control / name
        if is_reparse(path):
            raise SetupError("В служебной папке установки обнаружена ссылка.")
        if path.is_dir():
            shutil.rmtree(path)
    if not keep_checkpoint:
        (control / "progress.json").unlink(missing_ok=True)


def cleanup_after_install(control, packages):
    """A temporary file lock cannot turn a successfully published installation into a failure."""
    try:
        drop_downloads(control, packages)
        clear_preparation(control)
    except OSError as error:
        log_install_event(control, "setup", f"Установка готова. Отложена очистка временных файлов: {error}")


def install_full(target, catalog, media, notify=lambda label, value: None, lock=install_lock):
    packages = full_selection(catalog)
    return install_packages(resolve_install_target(target), packages, media, full_identity(packages), None,
                            catalog["default_model"], catalog["default_language"], notify, "", lock,
                            version=catalog.get("version"))


def valid_owner(control):
    owner = control / "owner"
    return (not is_reparse(owner) and owner.is_file()
            and owner.read_text(encoding="ascii") == "WhisperStenograff Setup 1")


def cached_python_resource(file, downloads, notify):
    """Make the validated interpreter archive available to tarfile on the destination drive."""
    from setup_media import PYTHON_RESOURCE_ID, media_stream

    cache = downloads / file["sha256"].lower()
    part = cache.with_suffix(".part")
    if is_reparse(cache) or is_reparse(part):
        raise SetupError("Недопустимая ссылка в папке загрузки.")
    if cache.is_file():
        try:
            with cache.open("rb") as source:
                copy_checked(source, None, file, lambda percent: notify("Проверяем архив Python", percent))
            return cache
        except IntegrityError:
            cache.unlink()
    # A previous network download or interrupted copy can be replaced from the EXE.
    # Remove the directory entry first, so that a hard link is never overwritten.
    part.unlink(missing_ok=True)
    with media_stream(sys.executable, PYTHON_RESOURCE_ID) as source:
        try:
            with part.open("xb") as output:
                copy_checked(source, output, file,
                             lambda percent: notify("Подготавливаем встроенный Python", percent))
        except IntegrityError as error:
            part.unlink(missing_ok=True)
            raise IntegrityError("Повреждён встроенный Python. Скачайте установщик заново.") from error
    part.replace(cache)
    return cache


def unpack_component(stage, key, item, media, downloads, notify):
    if item.get("kind") == "runtime-wheels":
        import runtime_install

        def fetch(url, filename, size, sha256):
            file = {"url": url, "filename": filename, "size": size, "sha256": sha256}
            check_artifact(file)
            if sha256 == item.get("embedded_python"):
                return cached_python_resource(file, downloads, notify)
            with verified_file(file, media, downloads, notify) as source:
                return Path(source.name)

        def packages_done(count, total):
            notify(f"Установлено пакетов движка: {count} из {total}", count * 100 // max(1, total))

        return runtime_install.install_runtime(stage, item["profile"], bundle_dir() / "packaging",
                                               fetch, lambda msg: notify(msg, 0), packages_done=packages_done)
    if item.get("kind") == "alignment-files":
        return install_alignment(item, media, downloads, stage, notify)
    if item.get("kind") == "ffmpeg-zip":
        return install_ffmpeg(item, media, downloads, stage, notify)
    if item.get("kind") == "asr-files":
        return install_model(item, media, downloads, stage, notify)
    with verified_zip(item, media, downloads, notify) as archive:
        infos = archive.infolist()
        total = sum(info.file_size for info in infos)
        if total > shutil.disk_usage(stage).free:
            raise SetupError(f"Не хватает места для {key}. Освободите место и повторите установку.")
        done = 0
        for info in infos:
            destination = stage / safe_member(info)
            if info.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, destination.open("xb") as out:
                while chunk := source.read(CHUNK):
                    out.write(chunk)
                    done += len(chunk)
                    notify("Устанавливаем " + key, done * 100 // max(total, 1))


def log_install_event(control, component, message):
    from datetime import datetime
    log_path = control / "install.log"
    if is_reparse(log_path):
        return
    text = re.sub(r"https?://\S+|hf_[A-Za-z0-9_]+", "[скрыто]", message)
    try:
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"{datetime.now().isoformat(timespec='seconds')} {component} · {text}\n")
    except OSError:
        pass


def complete_windows_registration(root, version):
    if version is None or os.name != "nt":
        return True
    try:
        register_installation(root, version)
    except OSError as error:
        log_install_event(windows_long_path(root) / STATE, "Windows", f"Не удалось зарегистрировать удаление: {error}")
        return False
    return True


def rollback_failed_setup(target, packages, cause, notify):
    """Keep the original failure and roll back only while the same setup owns the lock."""
    checkpoint = _cleanup_checkpoint(target, packages)
    if checkpoint is None:
        return SetupError(str(cause))
    # A pause or window close requested while a component was failing takes precedence.
    notify("Отменяем установку после ошибки комплекта…", 0)
    marker = checkpoint.with_name("discarding.json")
    try:
        checkpoint.replace(marker)
        discard_locked(marker, packages, "Временные файлы удалены после ошибки комплекта.")
    except (OSError, ValueError, SetupError) as error:
        log_install_event(checkpoint.parent, "setup", f"Автоматическая очистка прервана: {error}")
        return FatalInstallError(f"{cause}\nНе удалось завершить автоматическую очистку. "
                                 f"При следующем открытии выберите ту же папку и нажмите «Продолжить».\n{error}")
    return FatalInstallError(f"{cause}\nФайлы незавершённой установки удалены автоматически. Журнал сохранён.")


def install_packages(target, packages, media, identity, profile, model, language, notify, token, lock=install_lock,
                     *, version=None):
    requested = Path(os.path.abspath(Path(target).expanduser()))
    target = windows_long_path(requested)
    if target == target.parent or any(is_reparse(entry) for entry in (target, *target.parents)):
        raise SetupError("Выберите отдельную папку программы без ссылок в пути.")
    target.mkdir(parents=True, exist_ok=True)
    control = target / STATE
    owner = control / "owner"
    if not control.exists():
        if any(target.iterdir()):
            raise SetupError("Папка не пуста. Выберите пустую папку для установки.")
        control.mkdir()
        owner.write_text("WhisperStenograff Setup 1", encoding="ascii")
    if is_reparse(control) or not valid_owner(control):
        raise SetupError("Эта папка занята. Выберите пустую папку.")
    with lock(control / "install.lock"):
        if os.path.lexists(control / "uninstalling.json"):
            raise SetupError("Сначала завершите начатое удаление Stenograff через настройки Windows.")
        if os.path.lexists(control / "discarding.json"):
            raise CancellationPending("Предыдущая очистка прервалась. Мастер завершит её при продолжении.")
        log_install_event(control, "setup", "Установка или возобновление")
        receipt = control / "installed.json"
        publishing = control / "publishing.json"
        reinstall = previously_uninstalled(control, requested)
        if publishing.exists():
            previous = json.loads(publishing.read_text(encoding="utf-8"))
            if previous["identity"] != identity:
                raise SetupError("Завершите прерванную установку прежним комплектом в этой папке.")
            verify = None
            if identity.get("edition") == "full" and not receipt.exists():
                if reinstall:
                    verify = lambda: check_installed_files(target, packages)
                else:
                    verify = lambda: verify_assembled(target, packages, media, control, notify)
            finish_install(target, control, previous["paths"], identity, verify,
                           inventory=previous.get("uninstall"), reinstall=reinstall)
        if receipt.exists():
            if json.loads(receipt.read_text(encoding="utf-8")) != identity:
                raise SetupError("Здесь установлен другой комплект. Для новой установки выберите другую папку.")
            if identity.get("edition") == "full":
                check_installed_files(target, packages)
            elif not all((target / name).is_file() for name in (*REQUIRED, START)):
                raise SetupError("В установленной программе отсутствуют файлы. Выберите другую папку.")
            if token:
                cfg_path = target / "config.json"
                settings = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
                settings.update(hf_token=token, diarize=True)
                atomic_json(cfg_path, settings)
            cleanup_after_install(control, packages)
            if getattr(notify, "download_progress", None) is not None:
                notify.download_progress(DownloadProgress(0, 0, "local"))
            complete_windows_registration(requested, version)
            return requested
        if not reinstall and any(path != control for path in target.iterdir()):
            raise SetupError("Папка не пуста. Выберите другую папку.")
        if reinstall and os.path.lexists(target / "config.json"):
            require_installed(target, "config.json")
        downloads = control / "downloads"
        stage = control / "stage"
        work, ready, checkpoint = control / "work", control / "ready", control / "progress.json"
        if any(is_reparse(path) for path in (downloads, stage, work, ready, checkpoint)):
            raise SetupError("Повреждён рабочий каталог установщика. Выберите другую папку.")
        downloads.mkdir(exist_ok=True)
        progress = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.is_file() else {}
        if progress.get("identity") != identity:
            # Record cache ownership before clear_preparation can remove the previous
            # checkpoint. The new checkpoint still recognises retained older payloads.
            digest_list = sorted(cache_digests(packages, progress))
            reusable = reusable_components(control, progress.get("identity"), identity)
            device = profile or "cpu"
            if reusable:
                # Upgrade only changed payloads. A package name alone is insufficient.
                for part in ready.iterdir():
                    if not part.is_dir() or is_reparse(part):
                        raise SetupError("Не удалось проверить подготовленные компоненты.")
                    if part.name not in reusable:
                        shutil.rmtree(part)
                if any(packages[key].get("kind") == "runtime-wheels" for key in reusable):
                    device = progress.get("device", device)
            else:
                clear_preparation(control, keep_checkpoint=True)
            progress = {"identity": identity, "device": device, "cache_digests": digest_list}
            atomic_json(checkpoint, progress)
        elif "cache_digests" not in progress:
            progress["cache_digests"] = sorted(cache_digests(packages, progress))
            atomic_json(checkpoint, progress)
        if work.is_dir():
            shutil.rmtree(work)
        if getattr(notify, "download_progress", None) is not None:
            notify = _InstallDownloads(notify, packages, media, downloads, ready)
        _, peak = remaining_space(control, packages, media, identity)
        free = shutil.disk_usage(target).free
        if peak > free:
            raise SetupError(f"На время установки нужно {transfer_size(peak, overall=True)}, "
                             f"свободно {transfer_size(free, overall=True)}. "
                             f"Освободите ещё {transfer_size(peak - free, overall=True)} или выберите другой диск.")
        ready.mkdir(exist_ok=True)
        try:
            active = "app"
            for key, item in packages.items():
                active = key
                if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", key) or PureWindowsPath(key).is_reserved():
                    raise FatalInstallError("Некорректное имя компонента.")
                notify(f"component:{key}:start", 0)
                log_install_event(control, key, "Подготовка компонента")
                if not (ready / key).is_dir():
                    work.mkdir()
                    capability = unpack_component(work, key, item, media, downloads, notify)
                    if profile is None and item.get("kind") == "runtime-wheels":
                        progress["device"] = "cuda" if capability == "cuda" else "cpu"
                        atomic_json(checkpoint, progress)
                    if identity.get("edition") == "full":
                        save_inventory(control, key, item, work, media, notify)
                    work.rename(ready / key)
                log_install_event(control, key, "Компонент готов")
                notify(f"component:{key}:done", 100)
            stage.mkdir(exist_ok=True)
            for key in packages:
                merge_prepared(ready / key, stage)
            profile = progress["device"]
            if identity.get("edition") != "full":
                for name in REQUIRED:
                    if not (stage / name).is_file():
                        raise FatalInstallError("В установочном комплекте отсутствует " + name)
            settings = {"model": model, "language": language, "device": profile,
                        "compute_type": "int8" if profile == "cpu" else "float16", "batch_size": 1,
                        "diarize": bool(token), "background_cpu": profile == "cpu", "cpu_threads": min(2, os.cpu_count() or 1)}
            if token:
                settings["hf_token"] = token
            atomic_json(stage / "config.json", settings)
            (stage / START).write_bytes(b'@echo off\r\nsetlocal DisableDelayedExpansion\r\n'
                                        b'pushd "%~dp0" || exit /b 1\r\n'
                                        b'start "" "runtime\\pythonw.exe" -E -s -B "app.py"\r\npopd\r\n')
            # Honor a pause/close received during assembly before committing to publication.
            notify("Завершаем подготовку файлов…", 100)
            if identity.get("edition") == "full":
                verify_assembled(stage, packages, media, control, notify)
            inventory = None
            if version is not None:
                require_installed(stage, UNINSTALL_EXE)
                inventory = uninstall_inventory(stage, requested)
            if reinstall and (target / "config.json").is_file():
                (stage / "config.json").unlink()
            if reinstall:
                check_reinstall_conflicts(stage, target)
            paths = [entry.name for entry in stage.iterdir()]
            atomic_json(publishing, {"paths": paths, "identity": identity, "uninstall": inventory})
            finish_install(target, control, paths, identity, inventory=inventory, reinstall=reinstall)
            log_install_event(control, "setup", "Установка завершена")
        except Exception as exc:
            fatal = isinstance(exc, (FatalInstallError, ValueError, zipfile.BadZipFile, tarfile.TarError))
            detail = str(exc)
            command_error = exc if isinstance(exc, RuntimeCommandError) else exc.__cause__
            if isinstance(command_error, RuntimeCommandError):
                log_install_event(control, active, command_error.diagnostic)
            else:
                log_install_event(control, active, detail if fatal or isinstance(exc, SetupError) else type(exc).__name__)
            if fatal and identity.get("edition") == "full":
                raise rollback_failed_setup(target, packages, detail, notify) from exc
            if work.is_dir() and not is_reparse(work):
                try:
                    shutil.rmtree(work)
                except OSError as cleanup_error:
                    log_install_event(control, active, f"Незавершённая распаковка сохранена: {cleanup_error}")
            raise
        cleanup_after_install(control, packages)
        complete_windows_registration(requested, version)
    return requested


def launch_installed(root):
    # A frozen setup normally injects its own DLL search path into children.
    # The installed GUI has a different Python runtime and its own Qt plugins.
    frozen = os.name == "nt" and getattr(sys, "frozen", False)
    if frozen:
        import ctypes
        ctypes.windll.kernel32.SetDllDirectoryW(None)
    try:
        subprocess.Popen([str(root / "runtime/pythonw.exe"), "-E", "-s", "-B", str(root / "app.py")],
                         cwd=root, close_fds=True)
    finally:
        if frozen:
            ctypes.windll.kernel32.SetDllDirectoryW(str(bundle_dir()))


def connect_speakers(root, token, notify, lock=install_lock):
    from setup_speakers import FILES, _directory, _NoRedirect, download_speakers, ModelAccessError

    root = windows_long_path(Path(root).resolve())
    config = root / "config.json"
    if not config.is_file() or not (root / STATE / "installed.json").is_file():
        raise SetupError("Сначала завершите установку Stenograff.")
    with lock(root / STATE / "install.lock"):
        if os.path.lexists(root / STATE / "uninstalling.json"):
            raise SetupError("Сначала завершите начатое удаление Stenograff.")
        log_install_event(root / STATE, "Community-1", "Проверка доступа")
        try:
            download_speakers(root, token.strip(), notify, opener=setup_tls.build_opener(_NoRedirect()),
                              fetch_file=fetch_partial, check_headers=wait_for_headers)
        except SetupError as exc:
            log_install_event(root / STATE, "Community-1", str(exc))
            raise
        except ModelAccessError as exc:
            log_install_event(root / STATE, "Community-1", str(exc))
            raise SetupError(str(exc)) from None
        inventory = root / STATE / "uninstall.json"
        if inventory.is_file() and not is_reparse(inventory):
            directory = _directory(root).relative_to(root)
            paths = [directory / name for name, _, _ in FILES] + [directory / ".ready"]
            owned = json.loads(inventory.read_text(encoding="utf-8"))
            owned["files"] = sorted(set(owned["files"]) | {path.as_posix() for path in paths})
            owned["dirs"] = sorted(set(owned["dirs"]) | {
                parent.as_posix() for path in paths for parent in path.parents if parent != Path(".")
            })
            atomic_json(inventory, owned)
        settings = json.loads(config.read_text(encoding="utf-8"))
        settings.update(hf_token=token.strip(), diarize=True)
        atomic_json(config, settings)
        log_install_event(root / STATE, "Community-1", "Модель проверена и готова")


def discard_unfinished_speakers(root, lock=install_lock):
    """Remove only unfinished Community-1 downloads after this wizard's optional step."""
    from setup_speakers import FILES, _directory, _matches

    path = Path(root)
    if not path.is_absolute():
        return False
    root = windows_long_path(Path(os.path.abspath(path)))
    control = root / STATE
    receipt = control / "installed.json"
    lock_path = control / "install.lock"
    directory = _directory(root)
    if any(is_reparse(entry) for entry in (receipt, lock_path, control, directory, *directory.parents)):
        raise SetupError("Не удалось проверить папку загрузки модели спикеров.")
    if not valid_owner(control) or not receipt.is_file() or not lock_path.is_file() or not directory.is_dir():
        return False
    with lock(lock_path):
        if os.path.lexists(directory / ".ready"):
            return False
        files = []
        for name, size, digest in FILES:
            dest = directory / name
            partial = dest.with_suffix(dest.suffix + ".part")
            if any(is_reparse(entry) for entry in (dest, partial, *dest.parents)):
                raise SetupError("В папке загрузки модели спикеров обнаружена ссылка.")
            if partial.is_file():
                files.append(partial)
            # A completed fragment is installer-owned only when it matches the manifest.
            if _matches(dest, size, digest):
                files.append(dest)
        for file in files:
            file.unlink(missing_ok=True)
        if files:
            log_install_event(control, "Community-1", "Файлы незавершённой загрузки модели удалены.")
        return bool(files)


def gui(media, catalog):
    from setup_wizard_ui import run
    run(media, catalog)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Установка Stenograff")
    parser.add_argument("--install-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        media, catalog = read_catalog()
        if args.install_dir is None:
            gui(media, catalog)
        else:
            root = install_full(args.install_dir, catalog, media)
            if sys.stdout:
                print(root)
        return 0
    except Exception as exc:
        if args.install_dir is None:
            from tkinter import messagebox
            messagebox.showerror("Не удалось установить Stenograff", str(exc))
        elif sys.stderr:
            print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    # The wizard imports this module for the backend. Reuse the script instance
    # when launched directly or from PyInstaller.
    sys.modules["setup_windows"] = sys.modules[__name__]
    raise SystemExit(main())
