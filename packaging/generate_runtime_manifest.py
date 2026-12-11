"""Refresh release metadata on Windows x64, with the tested Python 3.11 toolchain.

Build tools for the bundled pure Python wheel: setuptools 75.8.0, wheel 0.45.1.
Only public package metadata, the 117 KB ANTLR source, and its license are fetched.
"""
import gzip
import concurrent.futures
import hashlib
from html.parser import HTMLParser
import json
import io
import tarfile
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from urllib.error import URLError

from pip._vendor.packaging.tags import sys_tags
from pip._vendor.packaging.utils import parse_wheel_filename

HERE = Path(__file__).resolve().parent
TAGS = {tag: i for i, tag in enumerate(sys_tags())}
PYTHON_FILE = "cpython-3.11.18+20261208-x86_64-pc-windows-msvc-install_only.tar.gz"
PYTHON = dict(
    filename=PYTHON_FILE,
    url="https://github.com/astral-sh/python-build-standalone/releases/download/20261208/"
    + urllib.parse.quote(PYTHON_FILE),
    size=49185412,
    sha256="9a4d936b6e4a476bb389c05dc4b09bdc5af438dc9324fc0f780a8060d1449141",
)
ANTLR_SOURCE_SHA = "f224469b4168294902bb1efa80a8bf7855f24c99aef99cbefc1bcd3cce77881b"


def read_url(url, limit):
    cache = Path(tempfile.gettempdir()) / "stenograff-index-metadata"
    cache.mkdir(exist_ok=True)
    cached = cache / hashlib.sha256(url.encode()).hexdigest()
    if cached.exists():
        return cached.read_bytes()
    request = urllib.request.Request(url, headers={"Accept-Encoding": "gzip"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                data = response.read(limit + 1)
                if response.headers.get("Content-Encoding") == "gzip":
                    data = gzip.decompress(data)
            break
        except (URLError, TimeoutError) as error:
            if attempt == 2:
                raise RuntimeError(f"Metadata download failed for {url}") from error
    if len(data) > limit:
        raise ValueError(f"Oversize response for {url}")
    cached.write_bytes(data)
    return data


def package_file(line):
    name, version = line.split("==")
    data = json.loads(read_url(f"https://pypi.org/pypi/{name}/{version}/json", 4_000_000))
    files = data["urls"]
    if name == "antlr4-python3-runtime":
        source = next(f for f in files if f["digests"]["sha256"] == ANTLR_SOURCE_SHA)
        return build_antlr(source)

    candidates = []
    for package in files:
        if not package["filename"].endswith(".whl") or package.get("yanked"):
            continue
        _, _, _, tags = parse_wheel_filename(package["filename"])
        matches = [TAGS[t] for t in tags if t in TAGS]
        if matches:
            candidates.append((min(matches), package["filename"], package))
    if not candidates:
        raise ValueError(f"No Windows x64 CPython 3.11 wheel for {line}")
    package = min(candidates)[2]
    print(name, version, flush=True)
    return dict(filename=package["filename"], url=package["url"],
                size=package["size"], sha256=package["digests"]["sha256"])


def build_antlr(source):
    archive = read_url(source["url"], 200_000)
    if hashlib.sha256(archive).hexdigest() != ANTLR_SOURCE_SHA:
        raise ValueError("Unexpected ANTLR source")
    with tempfile.TemporaryDirectory() as temp:
        dest = Path(temp)
        with tarfile.open(fileobj=io.BytesIO(archive)) as sdist:
            sdist.extractall(dest, filter="data")
        project = dest / "antlr4-python3-runtime-4.9.3"
        license_data = read_url("https://raw.githubusercontent.com/antlr/antlr4/4.9.3/LICENSE.txt", 4000)
        if hashlib.sha256(license_data).hexdigest() != "b1b379fcaf3219593a4c433feb1b35c780bed23fafaae440b1ae2771a9521e3a":
            raise ValueError("Unexpected ANTLR license")
        (project / "LICENSE.txt").write_bytes(license_data)
        env = dict(os.environ, SOURCE_DATE_EPOCH="1704067200", PYTHONDONTWRITEBYTECODE="1")
        subprocess.run([sys.executable, "-m", "pip", "--isolated", "wheel", "--no-index",
                        "--no-deps", "--no-build-isolation", "--disable-pip-version-check",
                        "--no-cache-dir", "--wheel-dir", temp, str(project)], env=env, check=True)
        wheel = next(dest.glob("*.whl"))
        result = HERE / wheel.name
        result.write_bytes(wheel.read_bytes())
        return dict(filename=wheel.name, url=None, size=wheel.stat().st_size,
                    sha256=hashlib.sha256(wheel.read_bytes()).hexdigest())


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)


def torch_file(index, name):
    version = "0.23.0" if name == "torchvision" else "2.8.0"
    filename = f"{name}-{version}+{index}-cp311-cp311-win_amd64.whl"
    base = f"https://download.pytorch.org/whl/{index}/{name}/"
    links = Links()
    links.feed(read_url(base, 12_000_000).decode("utf-8"))
    for link in links.links:
        url, frag = urllib.parse.urldefrag(urllib.parse.urljoin(base, link))
        if urllib.parse.unquote(Path(urllib.parse.urlsplit(url).path).name) != filename:
            continue
        sha = urllib.parse.parse_qs(frag)["sha256"][0]
        if len(sha) != 64:
            raise ValueError(f"No SHA-256 for {filename}")
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as resp:
            size = int(resp.headers["Content-Length"])
        return dict(filename=filename, url=url, size=size, sha256=sha)
    raise ValueError(f"Missing wheel {filename}")


def main():
    if sys.version_info[:2] != (3, 11) or platform.system() != "Windows" or platform.machine() != "AMD64":
        sys.exit("Run the metadata generator on Windows x64 with CPython 3.11.")
    requirements = [line.strip() for line in (HERE / "runtime-common.lock").read_text().splitlines()
                    if line.strip() and not line.startswith("#")]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        common = list(pool.map(package_file, requirements))
        jobs = {backend: [pool.submit(torch_file, index, name)
                          for name in ("torch", "torchaudio", "torchvision")]
                for backend, index in (("cpu", "cpu"), ("cuda", "cu126"))}
        result = {"format": 1, "python": PYTHON, "common": common}
        result.update({k: [f.result() for f in fs] for k, fs in jobs.items()})
    dest = HERE / "runtime-manifest.json"
    dest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(dest, len(common), "common wheels")


if __name__ == "__main__":
    main()
