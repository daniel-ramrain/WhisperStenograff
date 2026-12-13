"""Build Stenograff Setup for Windows with pinned FFmpeg and CPython resources."""
import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

from setup_integration import UNINSTALL_EXE
from setup_media import FILES as MEDIA_FILES, PYTHON_RESOURCE_ID, RESOURCE_ID, media_stream

ROOT = Path(__file__).resolve().parent
PACKAGING = ROOT / "packaging"
EXE_NAME = "Stenograff-Setup"
MANIFEST = "setup-manifest.json"
TRUSTSTORE_WHEEL = "truststore-0.10.4-py3-none-any.whl"
TRUSTSTORE_SHA256 = "adaeaecf1cbb5f4de3b1959b42d41f6fab57b2b1666adb59e89cb0b53361d981"
APP_FILES = (
    "app.py", "transcribe.py", "paths.py", "cli_anim.py", "setup_speakers.py", "setup_sizes.py",
    "windows_paths.py", "logo_stenograf.png",
    "LICENSE", "assets/app.ico", "assets/launcher.ico", "assets/checked.svg",
    "assets/partial.svg", "ui/recording_rename.py",
)
GUIDE_FILES = ("index.html", "accept.png", "token-list.png", "token.png", "settings.png",
               "LICENSE-Apache-2.0.txt")
INSTALLER_GUIDE_FILES = (
    "steps.json", "community-access-granted-full.png", "community-agreement-full.png",
    "hf-token-copy.png", "hf-token-create.png", "hf-token-list.png",
    "hf-token-profile-menu.png", "hf-token-profile-settings.png", "hf-token-select-read.png",
    "hugging-face-home.png", "hugging-face-human-check.png", "hugging-face-profile.png",
    "hugging-face-sign-up.png", "hugging-face-verify-email.png", "hugging-face-welcome.png",
    "stenograff-token-entry.png",
)
RUNTIME_FILES = (
    "runtime-manifest.json", "antlr4_python3_runtime-4.9.3-py3-none-any.whl",
)
PUNKT_ROOT = ROOT / "assets/nltk_data/tokenizers"
PUNKT_FILES = ("punkt_tab/README", *(
    f"punkt_tab/{language}/{table}"
    for language in ("english", "russian")
    for table in ("abbrev_types.txt", "collocations.tab", "ortho_context.tab", "sent_starters.txt")
))
# RU/EN entries from upstream nltk_data punkt_tab.zip, including its attribution.
PUNKT_CONTENT_SHA256 = "d2355d01549cabc7ff32f4881074a4319341615cbf7e2e4cd936486797c7237f"
# Installed CPython and wheels measured on a full Windows x64 installation.
# Keep the measurement tied to the exact runtime inputs, independent of JSON formatting.
MEASURED_RUNTIME_MANIFEST = "e60dc7b89aecbbfb7381878e3bbde653b66102fbba7b5ac5e60a8b5ac7d0bc6b"
MEASURED_FULL_RUNTIME_BYTES = 8_095_257_031
FFMPEG_URL = (
    "https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/"
    "autobuild-2026-12-09-12-43/ffmpeg-n8.1.4-6-gb017be31ff-win64-lgpl-8.1.zip"
)
FFMPEG_SIZE = 171096498
FFMPEG_SHA256 = "4969ec834ae09d175e339f8fa08c8a22ef789016a949c05dfaee7182d4d286e7"
EN_CHECKPOINT = "wav2vec2_fairseq_base_ls960_asr_ls960.pth"
EN_SHA256 = "488fd4f16de84438ffc945334278c1b9fb9b7159a806c1080b16111a958c945d"
RU_REPO = "jonatasgrosman/wav2vec2-large-xlsr-53-russian"
RU_REVISION = "2329100508896c6d9b157019803ab5601e6f3406"
RU_FILES = {
    "config.json": (1782, "9f02bcac826a79be1bc20cff20fb2ed830f3538ec282c65050f9195d61499deb"),
    "preprocessor_config.json": (262, "ca5999a45e98bb76ea87a461ba28a23ad32a5bb9f733b8e0f6546ff38b6c612d"),
    "pytorch_model.bin": (1262093719, "d1cdb1a7921de7d363f967a9b0101a713602e109dba62b6f3f9ae2e0b2df0c1c"),
    "special_tokens_map.json": (85, "bb7068de1150661a10b55f9e4b12a0e77af8bf91f5e45e1b58afaf1d0e17f675"),
    "vocab.json": (387, "3def5e6b6c6fcbe9a674e58b8f7f9e608742414db0188ec50bb3ac565612f0d7"),
}


def guide_paths():
    return [PACKAGING / "hf-guide" / name for name in GUIDE_FILES]


@contextmanager
def build_truststore(scratch):
    """Use the same pinned certificate verifier for build downloads and the frozen EXE."""
    libraries = scratch / "build-libs"
    with (PACKAGING / TRUSTSTORE_WHEEL).open("rb") as source:
        verify_archive(source, {"size": 18660, "sha256": TRUSTSTORE_SHA256}, TRUSTSTORE_WHEEL)
        with zipfile.ZipFile(source) as wheel:
            wheel.extractall(libraries)
    sys.path.insert(0, str(libraries))
    try:
        yield libraries
    finally:
        sys.path.remove(str(libraries))


def application_sources():
    # User configuration, logs, outputs, model caches, and loose local scripts
    # never enter the archive. Newly added product files must be explicit.
    tracked = subprocess.check_output(
        ["git", "-C", str(ROOT), "ls-files", "-z", "--", "ui/*.py"]
    ).decode("utf-8").split("\0")
    if "ui/main_window.py" not in tracked:
        raise ValueError("Build from the product's Git working tree")
    for name in dict.fromkeys((*APP_FILES, *(path for path in tracked if path))):
        yield ROOT / name
    yield from guide_paths()
    digest = hashlib.sha256()
    for name in sorted(PUNKT_FILES):
        source = PUNKT_ROOT / name
        digest.update(name.encode("ascii") + b"\0" + hashlib.sha256(source.read_bytes()).digest())
        yield source
    if digest.hexdigest() != PUNKT_CONTENT_SHA256:
        raise ValueError("Unexpected content in the Russian/English Punkt tables")


def write_application(scratch, uninstaller=None):
    members = {}
    for file in application_sources():
        if not file.resolve().is_relative_to(ROOT):
            raise ValueError(f"Application file resolves outside the project: {file}")
        members[file.relative_to(ROOT).as_posix()] = file
    if uninstaller is not None:
        with uninstaller.open("rb") as stream:
            if stream.read(2) != b"MZ":
                raise ValueError("The uninstaller is missing its Windows executable header")
        members[UNINSTALL_EXE] = uninstaller
    path = scratch / "app.zip"
    installed_size = 0
    with zipfile.ZipFile(path, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, file in sorted(members.items()):
            info = zipfile.ZipInfo(name)
            info.create_system = 0
            info.external_attr = 0x20
            data = file.read_bytes()
            installed_size += len(data)
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"filename": path.name, "size": path.stat().st_size, "sha256": digest, "installed_size": installed_size}


def asr_files(spec):
    repo, rev = spec["repo"], spec["revision"]
    return {
        "kind": "asr-files", "repo": repo, "revision": rev,
        "files": [
            {"filename": name, "url": f"https://huggingface.co/{repo}/resolve/{rev}/{name}", **info}
            for name, info in spec["files"].items()
        ],
    }


def alignment():
    # The English torchaudio bundle uses TORCH_HOME. The Russian transformers
    # model uses TRANSFORMERS_CACHE (one level above HF_HUB_CACHE).
    english = {
        "kind": "alignment-files",
        "files": [{
            "filename": EN_CHECKPOINT,
            "destination": f"models-cache/torch/hub/checkpoints/{EN_CHECKPOINT}",
            "url": f"https://download.pytorch.org/torchaudio/models/{EN_CHECKPOINT}",
            "size": 377664473, "sha256": EN_SHA256,
        }],
    }
    directory = "models-cache/huggingface/models--" + RU_REPO.replace("/", "--")
    russian = {
        "kind": "alignment-files",
        "reference": {"destination": directory + "/refs/main", "revision": RU_REVISION},
        "files": [
            {"filename": name, "destination": f"{directory}/snapshots/{RU_REVISION}/{name}",
             "url": f"https://huggingface.co/{RU_REPO}/resolve/{RU_REVISION}/{name}",
             "size": size, "sha256": digest}
            for name, (size, digest) in RU_FILES.items()
        ],
    }
    return {"align-ru": russian, "align-en": english}


def verify_archive(stream, spec, label):
    if stream.seek(0, os.SEEK_END) != spec["size"]:
        raise ValueError(f"Incorrect size for {label}")
    stream.seek(0)
    if hashlib.file_digest(stream, "sha256").hexdigest() != spec["sha256"]:
        raise ValueError(f"Incorrect SHA-256 for {label}")


def download_archive(url, destination):
    from setup_tls import build_opener
    from setup_windows import SafeRedirect
    with build_opener(SafeRedirect()).open(url, timeout=75) as response, destination.open("xb") as file:
        shutil.copyfileobj(response, file, 1024 * 1024)


def prepare_media(source, scratch):
    """Keep the original executables and licenses. Leave ffplay and development files out."""
    with source.open("rb") as stream:
        verify_archive(stream, {"size": FFMPEG_SIZE, "sha256": FFMPEG_SHA256}, "pinned FFmpeg archive")
    prefix = FFMPEG_URL.rsplit("/", 1)[1].removesuffix(".zip")
    destination = scratch / "ffmpeg-win64.zip"
    installed_size = 0
    with zipfile.ZipFile(source) as upstream, zipfile.ZipFile(destination, "x", zipfile.ZIP_DEFLATED) as out:
        for name in MEDIA_FILES:
            if name in ("COPYING.GPLv3.txt", "SOURCES.txt"):
                reader = (PACKAGING / "media-licenses" / name).open("rb")
            else:
                reader = upstream.open(f"{prefix}/{name}")
            with reader, out.open(name, "w") as writer:
                shutil.copyfileobj(reader, writer, 1024 * 1024)
            installed_size += out.getinfo(name).file_size
    with destination.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"kind": "ffmpeg-zip", "embedded": True, "filename": destination.name,
            "size": destination.stat().st_size, "sha256": checksum, "installed_size": installed_size}


def python_archive_info(source, spec):
    with source.open("rb") as stream:
        verify_archive(stream, spec, "pinned CPython archive")
    installed_size = 0
    programs = set()
    with tarfile.open(source, "r|gz") as archive:
        for member in archive:
            if member.isfile():
                installed_size += member.size
                if member.name in ("python/python.exe", "python/pythonw.exe"):
                    programs.add(member.name)
    if len(programs) != 2:
        raise ValueError("Pinned CPython archive is missing the Windows interpreter")
    return {"embedded_python": spec["sha256"], "python_installed_size": installed_size}


def application_version():
    app = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
    for node in ast.walk(app):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "setApplicationVersion" and len(node.args) == 1):
            value = node.args[0]
            if isinstance(value, ast.Constant) and isinstance(value.value, str) and value.value:
                return value.value
    raise ValueError("The application must declare its version in app.py")


def make_manifest(app, ffmpeg, python=None):
    catalog = json.loads((PACKAGING / "asr-models.json").read_text(encoding="utf-8"))
    profiles = {name: "runtime-" + name for name in ("cpu", "cuda")}
    models = {name: "asr-" + name for name in catalog}
    parts = {
        "app": app,
        "ffmpeg": ffmpeg,
        **alignment(),
    }
    for profile, key in profiles.items():
        parts[key] = {"kind": "runtime-wheels", "profile": profile, **(python or {})}
    runtime = json.loads((PACKAGING / "runtime-manifest.json").read_text(encoding="utf-8"))
    fingerprint = hashlib.sha256(json.dumps(runtime, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if fingerprint == MEASURED_RUNTIME_MANIFEST:
        parts[profiles["cuda"]]["installed_size"] = MEASURED_FULL_RUNTIME_BYTES
    for model, spec in catalog.items():
        parts[models[model]] = asr_files(spec)
    return {
        "format": 1, "version": application_version(), "components": parts, "common": ["app", "ffmpeg"],
        "profiles": profiles, "models": models, "languages": {"ru": "align-ru", "en": "align-en"},
        "default_model": "small", "default_language": "ru",
    }


def pyinstaller_command(scratch, name):
    return [
        sys.executable, "-m", "PyInstaller", "--onefile", "--windowed",
        "--name", name, "--icon", str(ROOT / "assets/launcher.ico"),
        "--workpath", str(scratch / "work"), "--specpath", str(scratch),
        "--distpath", str(scratch / "dist"),
    ]


def build_uninstaller(scratch, env):
    cmd = pyinstaller_command(scratch, Path(UNINSTALL_EXE).stem)
    cmd.append(str(ROOT / "setup_uninstall.py"))
    subprocess.run(cmd, check=True, env=env, cwd=ROOT)
    return scratch / "dist" / UNINSTALL_EXE


def build(output, ffmpeg_archive=None, python_archive=None):
    if sys.platform != "win32" or sys.version_info < (3, 11):
        raise ValueError("Build on Windows with Python 3.11+ and PyInstaller installed")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    inputs = [(PACKAGING / name, "packaging") for name in RUNTIME_FILES]
    inputs += [(PACKAGING / "hf-guide" / name, "packaging/hf-guide") for name in INSTALLER_GUIDE_FILES]
    inputs += [(ROOT / "assets/app.ico", "assets")]
    for path, _ in inputs:
        if not path.is_file():
            raise ValueError(f"Missing release input: {path}")
    with (tempfile.TemporaryDirectory(prefix=".setup-build-", dir=output) as temp,
          build_truststore(Path(temp)) as libraries):
        scratch = Path(temp)
        inputs.append((libraries / "truststore-0.10.4.dist-info/licenses/LICENSE", "licenses/truststore"))
        if ffmpeg_archive is None:
            ffmpeg_archive = scratch / "upstream-ffmpeg.zip"
            download_archive(FFMPEG_URL, ffmpeg_archive)
        ffmpeg = prepare_media(ffmpeg_archive, scratch)
        python_spec = json.loads((PACKAGING / "runtime-manifest.json").read_text(encoding="utf-8"))["python"]
        python_resource = scratch / "python-runtime.tar.gz"
        if python_archive is None:
            download_archive(python_spec["url"], python_resource)
        else:
            try:
                os.link(python_archive, python_resource)
            except OSError:
                shutil.copyfile(python_archive, python_resource)
        python = python_archive_info(python_resource, python_spec)
        env = dict(os.environ, TEMP=temp, TMP=temp, TMPDIR=temp, PYINSTALLER_CONFIG_DIR=temp)
        app = write_application(scratch, build_uninstaller(scratch, env))
        manifest_path = scratch / MANIFEST
        manifest_path.write_text(json.dumps(make_manifest(app, ffmpeg, python), indent=2) + "\n", encoding="utf-8")
        inputs += [(manifest_path, "."), (scratch / "app.zip", ".")]
        cmd = pyinstaller_command(scratch, EXE_NAME) + [
            "--paths", str(libraries),
            "--hidden-import", "truststore._windows", "--hidden-import", "runtime_install",
            "--exclude-module", "pip", "--exclude-module", "urllib3", "--exclude-module", "requests",
            "--hidden-import", "setup_wizard_ui", "--hidden-import", "setup_speakers",
            "--resource", f"{ffmpeg['filename']},10,{RESOURCE_ID},0",
            "--resource", f"{python_resource.name},10,{PYTHON_RESOURCE_ID},0",
        ]
        for source, destination in inputs:
            cmd.extend(["--add-data", f"{source}{os.pathsep}{destination}"])
        cmd.append(str(ROOT / "setup_windows.py"))
        subprocess.run(cmd, check=True, env=env, cwd=ROOT)
        filename = EXE_NAME + ".exe"
        # Expose only complete builds and keep any previous EXE intact on failure.
        built = scratch / "dist" / filename
        for resource_id, spec, label in ((RESOURCE_ID, ffmpeg, "embedded FFmpeg"),
                                         (PYTHON_RESOURCE_ID, python_spec, "embedded CPython")):
            with media_stream(built, resource_id) as resource:
                verify_archive(resource, spec, label)
        built.replace(output / filename)
    return output / filename


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path,
                        help="Directory for the finished setup EXE and temporary build files")
    parser.add_argument("--ffmpeg-archive", type=Path,
                        help="Previously downloaded upstream FFmpeg ZIP; size and SHA-256 must match")
    parser.add_argument("--python-archive", type=Path,
                        help="Previously downloaded pinned CPython tar.gz; size and SHA-256 must match")
    args = parser.parse_args()
    try:
        print(build(args.output, args.ffmpeg_archive, args.python_archive))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Build failed: {exc}\n")


if __name__ == "__main__":
    main()
