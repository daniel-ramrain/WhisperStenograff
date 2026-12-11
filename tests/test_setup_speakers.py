import hashlib
import io
import json
import urllib.error

import pytest

import setup_speakers as speakers
import setup_windows as setup


class Reply(io.BytesIO):
    def __init__(self, content=b"", status=200, headers=None):
        super().__init__(content)
        self.status = status
        self.headers = headers or {}


@pytest.mark.parametrize("published", [False, True])
def test_close_removes_only_unfinished_optional_download(tmp_path, monkeypatch, published):
    data = b"verified fragment"
    digest = hashlib.sha256(data).hexdigest()
    monkeypatch.setattr(speakers, "FILES", (("one/model.bin", len(data), digest),
                                           ("two/model.bin", len(data), digest),
                                           ("config.yaml", len(data), digest)))
    control = tmp_path / setup.STATE
    control.mkdir()
    (control / "owner").write_text("WhisperStenograff Setup 1", encoding="ascii")
    (control / "install.lock").touch()
    (control / "installed.json").write_text("{}")
    config = tmp_path / "config.json"
    config.write_text('{"diarize":false}')
    recording = tmp_path / "meeting.wav"
    recording.write_bytes(b"personal")
    root = speakers._directory(tmp_path)
    (root / "one").mkdir(parents=True)
    (root / "two").mkdir()
    verified = root / "one/model.bin"
    part = root / "two/model.bin.part"
    verified.write_bytes(data)
    part.write_bytes(data[:3])
    (root / "config.yaml").write_bytes(b"separate file")
    if published:
        (root / ".ready").touch()

    assert setup.discard_unfinished_speakers(tmp_path) is (not published)
    assert verified.exists() is published and part.exists() is published
    assert (root / "config.yaml").read_bytes() == b"separate file"
    assert config.read_text() == '{"diarize":false}'
    assert recording.read_bytes() == b"personal"
    assert (control / "installed.json").is_file()
    assert not setup.discard_unfinished_speakers(tmp_path)


def test_speaker_setup_resumes_only_the_missing_bytes_then_activates(tmp_path, monkeypatch):
    content = b"example model data"
    monkeypatch.setattr(speakers, "FILES", (("embedding/model.bin", len(content), hashlib.sha256(content).hexdigest()),))
    token = "hf_Example"
    requests = []

    class Server:
        def open(self, request, timeout):
            requests.append(request)
            if request.get_method() == "HEAD":
                return Reply()
            if request.full_url.startswith(speakers.BASE):
                raise urllib.error.HTTPError(request.full_url, 302, "", {"Location": "https://cdn-lfs.hf.co/asset"}, io.BytesIO())
            assert request.get_header("Authorization") is None
            if request.get_header("Range"):
                assert request.get_header("Range") == "bytes=4-"
                return Reply(content[4:], 206, {"Content-Range": f"bytes 4-{len(content)-1}/{len(content)}"})
            return Reply(content[:4])

    messages = []
    def progress(label, pct):
        assert token not in label
        messages.append((label, pct))

    with pytest.raises(speakers.ModelAccessError, match="часть файла"):
        speakers.download_speakers(tmp_path, token, progress, Server())
    assert speakers.prepared_model(tmp_path) is None
    speakers.download_speakers(tmp_path, token, progress, Server())
    assert (speakers.prepared_model(tmp_path) / "embedding/model.bin").read_bytes() == content
    assert requests[0].get_header("Authorization") == "Bearer " + token
    assert messages[-1] == ("Загружаем модель спикеров · 0,00002 из 0,00002 МиБ", 100)


def test_connect_saves_token_only_after_verified_download_and_preserves_settings(tmp_path, monkeypatch):
    control = tmp_path / setup.STATE
    control.mkdir()
    (control / "installed.json").write_text("{}")
    config = tmp_path / "config.json"
    config.write_text('{"model":"large-v3","diarize":false}')

    def fail(*args, **kwargs):
        raise speakers.ModelAccessError("HTTP 403")

    monkeypatch.setattr(speakers, "download_speakers", fail)
    with pytest.raises(setup.SetupError, match="403"):
        setup.connect_speakers(tmp_path, "hf_Example", lambda *_: None)
    assert json.loads(config.read_text()) == {"model": "large-v3", "diarize": False}
    monkeypatch.setattr(speakers, "download_speakers", lambda *args, **kwargs: None)
    setup.connect_speakers(tmp_path, "hf_Example", lambda *_: None)
    assert json.loads(config.read_text()) == {"model": "large-v3", "diarize": True, "hf_token": "hf_Example"}
    assert "hf_Example" not in (control / "install.log").read_text(encoding="utf-8")


def test_existing_speaker_pack_stays_available_if_reconnecting_is_cancelled(tmp_path, monkeypatch):
    content = b"abc"
    monkeypatch.setattr(speakers, "FILES", (("config.yaml", 3, hashlib.sha256(content).hexdigest()),))
    directory = speakers._directory(tmp_path)
    directory.mkdir(parents=True)
    (directory / "config.yaml").write_bytes(content)
    (directory / ".ready").touch()

    def cancel_after_check(label, pct):
        if pct == 100:
            raise RuntimeError("cancelled")

    class Server:
        def open(self, request, timeout):
            assert request.get_method() == "HEAD"
            return Reply()

    with pytest.raises(RuntimeError, match="cancelled"):
        speakers.download_speakers(tmp_path, "hf_Test", cancel_after_check, Server())
    assert speakers.prepared_model(tmp_path) == directory


def test_truncated_ready_model_is_repaired_selectively(tmp_path, monkeypatch):
    content = b"model"
    digest = hashlib.sha256(content).hexdigest()
    monkeypatch.setattr(speakers, "FILES", (("config.yaml", 5, digest), ("weights.bin", 5, digest)))
    directory = speakers._directory(tmp_path)
    directory.mkdir(parents=True)
    (directory / "config.yaml").write_bytes(content)
    (directory / "weights.bin").write_bytes(b"")
    (directory / ".ready").touch()
    assert speakers.prepared_model(tmp_path) is None
    with pytest.raises(speakers.ModelAccessError, match="Проверить и сохранить"):
        speakers.prepared_model(tmp_path, report_damage=True)
    fetched = []
    class Server:
        def open(self, request, timeout):
            if request.get_method() == "GET":
                fetched.append(request.full_url)
            return Reply(content)
    speakers.download_speakers(tmp_path, "hf_Test", lambda *_: None, Server())
    assert fetched == [speakers.BASE + "weights.bin"]
    assert speakers.prepared_model(tmp_path, report_damage=True) == directory


def test_speaker_file_with_wrong_digest_is_fetched_once_more(tmp_path):
    content = b"good"
    parts = iter([b"xxxx", content])
    target = tmp_path / "weights.bin"
    def fetch(item, partial, report, *, open_response):
        assert not partial.exists()
        partial.write_bytes(next(parts))
    speakers._fetch_with_installer(target, target.name, len(content), hashlib.sha256(content).hexdigest(),
                                  "hf_Test", None, fetch, lambda *_: None)
    assert target.read_bytes() == content


def test_wizard_retries_hf_access_and_only_missing_speaker_bytes(tmp_path, monkeypatch):
    content = b"example model data"
    monkeypatch.setattr(speakers, "FILES", (("config.yaml", len(content), hashlib.sha256(content).hexdigest()),))
    monkeypatch.setattr(setup, "RETRY_DELAYS", (0,))
    token = "hf_PrivateExample"
    cdn = "https://cdn-lfs.hf.co/asset?signature=PrivateSignedURL"
    offsets = []
    methods = []
    messages = []

    class Server:
        def open(self, request, timeout):
            assert 0 < timeout <= setup.NETWORK_TIMEOUT
            if request.full_url == cdn:
                assert request.get_header("Authorization") is None
                offset = request.get_header("Range")
                offsets.append(offset)
                if offset is None:
                    return Reply(content[:4])
                return Reply(content[4:], 206, {"Content-Range": f"bytes 4-{len(content)-1}/{len(content)}"})
            assert request.get_header("Authorization") == "Bearer " + token
            methods.append(request.get_method())
            if request.get_method() == "HEAD":
                if len(methods) == 1:
                    raise TimeoutError()
                return Reply()
            raise urllib.error.HTTPError(request.full_url, 302, "", {"Location": cdn}, io.BytesIO())

    speakers.download_speakers(tmp_path, token, lambda label, pct: messages.append(label), Server(),
                               fetch_file=setup.fetch_partial, check_headers=setup.wait_for_headers)
    assert methods == ["HEAD", "HEAD", "GET", "GET"]
    assert offsets == [None, "bytes=4-"]
    assert (speakers.prepared_model(tmp_path) / "config.yaml").read_bytes() == content
    assert all(token not in m and "PrivateSignedURL" not in m for m in messages)


@pytest.mark.parametrize("error_code", (401, 403))
def test_wizard_auth_failure_returns_immediately_without_install_changes(tmp_path, error_code):
    config = tmp_path / "config.json"
    config.write_text('{"diarize":false}')
    calls = []

    class Server:
        def open(self, request, timeout):
            calls.append(request)
            raise urllib.error.HTTPError(request.full_url, error_code, "", {}, io.BytesIO())

    with pytest.raises(speakers.ModelAccessError):
        speakers.download_speakers(tmp_path, "hf_Example", lambda *_: None, Server(),
                                   fetch_file=setup.fetch_partial, check_headers=setup.wait_for_headers)
    assert len(calls) == 1
    assert not speakers._directory(tmp_path).exists()
    assert config.read_text() == '{"diarize":false}'


def test_speaker_network_stall_keeps_installed_program_and_partial_model(tmp_path, monkeypatch):
    content = b"model contents"
    monkeypatch.setattr(speakers, "FILES", (("config.yaml", len(content), hashlib.sha256(content).hexdigest()),))
    control = tmp_path / setup.STATE
    control.mkdir()
    (control / "installed.json").write_text("{}")
    (tmp_path / "config.json").write_text('{"diarize":false}')
    (tmp_path / "app.py").write_text("running app")
    monkeypatch.setattr(setup, "DOWNLOAD_IDLE_LIMIT", 0.2)
    class Server:
        def open(self, request, timeout):
            if request.get_method() == "HEAD":
                return Reply()
            return Reply(content[:3])
    monkeypatch.setattr(speakers.urllib.request, "build_opener", lambda *_: Server())
    with pytest.raises(setup.NetworkStall, match="5 минут"):
        setup.connect_speakers(tmp_path, "hf_Example", lambda *_: None)
    assert (speakers._directory(tmp_path) / "config.yaml.part").read_bytes() == content[:3]
    assert speakers.prepared_model(tmp_path) is None
    assert (control / "installed.json").read_text() == "{}"
    assert (tmp_path / "config.json").read_text() == '{"diarize":false}'
    assert (tmp_path / "app.py").read_text() == "running app"
    log = (control / "install.log").read_text(encoding="utf-8")
    assert "hf_Example" not in log and "5 минут" in log
