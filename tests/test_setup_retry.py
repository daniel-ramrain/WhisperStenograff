import hashlib
import io
import socket
import ssl
import threading
import urllib.error
from contextlib import contextmanager

import pytest

import setup_windows as setup
from setup_sizes import GIB, MIB, transfer_progress, transfer_size


def test_sizes_keep_nonzero_sub_mebibyte_progress_and_select_units():
    assert transfer_size(1) == "0,000001 МиБ"
    assert transfer_size(2 * GIB) == "2048,00 МиБ"
    assert transfer_progress(6_411, 17_327) == "0,006 из 0,017 МиБ"
    assert transfer_progress(12 * MIB, 3 * GIB, overall=True) == "0,01 из 3,0 ГиБ"


class Clock:
    now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(setup, "time", clock)
    return clock


@pytest.fixture
def package(tmp_path, clock):
    payload = b"sample contents" * 1155 + b"ab"
    item = {
        "filename": "small-wheel.whl", "url": "https://files.example.org/pkg?signature=private",
        "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
    }
    cache = setup.windows_long_path(tmp_path) / setup.STATE / "downloads"
    cache.mkdir(parents=True)
    return item, payload, cache


def test_timeout_resumes_partial_and_reports_precise_reason(package, monkeypatch):
    item, payload, cache = package
    requests = []
    events = []

    class InterruptedResponse(io.BytesIO):
        def read1(self, size):
            if self.tell():
                raise TimeoutError()
            return self.read(117)

    class RangeResponse(io.BytesIO):
        status = 206
        headers = {"Content-Range": f"bytes 117-{len(payload)-1}/{len(payload)}"}

    def server(_opener, request, timeout):
        requests.append(request)
        assert timeout == 75
        return InterruptedResponse(payload) if len(requests) == 1 else RangeResponse(payload[117:])

    monkeypatch.setattr("urllib.request.OpenerDirector.open", server)
    with setup.verified_file(item, cache.parent, cache, lambda message, pct: events.append(message)) as stream:
        assert stream.read() == payload
    with setup.verified_file(item, cache.parent, cache, lambda *_: None) as stream:
        assert stream.read() == payload
    assert len(requests) == 2 and requests[1].get_header("Range") == "bytes=117-"
    assert any("0,00 из 0,017 МиБ" in message for message in events)
    assert any("Следующая попытка через 2 с" in message and "данных от сервера" in message for message in events)
    log = (cache.parent / "install.log").read_text(encoding="utf-8")
    assert "files.example.org" in log and "Следующая попытка" in log and "signature" not in log
    assert "117 из 17327 байт" in log
    assert [p.name for p in cache.iterdir()] == [item["sha256"]]


@pytest.mark.parametrize("failure", [TimeoutError(), socket.gaierror(11001, "no address")])
def test_stops_after_five_minutes_despite_immediate_failures(package, monkeypatch, clock, failure):
    item, _, cache = package
    requests = []
    events = []

    def no_connection(_opener, request, timeout):
        requests.append(timeout)
        raise urllib.error.URLError(failure)

    monkeypatch.setattr("urllib.request.OpenerDirector.open", no_connection)
    with pytest.raises(setup.NetworkStall, match="За 5 минут.*не получено новых данных"):
        setup.fetch_partial(item, cache / "partial", lambda msg, pct: events.append(msg))
    assert len(requests) > 4 and 0 < requests[-1] < requests[0] == 75
    assert clock.now == 300


def test_can_pause_during_retry(package, monkeypatch):
    item, _, cache = package
    requests = []
    path = cache / "partial"
    path.write_bytes(b"old")

    def server(_opener, request, timeout):
        requests.append(request)
        raise ConnectionResetError()

    def pause(message, _pct):
        if "Следующая попытка" in message:
            raise setup.SetupError("Пауза")

    monkeypatch.setattr("urllib.request.OpenerDirector.open", server)
    with pytest.raises(setup.SetupError, match="Пауза"):
        setup.fetch_partial(item, path, pause)
    assert len(requests) == 1
    assert path.read_bytes() == b"old"


@pytest.mark.parametrize("error,reason", [
    (urllib.error.HTTPError("https://example.org", 403, "", {}, io.BytesIO()), "HTTP 403"),
    (urllib.error.URLError(ssl.SSLCertVerificationError()), "TLS"),
    (urllib.error.HTTPError("https://example.org", 404, "", {}, io.BytesIO()), "HTTP 404"),
])
def test_fails_without_repeated_requests(package, error, reason, monkeypatch):
    item, _, cache = package
    requests = []

    def server(*args, **kwargs):
        requests.append(1)
        raise error

    monkeypatch.setattr("urllib.request.OpenerDirector.open", server)
    with pytest.raises(setup.SetupError, match=reason):
        setup.fetch_partial(item, cache / "partial", lambda *_: None)
    assert len(requests) == 1


def test_short_response_then_http_retry_reuses_data(package, monkeypatch):
    item, payload, cache = package
    requests = []
    events = []

    def server(_opener, request, timeout):
        requests.append(request)
        if len(requests) == 1:
            return io.BytesIO(payload[:5])
        assert request.get_header("Range") == "bytes=5-"
        if len(requests) == 2:
            raise urllib.error.HTTPError(item["url"], 503, "", {"Retry-After": "7"}, io.BytesIO())
        return io.BytesIO(payload)  # Server ignores Range. Replace the saved prefix.

    monkeypatch.setattr("urllib.request.OpenerDirector.open", server)
    with setup.verified_file(item, cache.parent, cache, lambda msg, pct: events.append(msg)) as stream:
        assert stream.read() == payload
    assert len(requests) == 3
    assert any("Следующая попытка через 7 с" in msg and "HTTP 503" in msg for msg in events)


def test_retry_after_cannot_cut_short_or_extend_idle_deadline(package, clock):
    item, _, cache = package
    attempts = []
    def server(offset, timeout):
        attempts.append(clock.now)
        raise urllib.error.HTTPError(item["url"], 429, "", {"Retry-After": "120"}, io.BytesIO())
    with pytest.raises(setup.NetworkStall, match="HTTP 429"):
        setup.fetch_partial(item, cache / "partial", lambda *_: None, open_response=server)
    assert attempts == [0, 120, 240]
    assert clock.now == 300


def test_new_bytes_extend_deadline_but_replayed_prefix_does_not(package, clock):
    item, payload, cache = package
    partial = cache / "partial"
    partial.write_bytes(payload[:10])
    attempts = []
    def server(offset, timeout):
        attempts.append(clock.now)
        if len(attempts) == 1:
            raise urllib.error.HTTPError(item["url"], 503, "", {"Retry-After": "200"}, io.BytesIO())
        # A server ignoring Range sends the old prefix, then repeatedly stalls on byte 11.
        return io.BytesIO(payload[:11])
    with pytest.raises(setup.NetworkStall):
        setup.fetch_partial(item, partial, lambda *_: None, open_response=server)
    assert partial.read_bytes() == payload[:11]
    assert clock.now == 500


def test_pause_can_interrupt_blocked_headers_and_no_late_response_writes(package):
    item, payload, cache = package
    partial = cache / "partial"
    gate, finished = threading.Event(), threading.Event()
    class LateResponse(io.BytesIO):
        def close(self):
            super().close()
            finished.set()
    def server(offset, timeout):
        assert gate.wait(4)
        return LateResponse(payload)
    calls = []
    def pause(label, _pct):
        calls.append(label)
        if len(calls) == 2:
            raise setup.SetupError("Пауза")
    try:
        with pytest.raises(setup.SetupError, match="Пауза"):
            setup.fetch_partial(item, partial, pause, open_response=server)
    finally:
        gate.set()
    assert finished.wait(2)
    assert not partial.exists()


def test_slow_download_can_last_longer_than_five_minutes(package, clock):
    item, payload, cache = package
    part = cache / "partial"
    segment = len(payload) // 6
    def server(offset, timeout):
        clock.sleep(60)
        end = min(offset + segment, len(payload))
        response = io.BytesIO(payload[offset:end])
        response.status = 206
        response.headers = {"Content-Range": f"bytes {offset}-{end - 1}/{len(payload)}"}
        return response
    setup.fetch_partial(item, part, lambda *_: None, open_response=server)
    assert clock.now > 300
    assert part.read_bytes() == payload


def test_server_replays_large_prefix_for_more_than_five_minutes(package, clock, monkeypatch):
    item, payload, cache = package
    part = cache / "partial"
    part.write_bytes(payload[:12000])
    requests = []

    @contextmanager
    def replay(open_response, offset, watch):
        requests.append(offset)
        messages = iter([(200, ""), *(payload[pos:pos+1000] for pos in range(0, len(payload), 1000)), b""])
        def take(_label):
            clock.sleep(40)
            watch.remaining()
            return next(messages)
        try:
            yield take
        finally:
            watch.stream_data = None

    monkeypatch.setattr(setup, "_response_parts", replay)
    setup.fetch_partial(item, part, lambda *_: None, open_response=lambda *_: None)
    assert requests == [12000] and clock.now > 300 and part.read_bytes() == payload


@pytest.mark.parametrize("bad_cache", [False, True])
def test_external_checksum_retries_only_the_failed_file(package, monkeypatch, bad_cache):
    item, payload, cache = package
    bad = b"!" * len(payload)
    sources = iter([payload] if bad_cache else [bad, payload])
    if bad_cache:
        (cache / item["sha256"]).write_bytes(bad)
    requests = []
    def server(_opener, request, timeout):
        requests.append(request)
        return io.BytesIO(next(sources))
    monkeypatch.setattr("urllib.request.OpenerDirector.open", server)
    with setup.verified_file(item, cache.parent, cache, lambda *_: None) as verified:
        assert verified.read() == payload
    assert len(requests) == (1 if bad_cache else 2)
    assert all(isinstance(request, str) for request in requests)


def test_two_bad_responses_preserve_remaining_attempt(package, monkeypatch):
    item, payload, cache = package
    calls = []
    def server(_opener, request, timeout):
        calls.append(request)
        return io.BytesIO(b"X" * len(payload))
    monkeypatch.setattr("urllib.request.OpenerDirector.open", server)
    other = cache / "another-verified-file"
    other.write_bytes(b"keep")
    with pytest.raises(setup.SetupError, match="Остальные проверенные файлы") as error:
        with setup.verified_file(item, cache.parent, cache, lambda *_: None):
            pytest.fail("corrupt payload accepted")
    assert not isinstance(error.value, setup.FatalInstallError)
    assert len(calls) == 2 and list(cache.iterdir()) == [other]
