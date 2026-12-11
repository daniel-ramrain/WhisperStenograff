import datetime
import socket
import ssl
import threading
import urllib.error
import urllib.request

import pytest

import setup_tls
import setup_windows as setup


def test_context_is_verified_and_scoped():
    original = ssl.SSLContext
    opener = setup_tls.build_opener(setup.SafeRedirect())
    handler = next(h for h in opener.handlers if isinstance(h, urllib.request.HTTPSHandler))
    assert handler._context.verify_mode == ssl.CERT_REQUIRED
    assert handler._context.check_hostname
    assert ssl.SSLContext is original
    if setup_tls.sys.platform == "win32":
        assert "truststore" in type(handler._context).__module__


def test_rejected_redirect_logs_only_host_and_safe_diagnostic(monkeypatch):
    signed = "https://release-assets.githubusercontent.com/private?sig=private-query"
    cert_error = ssl.SSLCertVerificationError()
    cert_error.verify_code = 20
    cert_error.verify_message = "unable to get local issuer certificate"
    def reject(_self, req):
        raise urllib.error.URLError(cert_error)
    monkeypatch.setattr(urllib.request.HTTPSHandler, "https_open", reject)
    handler = setup_tls._HTTPSHandler(context=setup_tls.create_context())
    watch = setup._DownloadWatch("https://github.com/x", "python.tar.gz", 12, 0, lambda *_: None)
    with pytest.raises(setup.SetupError) as failed:
        setup._take_network(lambda _: handler.https_open(urllib.request.Request(signed)),
                            watch, "соединения", "Загрузка")
    assert type(failed.value) is setup.SetupError
    text = str(failed.value)
    assert "release-assets.githubusercontent.com" in text
    assert "20" in text and "unable to get local issuer certificate" in text
    assert "private" not in text and "sig=" not in text
    cert_error.verify_message = signed + " hf_PrivateToken"
    assert setup_tls.describe_tls(cert_error) == "проверка сертификата TLS не пройдена (код 20)"


@pytest.fixture(scope="module")
def certificates(tmp_path_factory):
    x509 = pytest.importorskip("cryptography.x509")
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    folder = tmp_path_factory.mktemp("tls-fixture")
    now = datetime.datetime.now(datetime.timezone.utc)
    root_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Stenograff ephemeral test CA")])
    template = (x509.CertificateBuilder().issuer_name(ca)
                .not_valid_before(now - datetime.timedelta(days=1))
                .not_valid_after(now + datetime.timedelta(days=1)))
    root = (template.subject_name(ca).serial_number(x509.random_serial_number())
            .public_key(root_key.public_key())
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .sign(root_key, hashes.SHA256()))
    leaf = (template.subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")]))
            .serial_number(x509.random_serial_number()).public_key(key.public_key())
            .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost")]), critical=False)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .sign(root_key, hashes.SHA256()))
    (folder / "ca.pem").write_bytes(root.public_bytes(serialization.Encoding.PEM))
    (folder / "leaf.pem").write_bytes(leaf.public_bytes(serialization.Encoding.PEM))
    (folder / "key.pem").write_bytes(key.private_bytes(serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    return folder


@pytest.mark.parametrize(("trusted", "hostname", "accept"), [
    (True, "localhost", True), (False, "localhost", False), (True, "wrong.localhost", False),
])
def test_tls_chain_and_hostname(certificates, trusted, hostname, accept):
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(certificates / "leaf.pem", certificates / "key.pem")
    client = setup_tls.create_context()
    if trusted:
        client.load_verify_locations(cafile=str(certificates / "ca.pem"))
    first, second = socket.socketpair()
    first.settimeout(4)
    second.settimeout(4)
    def serve():
        try:
            with first, server.wrap_socket(first, server_side=True) as conn:
                # The client only sends application data after certificate validation.
                if conn.recv(1):
                    conn.sendall(b"+")
        except (ssl.SSLError, ConnectionError):
            pass
    worker = threading.Thread(target=serve, daemon=True)
    worker.start()
    try:
        with second:
            if accept:
                with client.wrap_socket(second, server_hostname=hostname) as conn:
                    conn.sendall(b"?")
                    assert conn.recv(1) == b"+"
            else:
                with pytest.raises(ssl.SSLCertVerificationError):
                    client.wrap_socket(second, server_hostname=hostname)
    finally:
        worker.join(timeout=5)
        assert not worker.is_alive()
