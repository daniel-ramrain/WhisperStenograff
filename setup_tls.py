"""TLS for installer traffic. Keep native Windows trust scoped to this opener."""
import importlib
import re
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request


def create_context():
    if sys.platform == "win32":
        try:
            import truststore
        except ModuleNotFoundError as exc:
            if getattr(sys, "frozen", False) or exc.name != "truststore":
                raise
            # Source checkouts can use the copy already bundled with pip.
            truststore = importlib.import_module("pip._vendor.truststore")
        context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    else:
        context = ssl.create_default_context()
    context.set_alpn_protocols(["http/1.1"])
    return context


def record_tls_host(error, url):
    reason = error.reason if isinstance(error, urllib.error.URLError) else error
    if isinstance(reason, ssl.SSLError):
        hostname = urllib.parse.urlsplit(url).hostname or ""
        if re.fullmatch(r"[a-zA-Z0-9.:-]{1,253}", hostname):
            reason.stenograff_host = hostname


class _HTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, request):
        try:
            return super().https_open(request)
        except (urllib.error.URLError, ssl.SSLError) as exc:
            # This handler runs for each redirect. The signed request URL must stay private.
            record_tls_host(exc, request.full_url)
            raise


def build_opener(redirect_handler):
    return urllib.request.build_opener(redirect_handler, _HTTPSHandler(context=create_context()))


def describe_tls(error):
    """Include OS/OpenSSL diagnostic fields only, never raw request/exception text."""
    details = []
    if isinstance(error, ssl.SSLCertVerificationError):
        code = getattr(error, "verify_code", None)
        if isinstance(code, int):
            details.append(f"код {code:#010x}" if code > 65535 else f"код {code}")
        message = " ".join((getattr(error, "verify_message", "") or "").split())
        if (re.fullmatch(r"[\w .,:'’()\-]{1,240}", message)
                and not re.search(r"hf_|\bbearer\b", message, re.IGNORECASE)):
            details.append(message)
        description = "проверка сертификата TLS не пройдена"
    else:
        reason = getattr(error, "reason", None)
        if isinstance(reason, str) and re.fullmatch(r"[A-Z0-9_]{2,96}", reason):
            details.append(reason)
        elif isinstance(error.errno, int):
            details.append(f"код {error.errno}")
        description = "ошибка соединения TLS"
    return f"{description} ({', '.join(details)})" if details else description
