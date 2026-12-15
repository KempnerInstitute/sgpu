import io
import shutil
import socket
import ssl
import subprocess
import threading
import time
import urllib.error
from email.message import EmailMessage

import pytest

from sgpu.sweep import oauth_mail
from sgpu.sweep.vocabulary import FAILED, UNKNOWN

CREDS = oauth_mail.Credentials("tenant", "client", "shhh")

needs_openssl = pytest.mark.skipif(shutil.which("openssl") is None,
                                   reason="needs openssl to make a loopback certificate")

pytestmark = pytest.mark.usefixtures("no_proxy")


class _Loopback:
    """A loopback HTTPS server the OAuth calls are pointed at, trusted by the real TLS context.

    ``serve`` answers one connection: it reads the request, sends ``head`` (one byte every
    50 ms when ``slow``), then ``trickle`` every 50 ms until the test ends, so no single wait on
    the socket is long. The connection adds b"" to ``heard`` when it comes, and what was read
    of the request then takes its place.
    """

    def __init__(self, tmp_path, monkeypatch):
        cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                        "-subj", "/CN=127.0.0.1", "-addext", "subjectAltName=IP:127.0.0.1",
                        "-keyout", str(key), "-out", str(cert)],
                       check=True, capture_output=True)
        self._server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self._server.load_cert_chain(str(cert), str(key))
        self._listener = socket.socket()
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(4)
        self._listener.settimeout(5)
        self.host = "127.0.0.1:%d" % self._listener.getsockname()[1]
        self.stop = threading.Event()
        self.heard: list[bytes] = []
        self._thread = None
        monkeypatch.setattr(oauth_mail, "TIMEOUT", 1)
        monkeypatch.setattr(oauth_mail, "TOKEN_URL", "https://%s/%%s/oauth2/v2.0/token" % self.host)
        monkeypatch.setattr(oauth_mail, "SEND_URL", "https://%s/v1.0/users/%%s/sendMail" % self.host)
        monkeypatch.setattr(oauth_mail, "_CONTEXT", None)
        oauth_mail.tls_context().load_verify_locations(cafile=str(cert))

    def serve(self, head, slow=False, trickle=b""):
        def run():
            with self._listener:
                try:
                    raw, _addr = self._listener.accept()
                    self.heard.append(b"")
                    raw.settimeout(5)
                    with self._server.wrap_socket(raw, server_side=True) as conn:
                        self.heard[-1] = conn.recv(65536)
                        for chunk in ([bytes([b]) for b in head] if slow else [head]):
                            if slow and self.stop.wait(0.05):
                                return
                            conn.sendall(chunk)
                        while trickle and not self.stop.wait(0.05):
                            conn.sendall(trickle)
                except OSError:
                    pass

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()

    def close(self):
        self.stop.set()
        if self._thread is not None:
            self._thread.join(5)
        self._listener.close()


@pytest.fixture
def graph(tmp_path, monkeypatch):
    oauth_mail.forget_tokens()
    loopback = _Loopback(tmp_path, monkeypatch)
    yield loopback
    loopback.close()
    oauth_mail.forget_tokens()


def _within(seconds, call):
    """``call`` run on a thread of its own and given ``seconds``, so a hang fails the test."""
    outcome = {}

    def run():
        started = time.monotonic()
        try:
            outcome["answer"] = call()
        except Exception as exc:
            outcome["error"] = exc
        outcome["took"] = time.monotonic() - started

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(seconds)
    return worker.is_alive(), outcome


def _notice():
    message = EmailMessage()
    message["To"] = "alice@example.edu"
    message["Subject"] = "idle GPUs"
    message.set_content("never ran")
    return message


@needs_openssl
@pytest.mark.parametrize("head, slow, trickle", [
    (b"HTTP/1.1 200 OK\r\nX-Trickle: ", True, b"a"),
    (b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 100000\r\n\r\n{",
     False, b" "),
], ids=["headers", "body"])
def test_a_token_answer_that_trickles_in_ends_at_the_whole_call_deadline(graph, head, slow,
                                                                        trickle):
    graph.serve(head, slow, trickle)
    hung, outcome = _within(15, lambda: oauth_mail.token(CREDS))
    assert not hung, "a token request with a 1 s limit was still reading after 15 s"
    assert isinstance(outcome.get("error"), oauth_mail.TransportError), outcome
    assert str(outcome["error"]) == "%s gave no complete answer within 1s" % graph.host
    assert outcome["took"] < 5, outcome


@needs_openssl
def test_a_send_cut_off_after_the_request_went_out_is_unknown_not_failed(graph, monkeypatch):
    monkeypatch.setitem(oauth_mail._TOKENS, (CREDS.tenant_id, CREDS.client_id),
                        ("eyJheader.body", time.time() + 3600))
    graph.serve(b"HTTP/1.1 ", True, b" ")
    hung, outcome = _within(15, lambda: oauth_mail.deliver(_notice(), "cluster@example.edu",
                                                           CREDS))
    assert not hung, "a send with a 1 s limit was still reading its answer after 15 s"
    assert outcome.get("answer") == (
        UNKNOWN, "%s may have taken the request; it gave no complete answer within 1s"
        % graph.host), outcome
    assert outcome["took"] < 5, outcome


@needs_openssl
def test_a_refusal_whose_body_trickles_in_is_failed_within_the_deadline(graph, monkeypatch):
    monkeypatch.setitem(oauth_mail._TOKENS, (CREDS.tenant_id, CREDS.client_id),
                        ("eyJheader.body", time.time() + 3600))
    graph.serve(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 100000\r\n\r\n"
                b'{"error": {"message": "', False, b"x")
    hung, outcome = _within(15, lambda: oauth_mail.deliver(_notice(), "cluster@example.edu",
                                                           CREDS))
    assert not hung, "the body of a refusal was still being read after 15 s"
    status, detail = outcome.get("answer", (None, ""))
    assert status == FAILED and detail.startswith("HTTP 400: "), outcome
    assert outcome["took"] < 5, outcome


def _lookup_held_past_the_deadline(graph, monkeypatch, call):
    """``call`` given 15 s while every host name lookup is held, then let go once it is over."""
    graph.serve(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\n\r\n")
    release = threading.Event()
    real = socket.getaddrinfo

    def lookup(*args, **kwargs):
        release.wait(30)
        return real(*args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    try:
        return _within(15, call)
    finally:
        release.set()
        graph.close()


@needs_openssl
def test_a_token_request_whose_lookup_hangs_fails_at_the_deadline_and_never_goes_out(
        graph, monkeypatch):
    hung, outcome = _lookup_held_past_the_deadline(graph, monkeypatch,
                                                   lambda: oauth_mail.token(CREDS))
    assert not hung, "a token request with a 1 s limit was still looking up its host after 15 s"
    assert isinstance(outcome.get("error"), oauth_mail.TransportError), outcome
    assert str(outcome["error"]) == "%s could not be reached within 1s" % graph.host
    assert outcome["took"] < 5, outcome
    assert graph.heard == [b""], "the request went out after the deadline: %r" % graph.heard


@needs_openssl
def test_a_send_whose_lookup_hangs_is_failed_not_unknown_and_never_goes_out(graph, monkeypatch):
    monkeypatch.setitem(oauth_mail._TOKENS, (CREDS.tenant_id, CREDS.client_id),
                        ("eyJheader.body", time.time() + 3600))
    hung, outcome = _lookup_held_past_the_deadline(
        graph, monkeypatch,
        lambda: oauth_mail.deliver(_notice(), "cluster@example.edu", CREDS))
    assert not hung, "a send with a 1 s limit was still looking up its host after 15 s"
    assert outcome.get("answer") == (
        FAILED, "%s could not be reached within 1s" % graph.host), outcome
    assert outcome["took"] < 5, outcome
    assert graph.heard == [b""], "the message went out after the deadline: %r" % graph.heard


def test_an_error_answer_is_read_only_up_to_a_bound_and_then_closed():
    asked = []

    class Body(io.BytesIO):
        def read(self, size=-1):
            asked.append(size)
            return super().read(size)

    body = Body(b'{"error": {"message": "mailbox not found"}}' + b" " * (4 * 2 ** 20))
    refused = urllib.error.HTTPError("https://graph.example/sendMail", 404, "Not Found", {},
                                     body)
    assert oauth_mail._explain(refused, CREDS) == "HTTP 404: mailbox not found"
    assert asked == [oauth_mail.ERROR_MAX]
    assert body.closed
