import pytest
import requests

from sgpu.scope import limits, prometheus
from sgpu.scope.config import Config, Defaults, Thresholds
from sgpu.scope.prometheus import PrometheusClient, client_from_config

pytestmark = pytest.mark.usefixtures("no_proxy")


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append({"url": url, "params": params, "timeout": timeout})
        return FakeResponse(self.payload(url) if callable(self.payload) else self.payload)


def _empty(url):
    """No series, as Prometheus answers a range query and an instant query with none."""
    kind = "matrix" if url.endswith("/query_range") else "vector"
    return {"status": "success", "data": {"resultType": kind, "result": []}}


SAMPLE = [{"metric": {}, "value": [1, "2"]}]

SAMPLES = [{"metric": {}, "values": [[1, "2"]]}]


def _vector(result=SAMPLE):
    return {"status": "success", "data": {"resultType": "vector", "result": result}}


def _matrix(result=SAMPLES):
    return {"status": "success", "data": {"resultType": "matrix", "result": result}}


def _client(monkeypatch, payload):
    session = FakeSession(payload)
    monkeypatch.setattr(PrometheusClient, "_make_session", lambda self: session)
    return PrometheusClient("http://p", 60, 30), session


def test_query_success(monkeypatch):
    client, session = _client(monkeypatch, _vector())
    assert client.query("up", 1000) == SAMPLE
    assert session.calls[0]["url"] == "http://p/api/v1/query"
    assert session.calls[0]["params"] == {"query": "up", "time": 1000}
    assert session.calls[0]["timeout"] == 30


def test_query_error_raises(monkeypatch):
    client, _ = _client(monkeypatch, {"status": "error", "error": "boom"})
    with pytest.raises(RuntimeError):
        client.query("up", 1000)


def test_query_range_success(monkeypatch):
    client, _ = _client(monkeypatch, _matrix())
    assert client.query_range("up", 0, 10, 5) == SAMPLES


def test_a_refused_range_query_raises_rather_than_reading_as_no_series(monkeypatch):
    client, _ = _client(monkeypatch, {"status": "error"})
    with pytest.raises(prometheus.QueryFailed, match="^prometheus query failed$"):
        client.query_range("up", 0, 10, 5)


def test_a_refused_range_query_is_counted_as_well_as_raised(monkeypatch):
    client, _ = _client(monkeypatch, {"status": "error", "error": "query timed out"})
    with pytest.raises(prometheus.QueryFailed, match="^query timed out$"):
        client.query_range("up", 0, 10, 5)
    assert (client.failures, client.last_failure) == (1, "query timed out")


def test_a_refused_instant_query_is_counted_as_well_as_raised(monkeypatch):
    client, _ = _client(monkeypatch, {"status": "error", "error": "boom"})
    with pytest.raises(RuntimeError, match="boom"):
        client.query("up", 1000)
    assert client.failures == 1


def test_an_answer_that_is_not_json_is_counted_and_raised(monkeypatch):
    class Garbled:
        def json(self):
            raise ValueError("Expecting value: line 1 column 1 (char 0)")

    client = PrometheusClient("http://p", 60, 30)
    monkeypatch.setattr(client, "_get", lambda path, params, timeout: Garbled())
    with pytest.raises(ValueError):
        client.query_range("up", 0, 10, 5)
    assert client.failures == 1
    assert client.last_failure.startswith("ValueError: Expecting value")


MALFORMED = pytest.mark.parametrize("data", [
    {"resultType": "vector", "result": {}},
    {"resultType": "matrix", "result": {}},
    {"resultType": "vector", "result": "up"},
    {"resultType": "matrix", "result": "up"},
    {"resultType": "vector", "result": [1, 2]},
    {"resultType": "matrix", "result": ["up"]},
    {"resultType": "vector", "result": [{"value": [1, "2"]}]},
    {"resultType": "matrix", "result": [{"values": [[1, "2"]]}]},
    {"resultType": "vector", "result": [{"metric": {"gpu": 0}, "value": [1, "2"]}]},
    {"resultType": "vector", "result": [{"metric": {}, "value": "2"}]},
    {"resultType": "vector", "result": [{"metric": {}, "values": [[1, "2"]]}]},
    {"resultType": "matrix", "result": [{"metric": {}, "values": [1, "2"]}]},
    {"resultType": "matrix", "result": [{"metric": {}, "value": [1, "2"]}]},
    {"resultType": "scalar", "result": "2"},
    {"result": []},
    {"resultType": "table", "result": []},
    "up",
    None,
], ids=["vector-object", "matrix-object", "vector-string", "matrix-string", "vector-numbers",
        "matrix-strings", "vector-no-labels", "matrix-no-labels", "label-not-text",
        "value-not-a-sample", "vector-of-values", "values-not-samples", "matrix-of-value",
        "scalar-not-a-sample", "no-result-type", "unknown-result-type", "data-string",
        "no-data"])

ASKED = pytest.mark.parametrize("ask", [
    lambda client: client.query("up", 1000),
    lambda client: client.query_range("up", 0, 10, 5),
], ids=["value", "range"])


@MALFORMED
@ASKED
def test_a_malformed_answer_is_a_failed_query_not_one_without_series(monkeypatch, data, ask):
    client, _ = _client(monkeypatch, {"status": "success", "data": data})
    with pytest.raises(RuntimeError, match="^malformed answer: "):
        ask(client)
    assert client.failures == 1 and client.last_failure.startswith("malformed answer: ")


@ASKED
def test_an_answer_that_is_not_a_json_object_is_a_failed_query(monkeypatch, ask):
    client, _ = _client(monkeypatch, ["up"])
    with pytest.raises(RuntimeError, match="^malformed answer: not a JSON object$"):
        ask(client)
    assert client.failures == 1


@pytest.mark.parametrize("kind", ["vector", "scalar", "string"])
def test_a_range_query_answered_with_anything_but_a_matrix_is_malformed(monkeypatch, kind):
    result = [] if kind == "vector" else [1, "2"]
    client, _ = _client(monkeypatch, {"status": "success",
                                      "data": {"resultType": kind, "result": result}})
    with pytest.raises(prometheus.QueryFailed,
                       match="^malformed answer: resultType '%s' where matrix" % kind):
        client.query_range("up", 0, 10, 5)


@pytest.mark.parametrize("kind", ["scalar", "string"])
def test_a_scalar_or_string_answer_is_one_sample_without_labels(monkeypatch, kind):
    client, _ = _client(monkeypatch, {"status": "success",
                                      "data": {"resultType": kind, "result": [1, "2"]}})
    assert client.query("up", 1000) == [{"metric": {}, "value": [1, "2"]}]
    assert client.failures == 0


def test_a_matrix_answers_an_instant_query_for_a_range_vector(monkeypatch):
    client, _ = _client(monkeypatch, _matrix())
    assert client.query("up[10m]", 1000) == SAMPLES
    assert client.failures == 0


def test_answered_queries_count_no_failure_even_when_empty(monkeypatch):
    client, _ = _client(monkeypatch, _empty)
    assert client.query("up", 1000) == [] and client.query_range("up", 0, 10, 5) == []
    assert (client.failures, client.last_failure) == (0, "")


def test_one_session_serves_every_query_on_a_thread(monkeypatch):
    built = []

    def make(self):
        session = FakeSession(_empty)
        built.append(session)
        return session

    monkeypatch.setattr(PrometheusClient, "_make_session", make)
    client = PrometheusClient("http://p", 60, 30)
    for _ in range(5):
        client.query("up", 1000)
    client.query_range("up", 0, 10, 5)
    assert len(built) == 1
    assert len(built[0].calls) == 6


def test_each_thread_gets_its_own_session(monkeypatch):
    import threading

    built = []
    lock = threading.Lock()

    def make(self):
        session = FakeSession(_empty)
        with lock:
            built.append(session)
        return session

    monkeypatch.setattr(PrometheusClient, "_make_session", make)
    client = PrometheusClient("http://p", 60, 30)
    threads = [threading.Thread(target=lambda: client.query("up", 1000)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(built) == 4


def test_the_module_does_not_import_requests():
    import sys
    assert not hasattr(prometheus, "requests")
    assert PrometheusClient("http://p", 60, 30).url == "http://p"
    assert "sgpu.scope.prometheus" in sys.modules


def _cfg(url):
    return Config(prometheus_url=url, sampling_period=45, sampling_period_explicit=True,
                  site_prom_config_path=None, thresholds=Thresholds(),
                  defaults=Defaults(workers=8, timeout=90.0))


def test_client_from_config_uses_defaults_timeout():
    client = client_from_config(_cfg("http://p:9090"))
    assert client.url == "http://p:9090"
    assert client.sampling_period == 45
    assert client.timeout == 90.0


def test_client_from_config_timeout_override():
    assert client_from_config(_cfg("http://p:9090"), timeout=5).timeout == 5


@pytest.mark.parametrize("given", [0, 0.0, -1, None])
def test_a_request_without_a_positive_limit_uses_the_built_in_one(monkeypatch, given):
    session = FakeSession(_empty)
    monkeypatch.setattr(PrometheusClient, "_make_session", lambda self: session)
    client = PrometheusClient("http://p", 60, given)
    assert client.timeout == 60
    client.query("up", 1000, 0)
    client.query_range("up", 0, 60, 60, -1)
    client.query("up", 1000, 7)
    assert [call["timeout"] for call in session.calls] == [60, 60, 7]


def test_a_zero_timeout_in_the_file_lifts_the_slurm_limit_and_keeps_one_for_prometheus(
        tmp_path):
    from sgpu.scope import config
    path = tmp_path / "scope.toml"
    path.write_text('[prometheus]\nurl = "http://p:9090"\n\n[defaults]\ntimeout = 0\n')
    cfg = config.load_config(str(path))
    assert cfg.defaults.timeout == 0
    assert client_from_config(cfg).timeout == 60
    assert client_from_config(cfg, timeout=0).timeout == 60


def test_a_negative_timeout_in_the_file_is_refused_by_name(tmp_path):
    from sgpu.scope import config
    from sgpu.scope.errors import ScopeError
    path = tmp_path / "scope.toml"
    path.write_text("[defaults]\ntimeout = -5\n")
    with pytest.raises(ScopeError, match=r"\[defaults\] timeout cannot be negative"):
        config.load_config(str(path))


class _Clock:
    def __init__(self):
        self.now = 0.0
        self.slept = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def _limiter(rate, burst):
    clock = _Clock()
    return prometheus.RateLimiter(rate, burst, monotonic=clock.monotonic,
                                  sleep=clock.sleep), clock


def test_the_burst_is_never_delayed():
    limiter, clock = _limiter(rate=50, burst=200)
    for _ in range(200):
        limiter.acquire()
    assert clock.slept == []


def test_past_the_burst_it_paces_at_the_rate():
    limiter, clock = _limiter(rate=50, burst=4)
    for _ in range(4):
        limiter.acquire()
    limiter.acquire()
    assert clock.slept == [pytest.approx(1 / 50)]
    limiter.acquire()
    assert len(clock.slept) == 2 and clock.slept[-1] == pytest.approx(1 / 50)


def test_the_bucket_refills_but_does_not_bank_more_than_the_burst():
    limiter, clock = _limiter(rate=10, burst=3)
    for _ in range(3):
        limiter.acquire()
    clock.now += 100.0
    for _ in range(3):
        limiter.acquire()
    assert clock.slept == []
    limiter.acquire()
    assert clock.slept == [pytest.approx(1 / 10)]


def test_a_zero_rate_means_no_limiter_at_all(monkeypatch):
    import dataclasses
    base = _cfg("http://p:9090")
    assert client_from_config(dataclasses.replace(base, max_queries_per_second=0),
                              5).limiter is None
    assert client_from_config(base, 5).limiter is not None


def test_a_client_built_directly_is_not_paced():
    assert PrometheusClient("http://x", 60, 5).limiter is None


def test_a_refill_landing_a_hair_short_does_not_spin():
    limiter, clock = _limiter(rate=10, burst=1)
    limiter.acquire()
    clock.now = 100.0
    clock.now += 0.1
    limiter.acquire()
    assert len(clock.slept) <= 1, clock.slept


class _Dropped(Exception):
    pass


class FlakySession:
    def __init__(self, payload, fail):
        self.payload, self.remaining, self.calls = payload, fail, []

    def get(self, url, params=None, timeout=None):
        self.calls.append(url)
        if self.remaining > 0:
            self.remaining -= 1
            raise _Dropped("Connection aborted.")
        return FakeResponse(self.payload)


def _flaky(monkeypatch, fail, payload=None):
    payload = payload or _vector()
    made = []

    def make(self):
        session = FlakySession(payload, max(0, fail - sum(s.calls.__len__() for s in made)))
        made.append(session)
        return session

    monkeypatch.setattr(PrometheusClient, "_make_session", make)
    monkeypatch.setattr(PrometheusClient, "_transient", lambda self: (_Dropped,))
    monkeypatch.setattr(prometheus.time, "sleep", lambda _s: None)
    return PrometheusClient("http://p", 60, 30), made


def test_a_dropped_connection_is_retried_and_the_query_still_answers(monkeypatch):
    client, made = _flaky(monkeypatch, fail=1)
    assert client.query("up", 1000) == SAMPLE
    assert len(made) == 2, "the client did not replace its session"


def test_the_retry_opens_a_NEW_session_rather_than_reusing_the_dead_one(monkeypatch):
    client, made = _flaky(monkeypatch, fail=2)
    client.query("up", 1000)
    assert len(made) == 3
    assert all(len(s.calls) == 1 for s in made[:-1]), "a dead session was reused"


def test_a_drop_that_never_clears_still_fails(monkeypatch):
    client, made = _flaky(monkeypatch, fail=99)
    with pytest.raises(_Dropped):
        client.query("up", 1000)
    assert len(made) == prometheus.RETRIES + 1, "the retries are not bounded"


def test_a_drop_counts_one_failure_and_a_drop_the_retry_cleared_counts_none(monkeypatch):
    client, _made = _flaky(monkeypatch, fail=99)
    with pytest.raises(_Dropped):
        client.query_range("up", 1, 2, 60)
    assert (client.failures, client.last_failure) == (1, "_Dropped: Connection aborted.")
    cleared, _made = _flaky(monkeypatch, fail=1)
    assert cleared.query("up", 1000) == SAMPLE
    assert cleared.failures == 0


def test_a_range_query_is_retried_the_same_way(monkeypatch):
    client, made = _flaky(monkeypatch, fail=1, payload=_matrix())
    assert client.query_range("up", 1, 2, 60) == SAMPLES
    assert len(made) == 2


def test_a_query_prometheus_ANSWERED_badly_is_not_retried(monkeypatch):
    client, session = _client(monkeypatch, {"status": "error", "error": "boom"})
    with pytest.raises(RuntimeError):
        client.query("up", 1000)
    assert len(session.calls) == 1, "a rejected query was reissued"


def test_the_transient_list_does_not_import_requests_at_module_scope(monkeypatch):
    import ast
    import pathlib
    src = pathlib.Path(prometheus.__file__).read_text()
    tree = ast.parse(src)
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = {a.name for n in top if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module for n in top if isinstance(n, ast.ImportFrom) and n.module}
    assert not any(str(n).startswith("requests") for n in names), sorted(names)


def test_a_read_timeout_is_retried_too():
    import requests
    client = PrometheusClient("http://p", 60, 30)
    transient = client._transient()
    assert issubclass(requests.exceptions.ReadTimeout, transient)
    assert issubclass(requests.exceptions.ConnectTimeout, transient)
    assert issubclass(requests.exceptions.ConnectionError, transient)


def test_a_rejected_QUERY_is_still_not_retried():
    import requests
    client = PrometheusClient("http://p", 60, 30)
    assert not issubclass(requests.exceptions.HTTPError, client._transient())


def test_the_retries_stop_at_the_whole_call_deadline(monkeypatch):
    clock = _Clock()
    asked = []

    class Dropping:
        def get(self, url, params=None, timeout=None):
            asked.append(timeout)
            clock.now += 0.1
            raise _Dropped("Connection aborted.")

    monkeypatch.setattr(PrometheusClient, "_make_session", lambda self: Dropping())
    monkeypatch.setattr(PrometheusClient, "_transient", lambda self: (_Dropped,))
    monkeypatch.setattr(prometheus.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(prometheus.time, "sleep", clock.sleep)
    with pytest.raises(_Dropped):
        PrometheusClient("http://p", 60, 2.0).query("up", 1000)
    assert asked == [2.0, pytest.approx(1.4), pytest.approx(0.3)]
    assert clock.now <= 2.0


def _loopback(answer, stop):
    """A loopback HTTP server thread that sends ``answer`` as headers, then a space every 50 ms."""
    import socket
    import threading

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(4)
    listener.settimeout(0.2)

    def serve():
        with listener:
            while not stop.is_set():
                try:
                    conn, _addr = listener.accept()
                except OSError:
                    continue
                with conn:
                    try:
                        conn.recv(65536)
                        conn.sendall(answer)
                        while not stop.wait(0.05):
                            conn.sendall(b" ")
                    except OSError:
                        pass

    server = threading.Thread(target=serve, daemon=True)
    server.start()
    return "http://127.0.0.1:%d" % listener.getsockname()[1], server


def _ask_within(client, seconds):
    import threading
    import time

    outcome = {}

    def ask():
        started = time.monotonic()
        try:
            outcome["answer"] = client.query("up", 0)
        except Exception as exc:
            outcome["error"] = exc
        outcome["took"] = time.monotonic() - started

    asker = threading.Thread(target=ask, daemon=True)
    asker.start()
    asker.join(seconds)
    return asker.is_alive(), outcome


def test_a_trickling_answer_ends_at_the_whole_call_deadline():
    import threading

    import requests

    stop = threading.Event()
    url, server = _loopback(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                            b"Content-Length: 1000000\r\n\r\n", stop)
    try:
        hung, outcome = _ask_within(PrometheusClient(url, 60, 1.0), 15)
    finally:
        stop.set()
        server.join(5)
    assert not hung, "a 1 s query was still reading a trickle after 15 s"
    assert isinstance(outcome.get("error"), requests.exceptions.ReadTimeout), outcome
    assert outcome["took"] < 5, outcome


def test_a_prompt_answer_is_read_whole_through_the_bounded_session():
    import threading

    body = (b'{"status": "success", "data": {"resultType": "vector", "result": '
            b'[{"metric": {}, "value": [0, "1"]}]}}')
    stop = threading.Event()
    url, server = _loopback(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                            b"Content-Length: %d\r\n\r\n%s" % (len(body), body), stop)
    try:
        hung, outcome = _ask_within(PrometheusClient(url, 60, 5.0), 15)
    finally:
        stop.set()
        server.join(5)
    assert not hung and outcome.get("answer") == [{"metric": {}, "value": [0, "1"]}], outcome


def test_a_socket_with_no_descriptor_left_is_not_watched():
    from sgpu import _cutoff

    class Spent:
        @staticmethod
        def fileno():
            raise OSError("HTTPResponse has no file to get a fileno from")

    with _cutoff.within(60) as cutoff:
        cutoff.watch(Spent())
    assert not cutoff.passed


def _header_trickle(stop, prompt=(), heard=None):
    """A loopback HTTP server thread. On one connection it answers each request with the next of
    ``prompt``, then the request after them with a status line and a header that never ends,
    sent one byte every 50 ms, so no single wait on the socket is long. Each request it reads
    is added to ``heard``."""
    import socket
    import threading

    heard = [] if heard is None else heard
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(4)
    listener.settimeout(5)

    def serve():
        with listener:
            try:
                conn, _addr = listener.accept()
            except OSError:
                return
            with conn:
                try:
                    for answer in prompt:
                        heard.append(conn.recv(65536))
                        conn.sendall(answer)
                    heard.append(conn.recv(65536))
                    for byte in b"HTTP/1.1 200 OK\r\nX-Trickle: ":
                        if stop.wait(0.05):
                            return
                        conn.sendall(bytes([byte]))
                    while not stop.wait(0.05):
                        conn.sendall(b"a")
                except OSError:
                    pass

    server = threading.Thread(target=serve, daemon=True)
    server.start()
    return "http://127.0.0.1:%d" % listener.getsockname()[1], server


def test_headers_that_trickle_in_end_at_the_whole_call_deadline():
    import threading

    import requests

    stop = threading.Event()
    url, server = _header_trickle(stop)
    try:
        hung, outcome = _ask_within(PrometheusClient(url, 60, 1.0), 15)
    finally:
        stop.set()
        server.join(5)
    assert not hung, "a 1 s query was still reading trickled headers after 15 s"
    assert isinstance(outcome.get("error"), requests.exceptions.ReadTimeout), outcome
    assert outcome["took"] < 5, outcome


def test_headers_that_trickle_in_on_a_reused_connection_end_at_the_deadline():
    import threading
    import time

    import requests

    body = (b'{"status": "success", "data": {"resultType": "vector", "result": '
            b'[{"metric": {}, "value": [0, "1"]}]}}')
    stop = threading.Event()
    heard: list = []
    url, server = _header_trickle(stop, [b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                                         b"Content-Length: %d\r\n\r\n%s" % (len(body), body)],
                                  heard)
    client = PrometheusClient(url, 60, 1.0)
    outcome = {}

    def ask_twice():
        outcome["first"] = client.query("up", 0)
        started = time.monotonic()
        try:
            client.query("up", 0)
        except Exception as exc:
            outcome["error"] = exc
        outcome["took"] = time.monotonic() - started

    asker = threading.Thread(target=ask_twice, daemon=True)
    try:
        asker.start()
        asker.join(15)
    finally:
        stop.set()
        server.join(5)
    assert not asker.is_alive(), "the second query was still reading trickled headers after 15 s"
    assert outcome.get("first") == [{"metric": {}, "value": [0, "1"]}], outcome
    assert [request.split(b" ")[0] for request in heard] == [b"GET", b"GET"], (
        "the second query did not go out on the connection the first one used")
    assert isinstance(outcome.get("error"), requests.exceptions.ReadTimeout), outcome
    assert outcome["took"] < 5, outcome


def _one_connection(heard):
    """A loopback server thread that takes one connection. It adds b"" to ``heard`` when the
    connection comes, then puts what it reads of the request in its place."""
    import socket
    import threading

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(4)
    listener.settimeout(10)

    def serve():
        with listener:
            try:
                conn, _addr = listener.accept()
            except OSError:
                return
            heard.append(b"")
            with conn:
                conn.settimeout(5)
                try:
                    heard[-1] = conn.recv(65536)
                except OSError:
                    pass

    server = threading.Thread(target=serve, daemon=True)
    server.start()
    return listener.getsockname()[1], server


def test_a_host_name_lookup_that_hangs_ends_at_the_whole_call_deadline(monkeypatch):
    import socket
    import threading

    import requests

    heard: list = []
    port, server = _one_connection(heard)
    release = threading.Event()
    real = socket.getaddrinfo

    def lookup(host, *args, **kwargs):
        if host == "prom.test":
            release.wait(30)
            host = "127.0.0.1"
        return real(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    try:
        hung, outcome = _ask_within(PrometheusClient("http://prom.test:%d" % port, 60, 1.0), 15)
    finally:
        release.set()
        server.join(15)
    assert not hung, "a 1 s query was still looking up its host after 15 s"
    assert isinstance(outcome.get("error"), requests.exceptions.ReadTimeout), outcome
    assert outcome["took"] < 5, outcome
    assert heard == [b""], "the query went out once the late lookup ended: %r" % heard


def _buildinfo_trickle(stop):
    """A loopback Prometheus thread that answers each query at once with one sample, and its
    build info with a body that trickles in a byte every 50 ms, one connection at a time."""
    import json
    import socket
    import threading

    body = json.dumps({"status": "success", "data": {
        "resultType": "vector", "result": [{"metric": {}, "value": [0, "1"]}]}}).encode()
    answer = (b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n"
              b"Content-Length: %d\r\n\r\n%s" % (len(body), body))
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(8)
    listener.settimeout(0.2)

    def serve():
        with listener:
            while not stop.is_set():
                try:
                    conn, _addr = listener.accept()
                except OSError:
                    continue
                with conn:
                    try:
                        if b"/api/v1/status/buildinfo" not in conn.recv(65536):
                            conn.sendall(answer)
                            continue
                        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                                     b"Content-Length: 100000\r\n\r\n"
                                     b'{"status": "success", "data": {"application": "')
                        while not stop.wait(0.05):
                            conn.sendall(b"x")
                    except OSError:
                        pass

    server = threading.Thread(target=serve, daemon=True)
    server.start()
    return "http://127.0.0.1:%d" % listener.getsockname()[1], server


def test_build_info_that_trickles_in_ends_at_the_probe_deadline(monkeypatch):
    import io
    import threading
    import time

    from sgpu.scope import probe

    stop = threading.Event()
    url, server = _buildinfo_trickle(stop)
    monkeypatch.setattr(prometheus, "client_from_config",
                        lambda cfg, timeout: PrometheusClient(url, 60, timeout))
    out = io.StringIO()
    outcome = {}

    def check():
        started = time.monotonic()
        outcome["client"] = probe.check_prometheus(out, object(), 1.0)
        outcome["took"] = time.monotonic() - started

    checker = threading.Thread(target=check, daemon=True)
    try:
        checker.start()
        checker.join(15)
    finally:
        stop.set()
        server.join(5)
    assert not checker.is_alive(), "the probe was still reading a trickled build info after 15 s"
    assert outcome["took"] < 5, outcome
    assert outcome["client"] is not None
    assert ("%s  reachable, server kind unknown, because the build info query failed (" % url
            in out.getvalue()), out.getvalue()


def test_a_late_socket_that_cannot_be_held_is_refused_rather_than_let_through():
    import threading

    from sgpu import _cutoff

    class Spent:
        @staticmethod
        def fileno():
            raise OSError("HTTPResponse has no file to get a fileno from")

    hold = threading.Event()
    try:
        with _cutoff.within(0.1) as cutoff:
            with pytest.raises(_cutoff.Expired):
                cutoff.call(lambda: hold.wait(10))
            with pytest.raises(OSError):
                cutoff.watch(Spent())
    finally:
        hold.set()
    assert cutoff.passed and not cutoff.reached


def test_a_value_returned_after_the_caller_left_is_discarded():
    import threading

    from sgpu import _cutoff

    hold, done = threading.Event(), threading.Event()
    discarded = []

    def discard(value):
        discarded.append(value)
        done.set()

    with _cutoff.within(0.1) as cutoff:
        with pytest.raises(_cutoff.Expired):
            cutoff.call(lambda: hold.wait(10) and "late", discard=discard)
    hold.set()
    assert done.wait(10) and discarded == ["late"]


class _ScrapeTimes:
    """Answers timestamp() of a selector with ``times``, the raw scrape time at each stamp."""

    def __init__(self, times):
        self.times = times
        self.asked = []

    def query_range(self, query, start, end, step, timeout=None):
        self.asked.append(query)
        return [{"metric": {"UUID": "GPU-a"},
                 "values": [[at, str(when)] for at, when in self.times.items()]}]


@pytest.mark.parametrize("times,kept,breaks", [
    ({1000: 1000, 1060: 1000, 1120: 1120, 1180: 1120}, [1000, 1120], []),
    ({1000: 941, 1060: 1031, 1120: 1119, 1180: 1121}, [1000, 1060, 1120, 1180], []),
    ({1000: 941, 1060: 1032, 1120: 1119, 1180: 1121}, [1000, 1060, 1120, 1180], [1060]),
    ({1000: 1000, 1120: 1120}, [1000, 1120], []),
], ids=["one-scrape-two-steps", "a-step-and-a-half-apart", "further-apart", "time-unknown"])
def test_a_sample_stands_only_for_its_own_raw_scrape_and_breaks_after_a_gap(times, kept,
                                                                             breaks):
    found = [{"metric": {"__name__": "m", "UUID": "GPU-a"},
              "values": [[at, str(at)] for at in (1000, 1060, 1120, 1180)]}]
    client = _ScrapeTimes(times)
    out = prometheus.own_scrapes(client, found, 'm{UUID="GPU-a"}', 1000, 1180, 60, None)
    assert client.asked == ['timestamp(m{UUID="GPU-a"})']
    assert [[at, int(value)] for one in out for at, value in one["values"]] == [
        [at, at] for at in kept]
    assert [at for one in out for at in one["breaks"]] == breaks


def test_no_scrape_times_are_asked_for_when_nothing_was_found():
    client = _ScrapeTimes({})
    assert prometheus.own_scrapes(client, [], "m", 1000, 1180, 60, None) == []
    assert client.asked == []


def test_a_strict_scrape_bound_compares_the_raw_sample_time_with_the_step():
    assert prometheus.scraped_within('m{UUID="GPU-a"}', 60) == (
        'timestamp(m{UUID="GPU-a"}) > time() - 60')


def test_an_expired_limit_sends_no_prometheus_request(monkeypatch):
    now = [0.0]
    limit = limits.TimeLimit(1, clock=lambda: now[0])
    now[0] = 2.0
    monkeypatch.setattr(limits, "_LIMIT", limit)
    client, session = _client(monkeypatch, _vector())
    with pytest.raises(requests.exceptions.Timeout):
        client.query("up", 1000)
    assert session.calls == []


def test_a_prometheus_request_waits_no_longer_than_the_time_left(monkeypatch):
    now = [0.0]
    limit = limits.TimeLimit(10, clock=lambda: now[0])
    now[0] = 8.0
    monkeypatch.setattr(limits, "_LIMIT", limit)
    client, session = _client(monkeypatch, _vector())
    assert client.query("up", 1000, 60) == SAMPLE
    assert len(session.calls) == 1
    assert 0 < session.calls[0]["timeout"] <= 2
