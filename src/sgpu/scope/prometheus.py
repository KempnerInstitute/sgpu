import math
import sys
import threading
import time
from collections.abc import Callable

from .. import _cliutil, _cutoff, _epoch, _whole
from . import config, limits

_TOKEN_EPS = 1e-9

FAILURE_WIDTH = 120

_MIN_WAIT = 1e-4

RETRIES = 3
RETRY_BACKOFF = 0.5


class RateLimiter:
    def __init__(self, rate: float, burst: int,
                 monotonic: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.rate = float(rate)
        self.burst = max(1, int(burst))
        self._monotonic = monotonic
        self._sleep = sleep
        self._tokens = float(self.burst)
        self._last = monotonic()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = self._monotonic()
                self._tokens = min(float(self.burst),
                                   self._tokens + (now - self._last) * self.rate)
                self._last = now
                if self._tokens >= 1.0 - _TOKEN_EPS:
                    self._tokens = max(0.0, self._tokens - 1.0)
                    return
                wait = ((1.0 - self._tokens) / self.rate if self.rate > 0
                        else _MIN_WAIT * 10)
            self._sleep(max(wait, _MIN_WAIT))


class QueryFailed(RuntimeError):
    """Prometheus refused a query or answered it with a malformed result, so it says nothing of
    the series asked for.

    An answer with no series says they are absent; a query that failed leaves them unknown.
    """


class NotAsked(QueryFailed):
    """A query of a fetch that an earlier query lost on the way ended, never sent."""


def lost_on_the_way(exc: BaseException) -> bool:
    """Whether ``exc`` lost a query on the way, by a timeout or a failed connection, rather than
    refusing it or answering it with something that could not be read."""
    return isinstance(exc, OSError) and not isinstance(exc, ValueError)


class Fetch:
    """``client`` for one fetch, such as one job's series and figures.

    After the first query lost on the way (see :func:`lost_on_the_way`), every later query of
    the fetch fails at once as NotAsked, so a server that hangs costs one timeout per fetch. A
    query refused or answered with a malformed result fails alone, and the fetch goes on.
    """

    def __init__(self, client) -> None:
        self.client = client
        self.lost = ""

    def __getattr__(self, name):
        return getattr(self.client, name)

    def _ask(self, ask, *args):
        if self.lost:
            raise NotAsked("not asked after an earlier query was lost: %s" % self.lost)
        try:
            return ask(*args)
        except Exception as exc:
            if lost_on_the_way(exc):
                self.lost = failure(exc)
            raise

    def query(self, query: str, at, timeout: float | None = None) -> list[dict]:
        return self._ask(self.client.query, query, at, timeout)

    def query_range(self, query: str, start, end, step,
                    timeout: float | None = None) -> list[dict]:
        return self._ask(self.client.query_range, query, start, end, step, timeout)


RESULT_TYPES = ("vector", "matrix", "scalar", "string")

RANGE_TYPES = ("matrix",)


def _pair(sample) -> bool:
    return isinstance(sample, list) and len(sample) == 2


def _series_shaped(series, samples: str) -> bool:
    if not isinstance(series, dict):
        return False
    labels, held = series.get("metric"), series.get(samples)
    if not (isinstance(labels, dict)
            and all(isinstance(k, str) and isinstance(v, str) for k, v in labels.items())):
        return False
    return _pair(held) if samples == "value" else (isinstance(held, list)
                                                   and all(_pair(one) for one in held))


def answered(data, kinds=RESULT_TYPES) -> list[dict]:
    """The series of a successful answer's ``data``, or ValueError saying how it is malformed.

    ``data`` holds a ``resultType`` among ``kinds`` and a ``result`` of that type as the
    Prometheus HTTP API writes it: a vector is a list of series, each a label set under
    ``metric`` and a sample under ``value``; a matrix is a list of series, each with a list of
    samples under ``values``; a scalar or a string is one sample, given back as a series
    without labels. A sample is a time and a value, which the readers judge one by one. A
    series that carries only histogram samples has none of these and is malformed here. An
    empty vector or matrix is an answer with no series, never malformed.
    """
    if not isinstance(data, dict):
        raise ValueError("no data")
    kind, result = data.get("resultType"), data.get("result")
    if kind not in kinds:
        raise ValueError("resultType %r where %s was asked for" % (kind, " or ".join(kinds)))
    if kind in ("scalar", "string"):
        if not _pair(result):
            raise ValueError("a %s result that is not a sample" % kind)
        return [{"metric": {}, "value": result}]
    samples = "value" if kind == "vector" else "values"
    if not isinstance(result, list):
        raise ValueError("a %s result that is not a list" % kind)
    if not all(_series_shaped(one, samples) for one in result):
        raise ValueError("a %s series without a label set and %s" % (kind, samples))
    return result


def failure(exc: BaseException) -> str:
    """Why a query failed, on one line and with credentials redacted, to name in a reason."""
    text = str(exc) if isinstance(exc, QueryFailed) else "%s: %s" % (type(exc).__name__, exc)
    first = (text.splitlines() or [type(exc).__name__])[0]
    return _cliutil.redact_credentials(first)[:FAILURE_WIDTH]


def warn_unknown(jobid: str, failed: dict[str, str]) -> None:
    """Warn of each query of ``failed``, by metric why it failed, so that a view leaving the
    metric blank never shows it as absent."""
    for why in failed.values():
        print("warn: job %s: %s; its readings are unknown, not absent" % (jobid, why),
              file=sys.stderr)


def request_timeout(timeout: float | None) -> float:
    """The limit on one Prometheus request: ``timeout`` when positive, else the built-in default.

    A request needs a limit; 0, which lifts the limit on the Slurm commands, has none to give.
    """
    return timeout if timeout and timeout > 0 else config.DEFAULT_TIMEOUT


class _WatchedConnection:
    """Mixed into a urllib3 connection class so that its socket answers to the thread's cutoff.

    A new socket is watched once it is connected, before TLS starts on it, and a pooled one
    when a request goes out on it.
    """

    def _new_conn(self):
        sock = super()._new_conn()
        _cutoff.watch(sock)
        return sock

    def request(self, *args, **kwargs):
        if self.sock is not None:
            _cutoff.watch(self.sock)
        return super().request(*args, **kwargs)


_WATCHED: dict = {}


def _watched(pool_class):
    """``pool_class`` with its connections watched; a class already watched comes back as it is."""
    if issubclass(pool_class.ConnectionCls, _WatchedConnection):
        return pool_class
    if pool_class not in _WATCHED:
        connection = type(pool_class.ConnectionCls.__name__,
                          (_WatchedConnection, pool_class.ConnectionCls), {})
        _WATCHED[pool_class] = type(pool_class.__name__, (pool_class,),
                                    {"ConnectionCls": connection})
    return _WATCHED[pool_class]


def _watch_pools(manager):
    manager.pool_classes_by_scheme = {scheme: _watched(pool) for scheme, pool
                                      in manager.pool_classes_by_scheme.items()}
    return manager


def _adapter():
    """A requests adapter whose connections, direct or through a proxy, are watched."""
    import requests

    class Adapter(requests.adapters.HTTPAdapter):
        def init_poolmanager(self, *args, **kwargs):
            super().init_poolmanager(*args, **kwargs)
            _watch_pools(self.poolmanager)

        def proxy_manager_for(self, proxy, **proxy_kwargs):
            return _watch_pools(super().proxy_manager_for(proxy, **proxy_kwargs))

    return Adapter()


def _watched_session():
    import requests
    session = requests.Session()
    adapter = _adapter()
    for prefix in ("http://", "https://"):
        session.mount(prefix, adapter)
    return session


def _read_whole(session, url: str, params: dict | None, timeout: float):
    response = session.get(url, params=params, timeout=timeout, stream=True)
    try:
        response.content
    except BaseException:
        response.close()
        raise
    return response


class _BoundedSession:
    """A requests session whose ``get`` has the whole answer within ``timeout`` or raises.

    requests bounds connecting and each wait on the socket by ``timeout``. A cutoff bounds the
    call as a whole as well, from the host name lookup to the last byte of the body. The call
    runs on a thread of its own, waited for no longer than the limit. At the limit the cutoff
    shuts the socket down, which ends a TLS handshake, a header read or a body read blocked on
    it at once, so an answer that trickles in, headers included, cannot outlast it. A lookup
    or a connection still under way is left to its thread, whose socket is shut down as soon
    as it is open. The response is then closed, the session replaced, and ReadTimeout raised.
    """

    def __init__(self) -> None:
        self._session = _watched_session()

    def get(self, url: str, params: dict | None, timeout: float):
        import requests
        session = self._session
        response = None
        with _cutoff.within(timeout) as cutoff:
            try:
                response = cutoff.call(lambda: _read_whole(session, url, params, timeout),
                                       discard=lambda late: late.close())
            except Exception:
                if not cutoff.passed:
                    raise
            if cutoff.passed:
                if response is not None:
                    response.close()
                self._session = _watched_session()
                raise requests.exceptions.ReadTimeout("no complete answer within %gs" % timeout)
        return response


class PrometheusClient:
    def __init__(self, url: str, sampling_period: int, timeout: float | None,
                 limiter: RateLimiter | None = None):
        self.url = url
        self.sampling_period = sampling_period
        self.timeout = request_timeout(timeout)
        self.limiter = limiter
        self._local = threading.local()
        self._failure_lock = threading.Lock()
        self.failures = 0
        self.last_failure = ""

    def _failed(self, why: str) -> str:
        with self._failure_lock:
            self.failures += 1
            self.last_failure = why
        return why

    def _make_session(self):
        return _BoundedSession()

    @property
    def _session(self):
        session = getattr(self._local, "session", None)
        if session is None:
            session = self._make_session()
            self._local.session = session
        return session

    def get_json(self, path: str, timeout: float | None = None):
        """The decoded JSON answer at ``path``, read whole within the limit as a query is."""
        limit = timeout if timeout and timeout > 0 else self.timeout
        return self._get(path, {}, limit).json()

    def _transient(self):
        import requests
        return (requests.exceptions.ConnectionError,
                requests.exceptions.ChunkedEncodingError,
                requests.exceptions.Timeout)

    def _get(self, path: str, params: dict, timeout: float):
        """The answer to one call, which ends within ``timeout``: every attempt and wait between.

        The time is counted from the rate limiter's go-ahead. A retry that would start past it
        is not made, and the last error is raised instead.
        """
        limit = limits.current()
        if limit.expired():
            import requests
            raise requests.exceptions.Timeout("the --max-time limit was reached")
        if self.limiter is not None:
            self.limiter.acquire()
        timeout = limit.cap(timeout)
        deadline = time.monotonic() + timeout
        left = timeout
        delay = RETRY_BACKOFF
        for attempt in range(RETRIES + 1):
            try:
                return self._session.get(self.url + path, params=params, timeout=left)
            except self._transient() as exc:
                if attempt == RETRIES or time.monotonic() + delay >= deadline:
                    raise
                self._local.session = None
                print("note: prometheus connection dropped (%s); retrying in %.1fs (%d/%d)"
                      % (type(exc).__name__, delay, attempt + 1, RETRIES), file=sys.stderr)
                time.sleep(delay)
                delay *= 2
                left = max(deadline - time.monotonic(), _MIN_WAIT)

    def _result(self, path: str, params: dict, timeout: float | None,
                kinds=RESULT_TYPES) -> list[dict]:
        """The result (see :func:`answered`). A query refused or answered with a malformed
        result raises QueryFailed, and one lost on the way raises its own error; failures
        counts each of them."""
        try:
            limit = timeout if timeout and timeout > 0 else self.timeout
            payload = self._get(path, params, limit).json()
        except Exception as exc:
            self._failed("%s: %s" % (type(exc).__name__, exc))
            raise
        if not isinstance(payload, dict):
            raise QueryFailed(self._failed("malformed answer: not a JSON object"))
        if payload.get("status") != "success":
            raise QueryFailed(self._failed(str(payload.get("error")
                                               or "prometheus query failed")))
        try:
            return answered(payload.get("data"), kinds)
        except ValueError as exc:
            raise QueryFailed(self._failed("malformed answer: %s" % exc)) from None

    def query(self, query: str, at, timeout: float | None = None) -> list[dict]:
        return self._result("/api/v1/query", {"query": query, "time": at}, timeout)

    def query_range(self, query: str, start, end, step,
                    timeout: float | None = None) -> list[dict]:
        """The series; a query that failed raises, never reading as one without series."""
        return self._result("/api/v1/query_range",
                            {"query": query, "start": start, "end": end, "step": step},
                            timeout, RANGE_TYPES)


def client_from_config(cfg: config.Config | None = None,
                       timeout: float | None = None) -> PrometheusClient:
    cfg = config.get_config() if cfg is None else cfg
    url, sampling_period = config.resolve_prometheus(cfg)
    if not timeout or timeout <= 0:
        timeout = cfg.defaults.timeout
    limiter = (RateLimiter(cfg.max_queries_per_second, cfg.query_burst)
               if cfg.max_queries_per_second > 0 else None)
    return PrometheusClient(url, sampling_period, timeout, limiter)


def scraped_within(selector: str, seconds: int) -> str:
    """A filter that holds at a step only while ``selector``'s newest raw sample was scraped
    strictly within ``seconds`` before it.

    ``timestamp()`` of a bare selector is the time of the raw sample itself, not of the step.
    At a query step of ``seconds`` one scrape therefore satisfies it at one step at most,
    whether the backend's range windows are open or closed at their start.
    """
    return "timestamp(%s) > time() - %d" % (selector, seconds)


def _series_key(metric: dict) -> tuple:
    return tuple(sorted((name, value) for name, value in metric.items() if name != "__name__"))


def _stamp(at) -> int | None:
    return _epoch.instant(at)


def _scrape_times(series: list[dict]) -> dict[tuple, dict[int, float]]:
    out: dict[tuple, dict[int, float]] = {}
    for one in series:
        times = out.setdefault(_series_key(one.get("metric") or {}), {})
        for at, when in one.get("values") or []:
            stamp, scraped = _stamp(at), _whole.sample(when)
            if stamp is not None and scraped is not None:
                times[stamp] = scraped
    return out


def continues(before: float, after: float, step: int) -> bool:
    """Whether the raw scrape at ``after`` continues from the one at ``before``, the scrapes
    behind two samples a step apart.

    It does when it is no more than a step and a half later. The half step lets a scrape run
    late, yet never joins the scrapes either side of one that never arrived, which are two
    steps apart.
    """
    return after - before <= 1.5 * step


def own_scrape_times(client: PrometheusClient, found: list[dict], selector: str, start: int,
                     end: int, step: int, timeout: float | None) -> list[dict[int, float]]:
    """For each series of ``found``, a range query at ``step`` over ``selector``, the raw
    scrape time behind each of its samples that stands for a raw scrape of its own, by stamp.

    The raw scrape behind a sample is the time ``timestamp(selector)`` gives at its stamp. It
    must be strictly within the step before the stamp, so no scrape stands for two steps. A
    sample that fails this, or whose raw scrape time is not known, has none. Nothing is asked
    when nothing was found.
    """
    if not found:
        return []
    times = _scrape_times(client.query_range("timestamp(%s)" % selector, start, end, step,
                                             timeout))
    out = []
    for one in found:
        scraped = times.get(_series_key(one.get("metric") or {}), {})
        own: dict[int, float] = {}
        for at, _value in one.get("values") or []:
            stamp = _stamp(at)
            if stamp is None:
                continue
            when = scraped.get(stamp)
            if when is not None and stamp - step < when <= stamp:
                own[stamp] = when
        out.append(own)
    return out


def own_scrapes(client: PrometheusClient, found: list[dict], selector: str, start: int,
                end: int, step: int, timeout: float | None) -> list[dict]:
    """``found``, a range query at ``step`` over ``selector``, less each sample that does not
    stand for a raw scrape of its own, with the raw scrape time of each sample kept by stamp
    under ``scrapes``, and the stamps of the samples that do not continue from the series'
    sample a step before listed under ``breaks``.

    A sample without a raw scrape of its own (see :func:`own_scrape_times`) is dropped and
    leaves a gap, as a missed scrape does. A sample continues from the series' sample a step
    earlier only when its raw scrape continues from the scrape behind that one (see
    :func:`continues`). A sample that does not continue keeps its reading, which is still a
    scrape of its own: only the run through it is broken. ``breaks`` looks within one series
    only; a caller that reads several series as one, such as a card's series before and after
    its exporter was replaced, checks the scrapes across them.
    """
    out = []
    for one, own in zip(found, own_scrape_times(client, found, selector, start, end, step,
                                                timeout)):
        kept = [[at, value] for at, value in one.get("values") or [] if _stamp(at) in own]
        breaks = [stamp for stamp, when in own.items()
                  if stamp - step in own and not continues(own[stamp - step], when, step)]
        if kept:
            out.append(dict(one, values=kept, breaks=breaks, scrapes=own))
    return out


def merge_scrapes(into: dict[int, tuple[float, float]], own: dict[int, float]) -> None:
    """Add one series' raw scrape times by stamp, ``own``, to ``into``, which keeps the
    earliest and the newest scrape at each stamp."""
    for stamp, when in own.items():
        earliest, newest = into.get(stamp, (when, when))
        into[stamp] = (min(earliest, when), max(newest, when))


def discontinued(scrapes: dict[int, tuple[float, float]], stamps: set[int],
                 step: int) -> set[int]:
    """The stamps of a unit's samples, ``stamps``, whose raw scrapes do not continue from those
    of the sample a step before.

    ``scrapes`` holds, by stamp, the earliest and the newest raw scrape within the step of
    every series read as one (see :func:`merge_scrapes`): those of a metric for a card or a
    host, or those that give a card to the job. A sample continues when the earliest of its
    scrapes continues from the newest scrape behind the sample a step before (see
    :func:`continues`), so those series, read as one, never went more than a step and a half
    without a scrape, whichever series took over from which. A sample that has no such
    scrape, which a clip yet let through, continues from no sample, and none continues from
    it.
    """
    out = set()
    for stamp in stamps:
        here, before = scrapes.get(stamp), scrapes.get(stamp - step)
        if here is None or (stamp - step in stamps
                            and (before is None or not continues(before[1], here[0], step))):
            out.add(stamp)
    return out


def query_value(client: PrometheusClient, query: str, at, timeout: float | None,
                failed: list[str] | None = None):
    """Each series ``query`` answers at ``at``, as its labels and its value: NaN when the value
    is unknown (see :func:`sgpu._whole.sample`), None when the series holds no value.

    A query that fails answers no series, and adds why it failed to ``failed`` when given.
    """
    try:
        found = client.query(query, at, timeout)
    except Exception as exc:
        if failed is not None:
            failed.append(failure(exc))
        return []
    out = []
    for series in found:
        try:
            reading = _whole.sample(series["value"][1])
            out.append((series["metric"], math.nan if reading is None else reading))
        except (KeyError, IndexError, TypeError):
            out.append((series.get("metric", {}), None))
    return out
