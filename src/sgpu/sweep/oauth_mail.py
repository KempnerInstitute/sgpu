import base64
import dataclasses
import errno
import http.client
import json
import os
import re
import socket
import ssl
import stat
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from email.message import EmailMessage
from email.utils import getaddresses

from .. import _cliutil, _cutoff
from . import records, settings
from .records import load_toml, utcnow
from .vocabulary import DONE, FAILED, UNKNOWN

TENANT_ENV = "SGPU_SWEEP_O365_TENANT_ID"
CLIENT_ENV = "SGPU_SWEEP_O365_CLIENT_ID"
SECRET_ENV = "SGPU_SWEEP_O365_CLIENT_SECRET"

FIELDS: tuple[tuple[str, str], ...] = (
    ("tenant_id", TENANT_ENV),
    ("client_id", CLIENT_ENV),
    ("client_secret", SECRET_ENV),
)

TOKEN_URL = "https://login.microsoftonline.com/%s/oauth2/v2.0/token"
SEND_URL = "https://graph.microsoft.com/v1.0/users/%s/sendMail"
SCOPE = "https://graph.microsoft.com/.default"

TIMEOUT = 60

ERROR_MAX = 65536
ANSWER_MAX = 1048576

ACCEPTED = 202

UNREACHED = (errno.ECONNREFUSED, errno.ENETUNREACH, errno.EHOSTUNREACH)

CACHE_VERSION = 1
CACHE_MODE = 0o600
CACHE_MAX = 65536

LIFETIME_DEFAULT = 3600
LIFETIME_MAX = 86400

CA_BUNDLES = (
    "/etc/pki/tls/certs/ca-bundle.crt",
    "/etc/ssl/certs/ca-certificates.crt",
    "/etc/pki/tls/cert.pem",
)


_CONTEXT: ssl.SSLContext | None = None


class _WatchedTLS(ssl.SSLSocket):
    """A TLS socket that answers to the calling thread's cutoff from before its handshake."""

    def do_handshake(self, block: bool = False) -> None:
        _cutoff.watch(self)
        super().do_handshake(block)


def tls_context() -> ssl.SSLContext:
    global _CONTEXT
    if _CONTEXT is not None:
        return _CONTEXT
    context = ssl.create_default_context()
    context.sslsocket_class = _WatchedTLS
    if not context.cert_store_stats()["x509_ca"]:
        for path in CA_BUNDLES:
            if os.path.exists(path):
                context.load_verify_locations(cafile=path)
                break
        else:
            try:
                import certifi
                context.load_verify_locations(cafile=certifi.where())
            except (ImportError, OSError):
                pass
    _CONTEXT = context
    return context


class TransportError(RuntimeError):
    pass


class Unanswered(TransportError):
    """The request may have reached the server, and no answer says whether it acted on it."""


class Malformed(TransportError):
    """The token endpoint answered, but not with a token that can be used."""


@dataclasses.dataclass(frozen=True)
class Credentials:
    tenant_id: str
    client_id: str
    client_secret: str


_JWT = re.compile(r"\beyJ[A-Za-z0-9._-]{10,}")
_BEARER = re.compile(r"(?i)\bBearer\s+\S+")
_SECRET_PARAM = re.compile(r"(?i)(client_secret=)[^&\s]+")
_B64TOKEN = re.compile(r"[A-Za-z0-9\-._~+/]+=*")
_DIGITS = re.compile(r"[0-9]+")


def scrub(text: str, creds: Credentials | None = None) -> str:
    if creds and creds.client_secret:
        text = text.replace(creds.client_secret, "***")
    text = _SECRET_PARAM.sub(r"\1***", text)
    text = _BEARER.sub("Bearer ***", text)
    return _JWT.sub("***", text)


_WARNED: set = set()


def _warn_once(key: str, message: str) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        print(message, file=sys.stderr)


def _is_private(info: os.stat_result) -> bool:
    return (stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid()
            and not info.st_mode & (stat.S_IRGRP | stat.S_IROTH))


def _table(path: str) -> dict:
    if not path or not os.path.exists(path):
        return {}
    mode = os.stat(path).st_mode
    if mode & stat.S_IROTH:
        raise settings.ConfigError(
            "%s is world-readable (mode %04o) and holds a client secret. "
            "Run: chmod 600 %s" % (_cliutil.redact_path(path), stat.S_IMODE(mode),
                                   _cliutil.redact_path(path)))
    if mode & stat.S_IRGRP:
        _warn_once("creds-mode:" + path,
                   "oauth-mail: %s is group-readable (mode %04o); chmod 600 %s"
                   % (_cliutil.redact_path(path), stat.S_IMODE(mode),
                      _cliutil.redact_path(path)))
    return load_toml(path)


def credentials(path: str) -> Credentials:
    table = _table(path)
    values = {name: str(settings.pick(None, env, table.get(name, ""), "")).strip()
              for name, env in FIELDS}
    missing = [name for name, _ in FIELDS if not values[name]]
    if missing:
        raise settings.ConfigError(
            "OAuth mail is missing %s. Put %s in %s, or export %s. %s"
            % (", ".join(missing),
               "them" if len(missing) > 1 else "it",
               _cliutil.redact_path(path) or "a file named by [mail] oauth_credentials",
               ", ".join(env for name, env in FIELDS if name in missing),
               _where(path)))
    return Credentials(**values)


def _where(path: str) -> str:
    if not path:
        return "No credentials file is configured; see [mail] oauth_credentials."
    if not os.path.exists(path):
        return "There is no file at %s." % _cliutil.redact_path(path)
    return "%s was read." % _cliutil.redact_path(path)


def check_ready(path: str, sender: str) -> Credentials:
    creds = credentials(path)
    if "@" not in sender or sender.rsplit("@", 1)[1] in ("", "localhost"):
        raise settings.ConfigError(
            "[mail] from_address is %s, which Microsoft 365 cannot send as. It must be the "
            "mailbox the Azure app is scoped to, for example hpc-notices@example.org."
            % _cliutil.shown(sender))
    return creds


def _record(creds: Credentials, granted: str, expiry: float) -> dict:
    return {
        "version": CACHE_VERSION,
        "tenant_id": creds.tenant_id,
        "client_id": creds.client_id,
        "scope": SCOPE,
        "access_token": granted,
        "expires_at": expiry,
        "expires_at_utc": utcnow(expiry),
        "obtained_at": utcnow(),
        "note": ("sgpu sweep Microsoft Graph access token. Safe to delete; the next round "
                 "asks for another. Until it expires it can send mail as the configured "
                 "mailbox, so it is not safe to share."),
    }


def _cache_read(path: str, creds: Credentials) -> tuple[str, float] | None:
    if not path:
        return None
    try:
        handle = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        info = os.fstat(handle)
        if not _is_private(info):
            _warn_once("cache-mode:" + path,
                       "oauth-mail: ignoring the token cache %s; mode %04o, owner uid %d. A "
                       "cached bearer must be 0600 and owned by the account running the round."
                       % (path, stat.S_IMODE(info.st_mode), info.st_uid))
            return None
        record = json.loads(os.read(handle, CACHE_MAX).decode("utf-8"))
    except (OSError, ValueError, UnicodeDecodeError, RecursionError):
        return None
    finally:
        os.close(handle)

    if (not isinstance(record, dict)
            or record.get("version") != CACHE_VERSION
            or record.get("tenant_id") != creds.tenant_id
            or record.get("client_id") != creds.client_id
            or record.get("scope") != SCOPE):
        return None
    granted = record.get("access_token")
    expiry = record.get("expires_at")
    now = time.time()
    if (not isinstance(granted, str) or not _is_token(granted) or isinstance(expiry, bool)
            or not isinstance(expiry, (int, float)) or not now < expiry <= now + LIFETIME_MAX):
        return None
    return granted, float(expiry)


def _is_token(value: str) -> bool:
    """Whether ``value`` can go out as a bearer token: a b64token of RFC 6750, section 2.1."""
    return _B64TOKEN.fullmatch(value) is not None


def _grant(answer: object) -> tuple[str, int]:
    """The access token and its lifetime in seconds from the token endpoint's answer.

    An answer of any other shape raises Malformed, whose message holds nothing from it.
    """
    if not isinstance(answer, dict):
        raise Malformed("the token endpoint's answer is not a JSON object")
    granted = answer.get("access_token")
    if not isinstance(granted, str) or not _is_token(granted):
        raise Malformed("the token endpoint's answer has no usable access_token")
    kind = answer.get("token_type", "Bearer")
    if not isinstance(kind, str) or kind.lower() != "bearer":
        raise Malformed("the token endpoint's answer has a token_type other than Bearer")
    lifetime = answer.get("expires_in")
    if lifetime is None:
        return granted, LIFETIME_DEFAULT
    seconds = _lifetime(lifetime)
    if seconds is None:
        raise Malformed("the token endpoint's answer has an expires_in that is not a "
                        "positive whole number of seconds")
    return granted, seconds


def _lifetime(value: object) -> int | None:
    """``expires_in`` in whole seconds, at most LIFETIME_MAX, or None when it is not one.

    It is a JSON number or a string of decimal digits, since some token services send a string.
    """
    if isinstance(value, str) and _DIGITS.fullmatch(value):
        digits = value.lstrip("0")
        value = LIFETIME_MAX + 1 if len(digits) > len(str(LIFETIME_MAX)) else int(digits or "0")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not value.is_integer():
        return None
    if value <= 0:
        return None
    return int(min(value, LIFETIME_MAX))


def _write_private(path: str, text: str) -> None:
    records.write_atomic(path, text, CACHE_MODE)


def _verify_private(path: str) -> None:
    try:
        info = os.stat(path)
    except OSError:
        return
    if not _is_private(info):
        _discard(path)
        raise OSError("the filesystem gave it mode %04o rather than %04o"
                      % (stat.S_IMODE(info.st_mode), CACHE_MODE))


def _discard(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _cache_write(path: str, creds: Credentials, granted: str, expiry: float) -> None:
    if not path:
        return
    try:
        _write_private(path, json.dumps(_record(creds, granted, expiry),
                                        indent=2, sort_keys=True) + "\n")
        _verify_private(path)
    except OSError as exc:
        _warn_once("cache-write:" + path,
                   "oauth-mail: the token was not cached in %s (%s). The round is unaffected; "
                   "each process asks for its own." % (path, scrub(str(exc), creds)))


_TOKENS: dict[tuple[str, str], tuple[str, float]] = {}


def forget_tokens() -> None:
    _TOKENS.clear()
    _WARNED.clear()


def token(creds: Credentials, cache: str = "") -> str:
    key = (creds.tenant_id, creds.client_id)
    held = _TOKENS.get(key)
    if held and held[1] > time.time():
        return held[0]
    stored = _cache_read(cache, creds)
    if stored:
        _TOKENS[key] = stored
        return stored[0]
    body = urllib.parse.urlencode({
        "client_id": creds.client_id,
        "client_secret": creds.client_secret,
        "grant_type": "client_credentials",
        "scope": SCOPE,
    }).encode("ascii")
    request = urllib.request.Request(
        TOKEN_URL % urllib.parse.quote(creds.tenant_id, safe=""), data=body,
        headers={"Content-Type": "application/x-www-form-urlencoded"})
    granted, lifetime = _grant(_open(request, creds))
    expiry = time.time() + max(lifetime - 60, 0)
    _TOKENS[key] = (granted, expiry)
    _cache_write(cache, creds, granted, expiry)
    return granted


def granted_roles(bearer: str) -> list[str] | None:
    try:
        claims = bearer.split(".")[1]
        padded = claims + "=" * (-len(claims) % 4)
        decoded = json.loads(base64.urlsafe_b64decode(padded))
    except (IndexError, ValueError, TypeError, RecursionError):
        return None
    roles = decoded.get("roles") if isinstance(decoded, dict) else None
    if not isinstance(roles, list) or not all(isinstance(role, str) for role in roles):
        return None
    return roles


def probe(path: str, sender: str, cache: str = "") -> tuple[bool, list[str]]:
    lines = ["credentials: %s" % (_cliutil.redact_path(path) or "<none: the environment only>"),
             "token cache: %s" % (_cliutil.redact_path(cache)
                                  or "<none: the token is never written to disk>")]
    try:
        creds = check_ready(path, sender)
    except settings.ConfigError as exc:
        return False, lines + ["failed     : %s" % exc]
    lines += ["tenant     : %s" % creds.tenant_id,
              "client     : %s" % creds.client_id,
              "secret     : set (%d characters, not shown)" % len(creds.client_secret),
              "sending as : %s" % sender]
    reused = _cache_read(cache, creds) is not None
    try:
        bearer = token(creds, cache)
    except Malformed as exc:
        return False, lines + [
            "token      : unusable answer; %s" % exc,
            "",
            "The token endpoint answered, but not with a token sgpu can use. This is not a",
            "refusal of the credentials, which comes back as an HTTP error."]
    except TransportError as exc:
        return False, lines + [
            "token      : refused; %s" % exc,
            "",
            "A refusal here is the secret, the client id or the tenant; not a permission.",
            "AADSTS7000222 means the secret has expired and has to be rotated in Azure."]
    lines.append("token      : granted, so the secret, client id and tenant are all good")
    if cache:
        written = _cache_read(cache, creds)
        if not written:
            lines.append("cache      : not usable; this token stays in this process")
        else:
            lines.append("cache      : %s, good until %s"
                         % ("reused" if reused else "written", utcnow(written[1])))

    roles = granted_roles(bearer)
    if roles is None:
        lines.append("permission : could not read the token's roles; try a real send")
    elif "Mail.Send" in roles:
        lines.append("permission : Mail.Send is granted to the application")
    else:
        return False, lines + [
            "permission : Mail.Send is not granted. This token carries %s."
            % (", ".join(roles) or "no application permissions at all"),
            "",
            "A Global Admin has to add the application (not delegated) Mail.Send",
            "permission to this app and press Grant admin consent."]
    lines += [
        "",
        "Not checked, because Graph has no dry run for sendMail: the Exchange",
        "ApplicationAccessPolicy that scopes this app to %s," % sender,
        "and whether that mailbox exists. Those appear as 403 and 404 on a real send."]
    return True, lines


def recipients(message: EmailMessage, header: str = "To") -> list[str]:
    return [address for _, address
            in getaddresses(message.get_all(header) or []) if address]


def payload(message: EmailMessage, sender: str) -> dict:
    headers = [{"name": name, "value": value} for name, value in message.items()
               if name.lower().startswith("x-")]
    html = message.get_body(preferencelist=("html",))
    plain = message.get_body(preferencelist=("plain",))
    shown = html if html is not None else plain
    body = {
        "subject": message["Subject"] or "",
        "body": {"contentType": "HTML" if shown is html and html is not None else "Text",
                 "content": shown.get_content() if shown is not None else ""},
        "toRecipients": [{"emailAddress": {"address": address}}
                         for address in recipients(message)],
        "from": {"emailAddress": {"address": sender}},
    }
    answer = recipients(message, "Reply-To")
    if answer:
        body["replyTo"] = [{"emailAddress": {"address": address}} for address in answer]
    blind = recipients(message, "Bcc")
    if blind:
        body["bccRecipients"] = [{"emailAddress": {"address": address}} for address in blind]
    if headers:
        body["internetMessageHeaders"] = headers
    return {"message": body, "saveToSentItems": False}


def deliver(message: EmailMessage, sender: str,
            creds: Credentials, cache: str = "") -> tuple[str, str]:
    """Sends one message: ``done``, ``failed``, or ``unknown`` when Graph may have taken it."""
    if not recipients(message):
        return FAILED, "the message has no To address"
    try:
        bearer = token(creds, cache)
        request = urllib.request.Request(
            SEND_URL % urllib.parse.quote(sender, safe="@"),
            data=json.dumps(payload(message, sender)).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer %s" % bearer})
    except TransportError as exc:
        return FAILED, str(exc)
    try:
        _open(request, creds, expect=ACCEPTED)
    except Unanswered as exc:
        return UNKNOWN, str(exc)
    except TransportError as exc:
        return FAILED, str(exc)
    return DONE, ""


def _open(request: urllib.request.Request, creds: Credentials,
          expect: int | None = None) -> object:
    """The reply to one request; with ``expect`` set, the request submits something.

    The whole exchange, from the host name lookup to the last byte of the answer, an error
    answer's body included, ends within TIMEOUT. It runs on a thread of its own, waited for no
    longer. At the limit its socket is shut down, and what was read by then is not taken as the
    answer, because the end of the stream can pass for the end of the headers or the body. A
    lookup or a connection still under way is left to its thread, and the socket it opens is
    shut down before its TLS handshake, so the request never goes out after the limit.

    A submission answered ``expect`` is taken without its body being read. It is ``Unanswered``
    whenever the host may have taken it: an answer of HTTP 500 or more, another success, an
    answer that cannot be read, an exchange cut off at TIMEOUT once a connection was open, or a
    connection that failed once the host may have had some of the request. It fails outright
    only on an answer below 500, or when the host was never reached: its name did not resolve,
    the connection was refused or had no route, its certificate failed, or TIMEOUT came before
    a connection was open.
    """
    context = tls_context()
    with _cutoff.within(TIMEOUT) as cutoff:
        try:
            status, raw = cutoff.call(lambda: _exchange(request, expect, context))
            if cutoff.passed:
                raise _late(request, expect)
            if expect is not None:
                if status == expect:
                    return None
                raise Unanswered(scrub(
                    "%s may have taken the request; it answered HTTP %d, not %d"
                    % (_host(request), status, expect), creds))
            return _decoded(raw, _host(request))
        except _cutoff.Expired:
            if not cutoff.reached:
                raise TransportError("%s could not be reached within %gs"
                                     % (_host(request), TIMEOUT)) from None
            raise _late(request, expect) from None
        except urllib.error.HTTPError as exc:
            if expect is not None and exc.code >= 500:
                raise Unanswered("%s may have taken the request; it answered %s"
                                 % (_host(request), _explain(exc, creds))) from None
            raise TransportError(_explain(exc, creds)) from None
        except (urllib.error.URLError, OSError) as exc:
            if _is_certificate_failure(exc):
                raise TransportError(
                    "%s could not be verified: no certificate authorities are loaded. Looked "
                    "in %s. Point $SSL_CERT_FILE at a CA bundle, or install one at those paths."
                    % (_host(request), ", ".join(CA_BUNDLES))) from None
            unreached = isinstance(exc, urllib.error.URLError) and _unreached(exc)
            if cutoff.passed and not unreached:
                raise _late(request, expect) from None
            if not isinstance(exc, urllib.error.URLError):
                raise Unanswered(scrub(
                    "%s had the request and gave no answer: %s" % (_host(request), exc),
                    creds)) from None
            if expect is not None and not unreached:
                raise Unanswered(scrub(
                    "%s may have had the request when the connection failed: %s"
                    % (_host(request), exc), creds)) from None
            raise TransportError(scrub(
                "%s could not be reached: %s" % (_host(request), exc), creds)) from None
        except http.client.HTTPException as exc:
            if cutoff.passed:
                raise _late(request, expect) from None
            unread = "%s: %s" % (type(exc).__name__, exc)
            if expect is not None:
                raise Unanswered(scrub(
                    "%s may have taken the request; its answer could not be read: %s"
                    % (_host(request), unread), creds)) from None
            raise TransportError(scrub(
                "%s gave an answer that could not be read: %s" % (_host(request), unread),
                creds)) from None
        except ValueError as exc:
            if cutoff.passed:
                raise _late(request, expect) from None
            raise TransportError(scrub("unreadable reply: %s" % exc, creds)) from None


def _exchange(request: urllib.request.Request, expect: int | None,
              context: ssl.SSLContext) -> tuple[int, bytes]:
    """The answer's status, and at most ANSWER_MAX + 1 bytes of its body if not a submission."""
    with urllib.request.urlopen(request, timeout=TIMEOUT, context=context) as response:
        raw = b"" if expect is not None else response.read(ANSWER_MAX + 1)
        return response.status, raw


def _decoded(raw: bytes, host: str) -> object:
    """The JSON value of an answer's body, or None when the body is empty."""
    if len(raw) > ANSWER_MAX:
        raise Malformed("%s answered with a body larger than %d bytes" % (host, ANSWER_MAX))
    text = raw.decode("utf-8", "replace")
    if not text.strip():
        return None
    try:
        return json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise Malformed("%s answered with a body that is not JSON: %s" % (host, exc)) from None


def _late(request: urllib.request.Request, expect: int | None) -> TransportError:
    """The error for an exchange cut off at TIMEOUT; a submission may have been taken by then."""
    if expect is not None:
        return Unanswered("%s may have taken the request; it gave no complete answer within %gs"
                          % (_host(request), TIMEOUT))
    return TransportError("%s gave no complete answer within %gs" % (_host(request), TIMEOUT))


def _unreached(exc: urllib.error.URLError) -> bool:
    reason = exc.reason
    return isinstance(reason, socket.gaierror) or (
        isinstance(reason, OSError) and reason.errno in UNREACHED)


def _is_certificate_failure(exc: BaseException) -> bool:
    return any(isinstance(item, ssl.SSLCertVerificationError)
               for item in (exc, getattr(exc, "reason", None), exc.__cause__))


def _host(request: urllib.request.Request) -> str:
    return urllib.parse.urlsplit(request.full_url).netloc or request.full_url


def _explain(exc: urllib.error.HTTPError, creds: Credentials) -> str:
    """The error answer's message, read from at most ERROR_MAX bytes of its body; ``exc`` is closed."""
    raw = ""
    try:
        raw = exc.read(ERROR_MAX).decode("utf-8", "replace")
    except (OSError, http.client.HTTPException):
        pass
    finally:
        exc.close()
    return scrub("HTTP %d: %s" % (exc.code, _message(raw) or raw[:400] or exc.reason), creds)


def _message(raw: str) -> str:
    try:
        body = json.loads(raw)
    except (ValueError, RecursionError):
        return ""
    if not isinstance(body, dict):
        return ""
    error = body.get("error")
    nested = error if isinstance(error, dict) else {}
    for detail in (body.get("error_description"), nested.get("message"), nested.get("code"),
                   error):
        if isinstance(detail, str) and detail.strip():
            return detail.strip().splitlines()[0].strip()
    return ""
