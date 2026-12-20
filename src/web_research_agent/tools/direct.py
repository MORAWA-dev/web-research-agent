"""One authorized HTTPS hop, with an address pin and bounded HTTP framing."""

import asyncio
import ipaddress
import json
import re
import socket
import ssl
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from time import monotonic, sleep
from typing import Literal
from urllib.parse import urlsplit

import h11

from web_research_agent.source_policy import direct_url
from web_research_agent.tools.providers import ErrorKind, Provider, ProviderError

HEADER_LIMIT = 32 * 1024
BODY_LIMIT = 512 * 1024
AGENT = "web-research-agent"
REDIRECTS = {301, 302, 303, 307, 308}
_DNS_WORKER = """
import json, socket, sys
answers = socket.getaddrinfo(sys.argv[1], 443, family=socket.AF_UNSPEC,
                             type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP)
print(json.dumps(list(dict.fromkeys(row[4][0] for row in answers))[:33]))
"""


def _error(kind: ErrorKind) -> ProviderError:
    return ProviderError(Provider.DIRECT, kind)


def resolve(host: str, timeout: float) -> tuple[str, ...]:
    # An isolated process gives system DNS a killable deadline.
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-c", _DNS_WORKER, host],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=True,
            env={},
        )
        return tuple(json.loads(result.stdout))
    except subprocess.TimeoutExpired:
        raise _error(ErrorKind.TIMEOUT) from None
    except (OSError, ValueError, subprocess.CalledProcessError):
        raise _error(ErrorKind.DNS) from None


def _address(value: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    try:
        address = ipaddress.ip_address(value)
        if isinstance(address, ipaddress.IPv6Address):
            if address.scope_id or address.sixtofour or address.teredo:
                raise ValueError
            if address.ipv4_mapped is not None:
                address = address.ipv4_mapped
            elif (
                address not in ipaddress.IPv6Network("2000::/3")
                or address in ipaddress.IPv6Network("2001::/23")
                or address in ipaddress.IPv6Network("3fff::/20")
            ):
                raise ValueError
        if (
            not address.is_global
            or address.is_multicast
            or address.is_reserved
            or address.is_private
            or address.is_loopback
            or address.is_link_local
            or address.is_unspecified
            or isinstance(address, ipaddress.IPv4Address)
            and (
                address in ipaddress.IPv4Network("192.0.0.0/24")
                or address in ipaddress.IPv4Network("192.88.99.0/24")
            )
        ):
            raise ValueError
    except ValueError:
        raise _error(ErrorKind.SOURCE_POLICY) from None
    return address


@dataclass(frozen=True)
class HttpHop:
    status: int
    headers: tuple[tuple[bytes, bytes], ...]
    body: bytes = field(repr=False)

    def header(self, name: bytes) -> bytes | None:
        values = [value for key, value in self.headers if name == key.lower()]
        if len(values) > 1:
            raise _error(ErrorKind.INVALID_RESPONSE)
        return values[0] if values else None


@dataclass(frozen=True)
class DirectPage:
    status: int
    redirect_to: str | None = field(default=None, repr=False)
    media_type: Literal["text/plain", "text/html"] | None = None
    digest: str | None = None
    size: int | None = None
    text: str | None = field(default=None, repr=False)


def _content(hop: HttpHop) -> Literal["text/plain", "text/html"]:
    if (hop.header(b"content-encoding") or b"identity").lower() != b"identity":
        raise _error(ErrorKind.INVALID_RESPONSE)
    if hop.header(b"content-disposition") is not None:
        raise _error(ErrorKind.INVALID_RESPONSE)
    mime = hop.header(b"content-type") or b""
    match = re.fullmatch(
        rb'(text/html|text/plain)(?:\s*;\s*charset="?([a-z0-9-]+)"?)?', mime.lower()
    )
    if match is None or match[2] not in (None, b"utf-8", b"us-ascii"):
        raise _error(ErrorKind.INVALID_RESPONSE)
    size = hop.header(b"content-length")
    coding = hop.header(b"transfer-encoding")
    if coding is not None and (coding.lower() != b"chunked" or size is not None):
        raise _error(ErrorKind.INVALID_RESPONSE)
    if size is not None and (
        not size.isdigit() or len(size) > 10 or int(size) > BODY_LIMIT
    ):
        raise _error(ErrorKind.RESPONSE_LIMIT)
    return "text/plain" if match[1] == b"text/plain" else "text/html"


async def _exchange(host: str, path: str, address: str, timeout: float) -> HttpHop:
    async with asyncio.timeout(timeout):
        ip = _address(address)
        family = socket.AF_INET if ip.version == 4 else socket.AF_INET6
        endpoint = (address, 443)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.load_default_certs()
        context.set_alpn_protocols(["http/1.1"])
        sock = socket.socket(family, socket.SOCK_STREAM)
        writer = None
        try:
            sock.setblocking(False)
            await asyncio.get_running_loop().sock_connect(sock, endpoint)
            if ipaddress.ip_address(sock.getpeername()[0]) != ip:
                raise _error(ErrorKind.SOURCE_POLICY)
            reader, writer = await asyncio.open_connection(
                sock=sock,
                ssl=context,
                server_hostname=host,
                limit=HEADER_LIMIT,
            )
            http = h11.Connection(h11.CLIENT, max_incomplete_event_size=HEADER_LIMIT)
            request = http.send(
                h11.Request(
                    method="GET",
                    target=path,
                    headers=[
                        ("Host", host),
                        ("User-Agent", AGENT),
                        ("Connection", "close"),
                        ("Accept-Encoding", "identity"),
                        ("Accept", "text/plain, text/html"),
                    ],
                )
            )
            writer.write((request or b"") + (http.send(h11.EndOfMessage()) or b""))
            await writer.drain()
            headers = await reader.readuntil(b"\r\n\r\n")
            if len(headers) > HEADER_LIMIT:
                raise _error(ErrorKind.RESPONSE_LIMIT)
            http.receive_data(headers)
            response = http.next_event()
            if not isinstance(response, h11.Response):
                raise _error(ErrorKind.INVALID_RESPONSE)
            hop = HttpHop(response.status_code, tuple(response.headers), b"")
            if hop.status != 200:
                return hop
            _content(hop)
            body = bytearray()
            wire_bytes = 0
            while True:
                match http.next_event():
                    case h11.EndOfMessage(headers=trailers):
                        if trailers or http.trailing_data[0]:
                            raise _error(ErrorKind.INVALID_RESPONSE)
                        return HttpHop(hop.status, hop.headers, bytes(body))
                    case h11.Data(data=data):
                        body.extend(data)
                        if len(body) > BODY_LIMIT:
                            raise _error(ErrorKind.RESPONSE_LIMIT)
                    case _ if http.their_state is h11.CLOSED:
                        raise _error(ErrorKind.INVALID_RESPONSE)
                    case event if event is h11.NEED_DATA:
                        chunk = await reader.read(
                            min(8192, BODY_LIMIT - wire_bytes + 1)
                        )
                        wire_bytes += len(chunk)
                        if wire_bytes > BODY_LIMIT:
                            raise _error(ErrorKind.RESPONSE_LIMIT)
                        http.receive_data(chunk)
                    case _:
                        raise _error(ErrorKind.INVALID_RESPONSE)
        finally:
            if writer is None:
                sock.close()
            else:
                writer.transport.abort()


def transport(host: str, path: str, address: str, timeout: float) -> HttpHop:
    try:
        return asyncio.run(_exchange(host, path, address, timeout))
    except TimeoutError:
        raise _error(ErrorKind.TIMEOUT) from None
    except ssl.SSLError:
        raise _error(ErrorKind.TLS) from None
    except asyncio.LimitOverrunError:
        raise _error(ErrorKind.RESPONSE_LIMIT) from None
    except (asyncio.IncompleteReadError, h11.ProtocolError):
        raise _error(ErrorKind.INVALID_RESPONSE) from None
    except OSError:
        raise _error(ErrorKind.NETWORK) from None


class DirectSource:
    def __init__(
        self,
        domains: Sequence[str],
        *,
        resolver: Callable[[str, float], Sequence[str]] = resolve,
        transport: Callable[[str, str, str, float], HttpHop] = transport,
        clock: Callable[[], float] = monotonic,
        wait: Callable[[float], None] = sleep,
        origin_delay: float = 1.0,
        max_redirects: int = 2,
    ) -> None:
        if not 0 <= max_redirects <= 2:
            raise ValueError("Unsupported redirect limit")
        self.domains = tuple(domains)
        self.max_redirects = max_redirects
        self._resolve = resolver
        self._transport = transport
        self._clock = clock
        self._wait = wait
        self._origin_delay = origin_delay
        self._previous: dict[str, float] = {}

    def retrieve(self, url: str, *, timeout_seconds: float) -> DirectPage:
        deadline = self._clock() + timeout_seconds
        try:
            parsed = urlsplit(direct_url(url, self.domains))
        except ValueError:
            raise _error(ErrorKind.SOURCE_POLICY) from None
        host = parsed.netloc
        delay = (
            self._previous.get(host, float("-inf")) + self._origin_delay - self._clock()
        )
        if delay >= deadline - self._clock():
            raise _error(ErrorKind.TIMEOUT)
        if delay > 0:
            self._wait(delay)
        remaining = deadline - self._clock()
        if remaining <= 0:
            raise _error(ErrorKind.TIMEOUT)
        answers = self._resolve(host, remaining)
        if not answers or len(answers) > 32:
            raise _error(ErrorKind.SOURCE_POLICY)
        addresses = tuple(_address(answer) for answer in answers)
        remaining = deadline - self._clock()
        if remaining <= 0:
            raise _error(ErrorKind.TIMEOUT)
        try:
            hop = self._transport(host, parsed.path, str(addresses[0]), remaining)
        finally:
            self._previous[host] = self._clock()
        if self._clock() >= deadline:
            raise _error(ErrorKind.TIMEOUT)
        if hop.status in REDIRECTS:
            location = hop.header(b"location")
            if not location:
                raise _error(ErrorKind.INVALID_RESPONSE)
            try:
                return DirectPage(hop.status, redirect_to=location.decode("ascii"))
            except UnicodeError:
                raise _error(ErrorKind.SOURCE_POLICY) from None
        if hop.status == 429:
            raise _error(ErrorKind.RATE_LIMIT)
        if hop.status != 200:
            raise _error(
                ErrorKind.ACCESS if hop.status in (401, 403) else ErrorKind.HTTP_STATUS
            )
        media_type = _content(hop)
        if len(hop.body) > BODY_LIMIT:
            raise _error(ErrorKind.RESPONSE_LIMIT)
        size = hop.header(b"content-length")
        if size is not None and int(size) != len(hop.body):
            raise _error(ErrorKind.INVALID_RESPONSE)
        try:
            mime = hop.header(b"content-type") or b""
            text = hop.body.decode("ascii" if b"us-ascii" in mime.lower() else "utf-8")
        except UnicodeError:
            raise _error(ErrorKind.INVALID_RESPONSE) from None
        if parsed.path == "/robots.txt" and media_type != "text/plain":
            raise _error(ErrorKind.INVALID_RESPONSE)
        return DirectPage(
            hop.status,
            media_type=media_type,
            digest=sha256(hop.body).hexdigest(),
            size=len(hop.body),
            text=text,
        )
