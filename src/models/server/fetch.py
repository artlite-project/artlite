"""The images that a chat request names by URL (``image_url`` parts with http or https), read before its prompt is built
(``with_images``): llama-server's limits (10 MB, 10 seconds), and as there only from public addresses, so that a request
cannot read what this machine alone reaches (a router's pages, a cloud's metadata); ``--media-allow-private-urls`` lifts
that. The host is resolved once, the address checked and then connected to, redirects included."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import ipaddress
import socket
from typing import Any

import httpx

from .errors import bad_request
from .schemas import Message

MOST, SECONDS, REDIRECTS = 10 << 20, 10.0, 5
CONNECT = 3.0  # (seconds for one of a host's addresses: one that does not answer leaves time for the next)


NAT64, COMPATIBLE = ipaddress.ip_network("64:ff9b::/96"), ipaddress.ip_network("::/96")


def public(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Whether an address is a public one, an IPv4 address inside an IPv6 one too (mapped, or a translator's)."""
    if isinstance(ip, ipaddress.IPv6Address):
        if ip in COMPATIBLE or ip.is_site_local:
            return False
        ip = ipaddress.IPv4Address(int(ip) & 0xffffffff) if ip in NAT64 else ip.ipv4_mapped or ip
    return ip.is_global and not ip.is_multicast


async def addresses(host: str, port: int, *, private: bool) -> list[str]:
    """The addresses of ``host``. OSError: it has none, or (``private`` false) one that is not public."""
    found = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    ips = list(dict.fromkeys(str(at[0]) for *_, at in found))
    if not private and not all(map(public, map(ipaddress.ip_address, ips))):
        raise OSError("not a public address (--media-allow-private-urls)")
    return ips


async def opened(client: httpx.AsyncClient, at: httpx.URL, *, private: bool) -> httpx.Response:
    """The response of ``at``, its body to be read, from the first of its host's ``addresses`` that takes a
    connection."""
    host = at.raw_host.decode("ascii")  # (as the URL names it: Python's own encoding of ``at.host`` differs)
    ips = await addresses(host, at.port or {"http": 80, "https": 443}[at.scheme], private=private)
    for left, ip in zip(range(len(ips) - 1, -1, -1), ips, strict=True):
        ask = client.build_request("GET", at.copy_with(host=ip), headers={"Host": at.netloc.decode("ascii")},
                                   extensions={"sni_hostname": host})
        try:
            return await client.send(ask, stream=True)
        except (httpx.ConnectError, httpx.ConnectTimeout):
            if not left:
                raise
    raise OSError("no address")


async def fetch(client: httpx.AsyncClient, url: str, *, private: bool = False) -> bytes:
    """The body of ``url``. ApiError (400): it cannot be read, named by its host (the rest of a URL may hold a key)."""
    host = "its host"
    try:
        async with asyncio.timeout(SECONDS):
            for _ in range(REDIRECTS + 1):
                at = httpx.URL(url)
                host = at.host or host
                if at.scheme not in ("http", "https") or not at.host or (at.port or 0) > 65535:
                    raise OSError("not an http(s) URL")
                async with contextlib.aclosing(await opened(client, at, private=private)) as r:
                    if r.has_redirect_location:
                        url = str(at.join(r.headers["location"]))
                        continue
                    if r.status_code != 200:
                        raise OSError(f"status {r.status_code}")
                    if r.headers.get("content-encoding", "identity").lower() != "identity":
                        raise OSError("a compressed body")  # (not asked for: a few KB of it may hold gigabytes)
                    body = bytearray()
                    async for chunk in r.aiter_raw():
                        body += chunk
                        if len(body) > MOST:
                            raise OSError(f"more than {MOST >> 20} MB")
                    return bytes(body)
            raise OSError(f"more than {REDIRECTS} redirects")
    except TimeoutError:
        raise bad_request(f"the image at {host} cannot be read: no answer within {SECONDS:g} seconds") from None
    except (OSError, ValueError, httpx.HTTPError, httpx.InvalidURL) as e:
        raise bad_request(f"the image at {host} cannot be read: {e}") from None


def image_url(part: dict[str, Any]) -> str | None:
    """The http(s) URL of an ``image_url`` part, or None."""
    u = part.get("image_url") if part.get("type") == "image_url" else None
    u = u.get("url") if isinstance(u, dict) else u
    return u if isinstance(u, str) and u.lower().startswith(("http://", "https://")) else None


async def with_images(messages: list[Message], *, private: bool = False) -> list[Message]:
    """The messages with the images they name by URL as data URIs (each URL read once)."""
    urls = dict.fromkeys(u for m in messages if isinstance(m.content, list) for p in m.content if (u := image_url(p)))
    if not urls:
        return messages
    # (no connection is used twice: it would serve another host of the same address without a look at its certificate)
    async with httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(SECONDS, connect=CONNECT),
                                 limits=httpx.Limits(max_keepalive_connections=0), headers={
                                     "User-Agent": "artlite-server", "Accept": "image/*",
                                     "Accept-Encoding": "identity"}) as client:
        got = dict(zip(urls, await asyncio.gather(*(fetch(client, u, private=private) for u in urls)), strict=True))
    read = {u: {"type": "image_url", "image_url": {"url": "data:;base64," + base64.b64encode(b).decode()}}
            for u, b in got.items()}
    return [m.model_copy(update={"content": [read[u] if (u := image_url(p)) else p for p in m.content]})
            if isinstance(m.content, list) else m for m in messages]
