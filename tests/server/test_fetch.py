"""Images by URL (``models.server.fetch``) from a small HTTP server on this machine: read where private addresses are
allowed, refused where not (a redirect to one too), the limits on size, time and redirects; a chat request's images."""

import asyncio
import base64
import gzip
import http.server
import ipaddress
import threading
from collections.abc import Iterator

import httpx
import pytest
from fastapi.testclient import TestClient

from models.server import fetch
from models.server.errors import ApiError
from models.server.schemas import Message

from .fakes import app_of, chat, make, wait_ready

IMAGE = b"\x89PNG and more bytes"


class Handler(http.server.BaseHTTPRequestHandler):
    """/a.png: the image; /to/N: N redirects to it; /big: more than the most; /zip: compressed; /slow: nothing."""

    def do_GET(self) -> None:
        kind, _, n = self.path[1:].partition("/")
        self.server.seen.append((self.path, self.headers["Host"]))  # ty: ignore[unresolved-attribute]
        if kind == "to":
            self.send_response(302)
            self.send_header("Location", f"/to/{int(n) - 1}" if int(n) > 1 else "/a.png")
            self.end_headers()
        elif kind == "slow":
            threading.Event().wait(1)
        elif kind == "none":
            self.send_error(404)
        else:
            body = bytes(fetch.MOST + 1) if kind == "big" else IMAGE
            self.send_response(200)
            if kind == "zip":
                body = gzip.compress(bytes(100))
                self.send_header("Content-Encoding", "gzip")
            self.end_headers()
            self.wfile.write(body)

    def log_message(self, *_: object) -> None:
        pass


@pytest.fixture
def site() -> Iterator[http.server.ThreadingHTTPServer]:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.seen, server.handle_error = [], lambda *_: None  # (a client that stops reading a body)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join(5)


def url_of(site: http.server.ThreadingHTTPServer, path: str) -> str:
    return f"http://localhost:{site.server_address[1]}{path}"


def get(url: str, *, private: bool = True) -> bytes:
    async def run() -> bytes:
        async with httpx.AsyncClient(trust_env=False) as client:
            return await fetch.fetch(client, url, private=private)
    return asyncio.run(run())


def test_fetch(site: http.server.ThreadingHTTPServer, monkeypatch: pytest.MonkeyPatch) -> None:
    """The body, its redirects followed, the host named as the URL has it; the limits' errors name the host alone."""
    assert get(url_of(site, "/a.png")) == IMAGE == get(url_of(site, f"/to/{fetch.REDIRECTS}"))
    assert {h for _, h in site.seen} == {f"localhost:{site.server_address[1]}"}
    monkeypatch.setattr(fetch, "SECONDS", 0.2)
    for path, error in (("/big/1?key=1", "more than 10 MB"), (f"/to/{fetch.REDIRECTS + 1}", "redirects"),
                        ("/none", "status 404"), ("/zip", "a compressed body"), ("/slow", "no answer within 0.2 seconds")):
        with pytest.raises(ApiError) as e:
            get(url_of(site, path))
        assert e.value.status == 400 and error in e.value.message and "localhost" in e.value.message, path
        assert "key=1" not in e.value.message


def test_private(site: http.server.ThreadingHTTPServer, monkeypatch: pytest.MonkeyPatch) -> None:
    """Addresses that are not public are not connected to, whatever name or form they have, nor by a redirect."""
    port = site.server_address[1]
    for host in ("localhost", "127.0.0.1", "[::1]", "[::ffff:127.0.0.1]", "2130706433", "0.0.0.0", "10.1.2.3",
                 "169.254.169.254", "192.168.0.1", "224.0.0.1"):
        with pytest.raises(ApiError, match="not a public address"):
            get(f"http://{host}:{port}/a.png", private=False)
    assert not site.seen
    allowed = iter([True, False])  # (the first host's address passes, as a public site's; it redirects here)
    addresses = fetch.addresses

    async def public_first(host: str, port: int, *, private: bool) -> list[str]:
        return await addresses(host, port, private=next(allowed))

    with monkeypatch.context() as m, pytest.raises(ApiError, match="not a public address"):
        m.setattr(fetch, "addresses", public_first)
        get(url_of(site, "/to/1"), private=False)
    assert [p for p, _ in site.seen] == ["/to/1"]
    for bad in ("ftp://a/b", "http://", "http:///a", "http://no.such.host.invalid/a", "http://localhost:99999/a"):
        with pytest.raises(ApiError, match="cannot be read"):
            get(bad)


@pytest.mark.parametrize("ip,want", [
    ("8.8.8.8", True), ("2001:4860:4860::8888", True), ("64:ff9b::8.8.8.8", True), ("::ffff:8.8.8.8", True),
    ("127.0.0.1", False), ("100.64.0.1", False), ("fe80::1", False), ("fc00::1", False), ("fec0::1", False),
    ("::", False), ("::127.0.0.1", False), ("::ffff:10.0.0.1", False), ("64:ff9b::169.254.169.254", False),
    ("64:ff9b::a00:1", False), ("ff0e::1", False)])
def test_public(ip: str, want: bool) -> None:
    """Public addresses, an IPv4 one inside an IPv6 one judged as itself."""
    assert fetch.public(ipaddress.ip_address(ip)) is want


def test_host_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """A host name is looked up and named as the URL has it, an international one in the form of today's rules."""
    asked = []

    async def none(host: str, port: int, *, private: bool) -> list[str]:
        asked.append((host, port))
        raise OSError("looked up")

    monkeypatch.setattr(fetch, "addresses", none)
    for url in ("https://fa\u00df.de/a", "http://xn--fa-hia.de:81/a", "http://EXAMPLE.com/a"):
        with pytest.raises(ApiError, match="looked up"):
            get(url)
    assert asked == [("xn--fa-hia.de", 443), ("xn--fa-hia.de", 81), ("example.com", 80)]


def test_messages(site: http.server.ThreadingHTTPServer) -> None:
    """A conversation's images by URL as data URIs, each URL read once; the other parts and messages as they are."""
    url = url_of(site, "/a.png")
    part = {"type": "image_url", "image_url": {"url": url}}
    text = {"type": "text", "text": url}
    given = [Message(role="user", content=[part, text]), Message(role="assistant", content="ok"),
             Message(role="user", content=[{"type": "image_url", "image_url": url}])]
    out = asyncio.run(fetch.with_images(given, private=True))
    data = {"type": "image_url", "image_url": {"url": "data:;base64," + base64.b64encode(IMAGE).decode()}}
    assert [m.content for m in out] == [[data, text], "ok", [data]] and len(site.seen) == 1
    assert given[0].content == [part, text]


def test_chat(site: http.server.ThreadingHTTPServer) -> None:
    """A chat request with an image by URL: private addresses need the option; base64 alone is an image too."""
    ask = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url_of(site, "/a.png")}}]}]
    model, _npu, engine = make(vision=True)
    with TestClient(app_of(engine)) as client:
        assert wait_ready(engine, 5)
        r = chat(client, ask)
        assert r.status_code == 400 and "--media-allow-private-urls" in r.json()["error"]["message"]
        ask[0]["content"][0]["image_url"]["url"] = base64.b64encode(IMAGE).decode()
        assert chat(client, ask).status_code == 200
        assert model.rendered[0][0]["content"] == [{"type": "image", "image": IMAGE}]
    ask[0]["content"][0]["image_url"]["url"] = url_of(site, "/a.png")
    with TestClient(app_of(engine, media_allow_private_urls=True)) as client:
        assert chat(client, ask).status_code == 200
        assert model.rendered[0][0]["content"] == [{"type": "image", "image": IMAGE}]
