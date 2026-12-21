import httpx
import pytest

from utils import config, websearch

HTML = """<html><head><title>T</title><style>p{color:red}</style><script>alert('x')</script></head>
<body><nav>Home | About</nav><h1>Bangalore weather</h1><p>Today it is   sunny, 30 degrees.</p>
<footer>Copyright</footer></body></html>"""


@pytest.fixture(autouse=True)
def public_dns(monkeypatch):
    """Pretend every host resolves to a public address unless a test says otherwise."""
    hosts = {"localhost": "127.0.0.1", "intranet.test": "192.168.1.5", "metadata.test": "169.254.169.254"}

    def fake_getaddrinfo(host, port, *args, **kwargs):
        return [(2, 1, 6, "", (hosts.get(host, "93.184.216.34"), port))]

    monkeypatch.setattr(websearch.socket, "getaddrinfo", fake_getaddrinfo)


def client_for(handler):
    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)


def test_extract_text_drops_scripts_menus_and_footer():
    text = websearch.extract_text(HTML)
    assert "Bangalore weather" in text and "Today it is sunny, 30 degrees." in text
    assert "alert" not in text and "Home | About" not in text and "Copyright" not in text and "color:red" not in text


def test_fetch_page_text_reads_a_normal_page():
    page = websearch.fetch_page_text(
        "https://news.example/a", client_for(lambda r: httpx.Response(200, html=HTML))
    )
    assert "sunny" in page


@pytest.mark.parametrize(
    "url", ["http://localhost/admin", "http://intranet.test/x", "http://metadata.test/latest", "file:///etc/passwd", "ftp://x.y/z", "https://"]
)
def test_private_and_unsafe_urls_are_never_requested(url):
    def handler(request):
        raise AssertionError("must not make a request")

    assert websearch.fetch_page_text(url, client_for(handler)) is None


def test_redirect_to_private_address_is_blocked():
    def handler(request):
        if request.url.host == "news.example":
            return httpx.Response(302, headers={"location": "http://metadata.test/latest"})
        raise AssertionError("followed a redirect into a private address")

    assert websearch.fetch_page_text("https://news.example/a", client_for(handler)) is None


def test_public_redirect_is_followed_and_loops_stop():
    def handler(request):
        if request.url.path == "/old":
            return httpx.Response(301, headers={"location": "/new"})
        return httpx.Response(200, html=HTML)

    assert "sunny" in websearch.fetch_page_text("https://news.example/old", client_for(handler))

    loop = client_for(lambda r: httpx.Response(302, headers={"location": "/again"}))
    assert websearch.fetch_page_text("https://news.example/loop", loop) is None


def test_non_html_errors_and_huge_pages_are_handled():
    pdf = client_for(lambda r: httpx.Response(200, content=b"%PDF", headers={"content-type": "application/pdf"}))
    assert websearch.fetch_page_text("https://x.example/a.pdf", pdf) is None
    assert websearch.fetch_page_text("https://x.example/", client_for(lambda r: httpx.Response(404))) is None

    def boom(request):
        raise httpx.ConnectError("down")

    assert websearch.fetch_page_text("https://x.example/", client_for(boom)) is None

    big = "<p>" + "word " * 50_000 + "</p>"
    text = websearch.fetch_page_text("https://x.example/", client_for(lambda r: httpx.Response(200, html=big)))
    assert len(text) <= config.WEB_PAGE_CHARS


def test_add_page_text_only_opens_top_results(monkeypatch):
    opened = []
    monkeypatch.setattr(websearch, "fetch_page_text", lambda url, client=None: opened.append(url) or f"text of {url}")
    results = [{"title": str(i), "url": f"https://s.example/{i}", "snippet": "s"} for i in range(5)]
    out = websearch.add_page_text(results, pages=2)
    assert sorted(opened) == ["https://s.example/0", "https://s.example/1"]
    assert out[0]["text"] == "text of https://s.example/0" and "text" not in out[2]
    assert websearch.add_page_text([{"title": "t", "url": "https://a.example", "snippet": "s"}], pages=0)[0].get("text") is None


def test_prompt_prefers_full_page_text_over_snippet():
    from utils import chatbot

    prompt = chatbot.build_results_prompt(
        "weather?",
        [],
        [
            {"title": "A", "url": "https://a.example", "snippet": "short snippet", "text": "FULL PAGE TEXT"},
            {"title": "B", "url": "https://b.example", "snippet": "only snippet here"},
        ],
    )
    assert "FULL PAGE TEXT" in prompt and "short snippet" not in prompt
    assert "only snippet here" in prompt
