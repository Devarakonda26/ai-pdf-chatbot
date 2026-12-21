"""Free web search (DuckDuckGo and other engines via the `ddgs` package).

Used when Gemini's own Google Search is unavailable (quota, billing). It needs no API key.
"""

import ipaddress
import socket
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

import httpx

from . import config
from .errors import AIServiceError
from .logger import get_logger

log = get_logger("websearch")

MAX_RESULTS = 5
_BACKENDS = ("tavily", "duckduckgo", "duckduckgo-html", "duckduckgo-worldwide", "bing", "brave", "yahoo", "auto")  # "auto" mixes many engines and can return off-topic pages, so it is the last resort
_SNIPPET_CHARS = 400


def _clean_results(raw) -> list[dict]:
    """Keep results with a web address; tolerate engines that name or format fields differently."""
    results, seen = [], set()
    for item in raw or []:
        if not isinstance(item, dict):
            item = getattr(item, "__dict__", {}) or {}
        url = str(item.get("href") or item.get("url") or item.get("link") or "").strip()
        if url.startswith("//"):
            url = "https:" + url
        elif url and not url.startswith(("http://", "https://")) and "." in url.split("/")[0] and " " not in url:
            url = "https://" + url
        if not url.startswith(("http://", "https://")) or url in seen:
            log.info("Dropped a search result (keys: %s, address starts: %.40r)", sorted(item)[:6], url)
            continue
        seen.add(url)
        snippet = " ".join(str(item.get("body") or item.get("snippet") or "").split())[:_SNIPPET_CHARS]
        results.append({"title": item.get("title") or url, "url": url, "snippet": snippet})
    return results


def _tavily(query: str, max_results: int) -> list[dict]:
    """Tavily search API (free plan; works from cloud servers where scraping gets blocked)."""
    key = config.get_tavily_key()
    if not key:
        return []
    response = httpx.post(
        "https://api.tavily.com/search",
        json={"query": query, "max_results": max_results, "search_depth": "basic"},
        headers={"Authorization": f"Bearer {key}"},
        timeout=config.WEB_SEARCH_TIMEOUT + 10,
    )
    response.raise_for_status()
    return [
        {"title": item.get("title", ""), "href": item.get("url", ""), "body": item.get("content", "")}
        for item in response.json().get("results", [])
    ]


def _kl(region: str) -> str:
    """ddgs writes regions as 'in-en'; DuckDuckGo's own form wants 'in-en' too, but 'wt-wt' means none."""
    return region or "wt-wt"


def _duckduckgo_html(query: str, max_results: int) -> list[dict]:
    """Ask DuckDuckGo's plain-HTML page directly (no library); a second way to reach the same engine."""
    import re
    from html import unescape
    from urllib.parse import parse_qs, unquote, urlparse

    response = httpx.post(
        "https://html.duckduckgo.com/html/",
        data={"q": query, "kl": _kl(config.WEB_SEARCH_REGION)},
        headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"},
        timeout=config.WEB_SEARCH_TIMEOUT,
        follow_redirects=True,
    )
    response.raise_for_status()
    tag = re.compile(r"<[^>]+>")
    links = re.findall(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', response.text, flags=re.S)
    snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', response.text, flags=re.S)
    results = []
    for index, (href, title) in enumerate(links[:max_results]):
        href = unescape(href)
        if href.startswith("//"):
            href = "https:" + href
        target = parse_qs(urlparse(href).query).get("uddg")
        url = unquote(target[0]) if target else href
        body = unescape(tag.sub("", snippets[index])) if index < len(snippets) else ""
        results.append({"title": unescape(tag.sub("", title)).strip(), "href": url, "body": body.strip()})
    return results


def _relevant(results: list[dict], query: str) -> list[dict]:
    """Drop pages that do not mention what was asked (some engines return unrelated pages to servers in data centres)."""
    from .keyword import query_terms

    terms = query_terms(query)
    if not terms:
        return results
    needed = (len(terms) + 1) // 2
    scored = []
    for item in results:
        text = f"{item['title']} {item['snippet']} {item['url']}".lower()
        hits = sum(1 for term in terms if term in text)
        if hits >= needed:
            scored.append((hits, item))
    scored.sort(key=lambda pair: -pair[0])  # stable: equal matches keep the engine's order
    return [item for _, item in scored]


def search_web(query: str, max_results: int = MAX_RESULTS) -> list[dict]:
    """Return up to `max_results` results as `{"title", "url", "snippet"}` (may be empty)."""
    query = " ".join(query.split())[:300]
    if not query:
        return []
    try:
        from ddgs import DDGS  # imported here so the app still starts if it isn't installed
    except ImportError as error:
        raise AIServiceError(
            "Free web search needs the 'ddgs' package. Run: pip install -r requirements.txt",
            detail=repr(error),
        ) from error

    results, last_error = [], None
    for backend in _BACKENDS:  # one engine being blocked, empty or returning junk should not end the search
        try:
            if backend == "tavily":
                if not config.get_tavily_key():
                    continue  # optional: only used when a key is set
                raw = _tavily(query, max_results)
            elif backend == "duckduckgo-html":
                raw = _duckduckgo_html(query, max_results)
            else:  # "duckduckgo-worldwide" = the same engine without a country preference
                raw = DDGS(timeout=config.WEB_SEARCH_TIMEOUT).text(
                    query,
                    max_results=max_results,
                    backend=backend.replace("-worldwide", ""),
                    region="wt-wt" if backend.endswith("-worldwide") else config.WEB_SEARCH_REGION,
                )
        except Exception as error:  # noqa: BLE001 - network blocks, rate limits, parser changes
            last_error = error
            log.warning("Web search backend %s failed: %s", backend, error)
            continue
        results = _relevant(_clean_results(raw), query)
        log.info("Web search backend %s: %d raw, %d usable result(s)", backend, len(raw or []), len(results))
        if results:
            break
    if not results and last_error is not None:
        raise AIServiceError(
            "Web search could not be reached right now. Check your internet connection or try again in a moment.",
            detail=f"{type(last_error).__name__}: {last_error}",
        ) from last_error
    log.info("Free web search returned %d result(s)", len(results))
    return results


# --- Reading the full text of result pages --------------------------------------------
_MAX_BYTES = 1_000_000      # never download more than ~1 MB of a page
_MAX_REDIRECTS = 3
_SKIP_TAGS = {"script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg", "iframe"}
_BLOCK_TAGS = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section", "article"}


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP_TAGS:
            self._skip += 1
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in _SKIP_TAGS and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def extract_text(html: str) -> str:
    """Readable text of an HTML page (no scripts, menus or footers), whitespace tidied."""
    parser = _TextExtractor()
    try:
        parser.feed(html)
        parser.close()
    except Exception:  # noqa: BLE001 - badly broken HTML: keep what was parsed
        pass
    lines = (" ".join(line.split()) for line in "".join(parser.parts).splitlines())
    return "\n".join(line for line in lines if len(line) > 1)


def _is_public_url(url: str) -> bool:
    """Only http(s) pages on the public internet. Blocks localhost, home-network and cloud-metadata
    addresses so a search result can never make the app read something private."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(parsed.hostname, parsed.port or 443)}
    except OSError:
        return False
    for address in addresses:
        ip = ipaddress.ip_address(address.split("%")[0])
        if not ip.is_global:
            return False
    return bool(addresses)


def fetch_page_text(url: str, client: httpx.Client | None = None) -> str | None:
    """Download one page and return its text, or None if it can't be read safely."""
    own_client = client is None
    client = client or httpx.Client(
        timeout=config.WEB_SEARCH_TIMEOUT,
        follow_redirects=False,  # redirects are followed by hand so every hop is checked
        headers={"User-Agent": "Mozilla/5.0 (compatible; DocuMind/1.0)", "Accept": "text/html,text/plain"},
    )
    try:
        current = url
        for _ in range(_MAX_REDIRECTS + 1):
            if not _is_public_url(current):
                log.info("Skipped a non-public or invalid URL")
                return None
            with client.stream("GET", current) as response:
                if response.is_redirect:
                    location = response.headers.get("location")
                    if not location:
                        return None
                    current = urljoin(current, location)
                    continue
                if response.status_code != 200:
                    return None
                kind = response.headers.get("content-type", "").lower()
                if "html" not in kind and "text/plain" not in kind:
                    return None
                body = b""
                for chunk in response.iter_bytes():
                    body += chunk
                    if len(body) >= _MAX_BYTES:
                        break
                html = body.decode(response.encoding or "utf-8", errors="replace")
                text = extract_text(html) if "html" in kind else html
                return text[: config.WEB_PAGE_CHARS] or None
        return None  # too many redirects
    except Exception as error:  # noqa: BLE001 - one bad page must not break the answer
        log.info("Could not read a result page: %s", type(error).__name__)
        return None
    finally:
        if own_client:
            client.close()


def add_page_text(results: list[dict], pages: int | None = None) -> list[dict]:
    """Open the top `pages` results (in parallel) and add their text as `result["text"]`."""
    pages = config.WEB_FETCH_PAGES if pages is None else pages
    top = results[: max(0, pages)]
    if not top:
        return results
    with ThreadPoolExecutor(max_workers=len(top)) as pool:
        texts = list(pool.map(lambda r: fetch_page_text(r["url"]), top))
    for result, text in zip(top, texts):
        if text:
            result["text"] = text
    log.info("Read the full text of %d of %d result page(s)", sum(1 for t in texts if t), len(top))
    return results
