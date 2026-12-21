import html
import re
import urllib.parse
import urllib.request
import urllib.error
from html.parser import HTMLParser

import trafilatura

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
)


class WebFetchError(Exception):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


class SearchResultsParser(HTMLParser):
    """Extract DuckDuckGo result titles and links. Snippets are optional."""
    def __init__(self):
        super().__init__()
        self.results = []
        self.current = None
        self.capture = None
        self.buffer = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = attrs.get("class", "").split()
        if tag == "a" and "result__a" in classes:
            self.current = {
                "title": "", "url": unwrap_url(attrs.get("href", "")), "snippet": ""
            }
            self.capture = "title"
            self.buffer = []
        elif self.current is not None and "result__snippet" in classes:
            self.capture = "snippet"
            self.buffer = []

    def handle_data(self, data):
        if self.current is not None and self.capture:
            self.buffer.append(data)

    def handle_endtag(self, tag):
        if self.current is None:
            return
        if tag == "a" and self.capture == "title":
            self.current["title"] = clean_text(" ".join(self.buffer))
            self.capture = None
            self.buffer = []
            if self.current["title"] and self.current["url"]:
                self.results.append(self.current)
                self.current = None
        elif self.capture == "snippet" and tag in ("a", "div", "td"):
            self.current["snippet"] = clean_text(" ".join(self.buffer))
            self.capture = None
            self.buffer = []


class VisibleTextParser(HTMLParser):
    """Small standard-library fallback for pages Trafilatura cannot parse."""
    SKIP_TAGS = {"script", "style", "noscript", "svg", "form", "nav", "footer", "header"}
    BLOCK_TAGS = {"p", "div", "article", "section", "main", "li", "h1", "h2", "h3", "br"}

    def __init__(self):
        super().__init__()
        self.skip_depth = 0
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP_TAGS:
            self.skip_depth += 1
        elif not self.skip_depth and tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP_TAGS and self.skip_depth:
            self.skip_depth -= 1
        elif not self.skip_depth and tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip_depth:
            value = clean_text(data)
            if value:
                self.parts.append(value)


def clean_text(value):
    return re.sub(r"\s+", " ", html.unescape(value or "")).strip()


def unwrap_url(url):
    if not url:
        return ""
    parsed = urllib.parse.urlparse(url)
    if parsed.netloc.endswith("duckduckgo.com"):
        target = urllib.parse.parse_qs(parsed.query).get("uddg", [""])[0]
        if target:
            url = target
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return ""
    return url


def search_web(query, max_results=4):
    url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": query})
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "text/html"}
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            page = response.read(1_500_000).decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        raise WebFetchError(f"Search service returned HTTP {exc.code}.") from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise WebFetchError("Search request timed out.") from exc
        raise WebFetchError(f"Could not connect to search service: {exc.reason}") from exc

    parser = SearchResultsParser()
    parser.feed(page)

    unique = []
    seen = set()
    for item in parser.results:
        if item["url"] and item["url"] not in seen:
            seen.add(item["url"])
            unique.append(item)
        if len(unique) >= max(1, min(max_results, 6)):
            break
    return unique


def extract_webpage(url, max_chars=1200):
    """Download a public page and extract text, with explicit failure reasons."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise WebFetchError("The result URL is not a valid public HTTP(S) link.")

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "en-US,en;q=0.8"
        }
    )
    try:
        with urllib.request.urlopen(request, timeout=12) as response:
            content_type = response.headers.get("Content-Type", "").lower()
            if content_type and not any(kind in content_type for kind in ("text/html", "application/xhtml")):
                raise WebFetchError(f"Not an HTML page (content type: {content_type}).")
            raw_html = response.read(1_500_000).decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 429):
            raise WebFetchError(f"Website blocked or rate-limited the request (HTTP {exc.code}).") from exc
        raise WebFetchError(f"Website returned HTTP {exc.code}.") from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError,)):
            raise WebFetchError("The page request timed out.") from exc
        raise WebFetchError(f"Could not connect: {exc.reason}") from exc
    except TimeoutError as exc:
        raise WebFetchError("The page request timed out.") from exc

    if not raw_html.strip():
        raise WebFetchError("The website returned an empty page.")

    extracted = trafilatura.extract(
        raw_html,
        output_format="txt",
        include_comments=False,
        include_tables=True,
        include_links=False,
        favor_precision=True
    )
    if not extracted or len(clean_text(extracted)) < 100:
        extracted = trafilatura.extract(
            raw_html,
            output_format="txt",
            include_comments=False,
            include_tables=True,
            include_links=False,
            favor_recall=True
        )

    if not extracted or len(clean_text(extracted)) < 100:
        parser = VisibleTextParser()
        parser.feed(raw_html)
        extracted = "\n".join(parser.parts)

    text = clean_text(extracted)
    if len(text) < 100:
        raise WebFetchError(
            "Downloaded HTML, but no readable article text was found "
            "(possibly JavaScript-rendered or bot-protected)."
        )

    metadata = trafilatura.extract_metadata(raw_html)
    title = metadata.title if metadata and metadata.title else ""
    if not title:
        match = re.search(r"<title[^>]*>(.*?)</title>", raw_html, re.I | re.S)
        title = clean_text(match.group(1)) if match else ""
    return {"title": title, "text": text[:max_chars]}


def format_search_context(results):
    return "\n\n".join(
        f"[{i}] {item['title']}\nURL: {item['url']}\nSnippet: {item['snippet']}"
        for i, item in enumerate(results, 1)
    )
