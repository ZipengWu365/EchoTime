"""Audit an EchoTime production build under the TimeInfra project path.

Run python website/tests/seo.py /path/to/public/site. No network or package
installation is needed. The deployment target here is independent of the builder.
"""
import argparse
from collections import defaultdict
from html import unescape
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from urllib.parse import urljoin
from xml.etree import ElementTree as ET

BASE = "https://timeinfra.tech/echotime/"
MOVED = "articles/time-series-similarity-guide.zh-CN.html"
ALIASES = {"404.html": None, "classic.html": BASE, MOVED: BASE + MOVED.replace(".zh-CN.", ".en.")}
STALE = re.compile(
    r"//(?:(?:www\.)?zipengwu\.me|zipengwu365\.github\.io)/echotime\b|"
    r"//echotime\.timeinfra\.tech\b|//timeinfra\.tech/(?-i:EchoTime)\b",
    re.IGNORECASE,
)


class Page(HTMLParser):
    """Separate the HTML head from inline SVG titles and embedded scripts."""

    def __init__(self, text):
        super().__init__()
        self.fields = defaultdict(list)
        self.reading = None
        self.in_head = False
        self.links = []
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "head":
            self.in_head = True
        if tag == "a" and a.get("href"):
            self.links.append(a["href"])
        if tag == "html":
            self.fields["lang"].append(a.get("lang"))
        if tag == "h1" or (self.in_head and tag == "title"):
            self.reading = tag
            self.fields[tag].append("")
        if tag == "script" and a.get("type") == "application/ld+json":
            self.reading = "script"
            self.fields["script"].append("")
        if self.in_head and tag == "meta":
            key = a.get("name") or a.get("property") or a.get("http-equiv")
            if key:
                self.fields[key.lower()].append(a.get("content"))
        if self.in_head and tag == "link":
            for rel in a.get("rel", "").lower().split():
                self.fields[rel].append(a.get("href"))

    def handle_data(self, text):
        if self.reading:
            self.fields[self.reading][-1] += text

    def handle_endtag(self, tag):
        if tag == "head":
            self.in_head = False
        if tag == self.reading:
            self.reading = None

    def one(self, name):
        values = self.fields.get(name, [])
        assert len(values) == 1 and values[0] and values[0].strip(), (name, values)
        return values[0].strip()


def check_schema(page, url, urls):
    graph = json.loads(page.one("script"))
    assert graph["@context"] == "https://schema.org"
    nodes = defaultdict(list)
    for node in graph["@graph"]:
        nodes[node["@type"]].append(node)
    site, = nodes["WebSite"]
    doc, = nodes["WebPage"]
    assert site["url"] == BASE and doc["url"] == url
    assert doc["isPartOf"]["@id"] == site["@id"]
    assert doc["name"] == page.one("title") and doc["description"] == page.one("description")
    if url == BASE or "about" in doc:
        software, = nodes["SoftwareSourceCode"]
        assert software["url"] == BASE and software["name"] == "EchoTime"
        assert software["codeRepository"] == "https://github.com/ZipengWu365/EchoTime"
        assert doc["about"]["@id"] == software["@id"]
    if "breadcrumb" in doc:
        crumbs, = nodes["BreadcrumbList"]
        assert doc["breadcrumb"]["@id"] == crumbs["@id"]
        items = crumbs["itemListElement"]
        assert items[0]["item"] == BASE and items[-1]["item"] == url
        for i, item in enumerate(items, 1):
            assert item["position"] == i and item["item"] in urls and item["name"]


def check_page(page, url, urls, root):
    assert page.one("lang").lower().split("-")[0] == "en"
    page.one("h1")
    page.one("viewport")
    assert page.one("canonical") == page.one("og:url") == url
    assert page.one("title") == page.one("og:title") == page.one("twitter:title")
    assert page.one("description") == page.one("og:description") == page.one("twitter:description")
    assert page.one("og:site_name") == "EchoTime"
    assert page.one("twitter:card") == "summary_large_image"
    assert urljoin(url, page.one("sitemap")) == BASE + "sitemap.xml"
    assert urljoin(url, page.one("manifest")) == BASE + "site.webmanifest"
    image = page.one("og:image")
    page.one("og:image:alt")
    assert image == page.one("twitter:image") == BASE + "social/echotime_title_card.png"
    assert (root / image[len(BASE):]).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    check_schema(page, url, urls)


def audit(root):
    sitemap = ET.parse(root / "sitemap.xml").getroot()
    assert sitemap.tag == "{http://www.sitemaps.org/schemas/sitemap/0.9}urlset"
    listed = [loc.text for loc in sitemap.findall("{*}url/{*}loc")]
    urls = set(listed)
    files = {p.relative_to(root).as_posix(): p for p in root.rglob("*.html")}
    assert ALIASES.keys() <= files.keys()
    canonical = {k: BASE + k.removesuffix("index.html") for k in files if k not in ALIASES}
    assert len(listed) == len(urls) == len(canonical) >= 45
    assert urls == set(canonical.values()), urls ^ set(canonical.values())
    manifest = json.loads((root / "site.webmanifest").read_text(encoding="utf-8"))
    for key in ("start_url", "scope", "id"):
        assert manifest[key] and urljoin(BASE + "site.webmanifest", manifest[key]) == BASE, key

    for path in root.rglob("*"):
        if path.suffix.lower() in (".html", ".xml", ".js", ".md", ".json", ".cff", ".webmanifest", ".txt"):
            text = unescape(path.read_text(encoding="utf-8")).replace("\\/", "/")
            match = STALE.search(text)
            assert not match, (path.relative_to(root), match.group())

    seen = {"title": set(), "description": set()}
    incoming = set()
    for key, path in files.items():
        page = Page(path.read_text(encoding="utf-8"))
        try:
            robots = {v.strip() for v in page.one("robots").lower().split(",")}
            if key in ALIASES:
                assert "noindex" in robots and "index" not in robots
                if ALIASES[key]:
                    assert page.one("canonical") == ALIASES[key] and ALIASES[key] in urls
                else:
                    assert "canonical" not in page.fields
                if key == MOVED:
                    assert page.one("refresh") == "0; url=" + Path(ALIASES[key]).name
                continue
            assert {"index", "follow"} <= robots and not robots.intersection({"noindex", "nofollow", "none"})
            url = canonical[key]
            check_page(page, url, urls, root)
            for field, values in seen.items():
                value = page.one(field)
                assert value not in values, ("duplicate", field, value)
                values.add(value)
            for link in page.links:
                dest = urljoin(url, link).split("#")[0].split("?")[0]
                if dest.endswith("/index.html"):
                    dest = dest.removesuffix("index.html")
                if dest != url:
                    incoming.add(dest)
        except (AssertionError, KeyError, ValueError) as exc:
            raise AssertionError(f"{key} {exc}") from exc
    assert not urls - incoming, ("pages without inbound links", sorted(urls - incoming))
    print(f"SEO passed for {len(urls)} indexed pages and {len(ALIASES)} excluded routes at {BASE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    audit(parser.parse_args().site)
