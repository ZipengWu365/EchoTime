"""Build the old project site's redirects after publishing the TimeInfra site."""
from __future__ import annotations

import argparse
import hashlib
from html import escape
import json
from pathlib import Path
import re
import shutil
from xml.etree import ElementTree as ET

SITE = "https://timeinfra.tech/echotime/"
LEGACY = "https://zipengwu.me/EchoTime/"
# Resolve the historical alias here, avoiding a second redirect on TimeInfra.
ALIASES = {
    "articles/time-series-similarity-guide.zh-CN.html": "articles/time-series-similarity-guide.en.html",
}


def route(name: str) -> str:
    if not re.fullmatch(r"(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_.-]+\.html", name):
        raise ValueError(f"Unsafe HTML path {name!r}")
    return name.removesuffix("index.html") if Path(name).name == "index.html" else name


def redirect(name: str) -> str:
    # No URL parameters participate in the destination host or path. Keep the
    # browser's query and fragment for theme links, documentation and lab state.
    target = escape(SITE + route(name))
    return f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>EchoTime has moved to TimeInfra</title>
<link rel="canonical" href="{target}">
<script>location.replace("{target}" + location.search + location.hash);</script>
<meta http-equiv="refresh" content="0; url={target}">
</head><body><main><p>EchoTime has moved to TimeInfra.
<a href="{target}">Continue to this page</a>.</p></main></body></html>
"""


def build(source: Path, output: Path) -> None:
    source, output = source.resolve(), output.resolve()
    if not source.is_dir() or output.exists() or source in output.parents:
        raise ValueError("Supply the built site and a separate new output directory.")
    if (source / "CNAME").exists() or any(p.is_symlink() for p in source.rglob("*")):
        raise ValueError("Unexpected CNAME or symbolic link in build.")

    pages = {p.relative_to(source).as_posix() for p in source.rglob("*.html")}
    if not {"index.html", "404.html", "classic.html", *ALIASES, *ALIASES.values()} <= pages:
        raise ValueError("Incomplete EchoTime build.")
    sitemap = ET.parse(source / "sitemap.xml")
    locations = sitemap.findall(".//{*}loc")
    indexed = pages - {"404.html", "classic.html", *ALIASES}
    if len(locations) != len(indexed) or {el.text for el in locations} != {SITE + route(p) for p in indexed}:
        raise ValueError("The sitemap must cover the canonical TimeInfra pages exactly.")

    # Retain the custom 404 response and all directly linked static downloads.
    # In particular, do not redirect unknown routes to a successful homepage.
    shutil.copytree(source, output)
    for name in sorted(pages - {"404.html"}):
        (output / name).write_text(redirect(ALIASES.get(name, name)), encoding="utf-8")

    # During the migration the old sitemap helps crawlers revisit the original
    # addresses. Never list URLs from another origin in this sitemap.
    for el in locations:
        el.text = LEGACY + el.text.removeprefix(SITE)
    ET.register_namespace("", "http://www.sitemaps.org/schemas/sitemap/0.9")
    sitemap.write(output / "sitemap.xml", encoding="utf-8", xml_declaration=True)
    record = output / "publication-source.json"
    if record.is_file():
        data = json.loads(record.read_bytes())
        data["canonical_sitemap_sha256"] = hashlib.sha256((source / "sitemap.xml").read_bytes()).hexdigest()
        data["sitemap_sha256"] = hashlib.sha256((output / "sitemap.xml").read_bytes()).hexdigest()
        record.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(pages) - 1} redirects, {len(indexed)} legacy sitemap entries and the original 404.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.source, args.output)
