"""Keep the shipped Pages bundle and all Markdown articles at their original URLs."""
from html import escape, unescape
import json
from pathlib import Path
import re
import shutil
from xml.etree import ElementTree as ET

from english import ARTICLE_MOVES, method_pages, reading_pages
from echotime import write_pages_bundle
from echotime.seo import SITE_URL as BASE

ROOT = Path(__file__).resolve().parent


def article_list(site):
    entries = json.loads((site/'articles/catalog.json').read_text())['articles']
    rows = []
    for entry in entries:
        href = entry['path']
        if not re.fullmatch(r'articles/[\w.-]+\.html', href) or not (site/href).is_file():
            raise ValueError(f'Invalid article path {href!r}')
        rows.append(f'<li><a lang="{escape(entry["language"])}" href="{escape(href)}">'
                    f'{escape(entry["title"])}</a></li>')
    return ''.join(rows)


def export_original(site, public):
    write_pages_bundle(site)
    routes = {n.text for n in ET.parse(site/'sitemap.xml').iterfind('.//{*}loc')}
    reading_pages(site, routes)
    # Preserve raw downloads without copying unlisted drafts into the site.
    docs = ROOT.parent/'docs'
    articles = json.loads((site/'articles/catalog.json').read_text())['articles']
    published = {Path(a['path']).with_suffix('.md') for a in articles}
    published.add(Path('articles/README.md'))
    for src in docs.rglob('*.md'):
        relative = src.relative_to(docs)
        if relative.parts[0] == 'articles' and relative not in published:
            continue
        if src.is_symlink() or any(part.startswith(('.', '_', 'internal', 'draft')) for part in relative.parts):
            continue
        if '.draft.' in src.name:
            continue
        dst = site/relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    for md in (site/'articles').glob('*.md'):
        md.write_text(re.sub(r' \[中文版\]\([^)]+\)', '', md.read_text()))
    for old, new in ARTICLE_MOVES.items():
        shutil.copyfile((site/new).with_suffix('.md'), (site/old).with_suffix('.md'))
    method_pages(site)
    manifest = site/'manifest/demo_manifest.json'
    info = json.loads(manifest.read_text())
    info['public_demo_url_hint'] = BASE + 'playground.html'
    manifest.write_text(json.dumps(info, indent=2)+'\n')
    # Keep the original entry points usable while an index still serves 0.17.1.
    wheel = 'https://github.com/ZipengWu365/EchoTime/releases/download/v0.18.0/echotime-0.18.0-py3-none-any.whl'
    for page in ('404.html', 'start-here.html', 'index.html', 'guide/getting-started.html', 'guide/index.html'):
        file = site/page
        text = file.read_text().replace('View local demo surface', 'Run the local demo')
        text = text.replace('pip install echotime', 'pip install ' + wheel)
        text = text.replace('pip install -c constraints/mixed-scientific-stack.txt echotime',
                            'pip install -c constraints/mixed-scientific-stack.txt ' + wheel)
        if public and page == '404.html':
            text = text.replace('<head>', f'<head><base href="{BASE}">', 1)
        file.write_text(text)
    original = {n.text for n in ET.parse(ROOT/'data/old-map.xml').iterfind('.//{*}loc')}
    legacy = 'https://zipengwu.me/EchoTime/'
    if not all(url.startswith(legacy) for url in original):
        raise ValueError('Unexpected historical sitemap URL')
    original = {BASE + url.removeprefix(legacy) for url in original}
    missing = original - routes - {BASE + old for old in ARTICLE_MOVES}
    if missing:
        raise ValueError(f'Missing original URLs {missing}')
    home = (site/'index.html').read_text()
    home = home.replace("<footer class='shell footer'>", "<footer class='shell footer' id='maintainers'>")
    home = home.replace('<meta name="robots" content="index, follow, max-image-preview:large">',
                        '<meta name="robots" content="noindex, follow">')
    home = home.replace("href='guide/index.html'>Docs", "href='index.html'>New homepage</a><a href='guide/index.html'>Docs", 1)
    (site/'classic.html').write_text(home)
    search = [('Original homepage', 'Library', 'classic.html', 'maintainers')]
    for url in sorted(routes - {BASE}):
        if not url.startswith(BASE):
            raise ValueError(f'Unexpected project URL {url}')
        path = url[len(BASE):] + ('index.html' if url.endswith('/') else '')
        text = (site/path).read_text()
        title = re.search(r'<h1\b[^>]*>(.*?)</h1>', text, re.S)
        label = unescape(re.sub('<.*?>', '', title[1])).strip()
        if path.startswith('reports/'):
            label = re.search(r'<title>(.*?)</title>', text, re.S)[1].split(' | ')[0]
        search.append((label, 'Library', path, path.replace('/', ' ')))
    return routes, search
