"""Validate publication routes, search, legacy assets, static links and fragments."""
from collections import defaultdict
from html import unescape
from html.parser import HTMLParser
import json
import hashlib
from pathlib import Path
import re
import sys
from urllib.parse import urljoin, urlsplit, unquote
from xml.etree import ElementTree as ET

root = Path(__file__).resolve().parents[1]
site = Path(sys.argv[1]) if len(sys.argv) > 1 else root/'site'
base = 'https://timeinfra.tech/echotime/'
ids = defaultdict(set)
links, issues = [], []
external = set()
modern = {f.name for f in (root/'content').glob('*.html')} - {'lab.html'}


def locations(path):
    return [e.text for e in ET.parse(path).iterfind('.//{*}loc')]


def filename(url):
    p = unquote(urlsplit(url).path.removeprefix('/echotime/'))
    return p + ('index.html' if not p or p.endswith('/') else '')


class Page(HTMLParser):
    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if 'id' in attrs:
            key = attrs['id']
            if key in ids[name] and name in modern:
                issues.append((name, 'duplicate', key))
            ids[name].add(key)
        for field in ['src', 'srcset', 'href']:
            value = attrs.get(field)
            if not value or value.startswith(('mailto:', 'data:')):
                continue
            url = urljoin(base+name, value)
            if url.startswith(base):
                links.append((name, url))
            elif name in modern:
                if not url.startswith('https://') or tag != 'a':
                    issues.append((name, 'external resource', value))
                else:
                    external.add(url)


files = list(site.rglob('*'))
assert not any(f.is_symlink() or f.suffix in ('.log','.tar','.gz','.patch','.whl','.py','.env') for f in files)
assert not (site/'CNAME').exists()
# Keep the PyPI installation path visible, including when the legacy bundle is rebuilt.
for filename_to_check in ('index.html', 'installation.html', 'releases.html'):
    html = (site/filename_to_check).read_text()
    assert 'pip install echotime' in html, filename_to_check
    assert 'pip install https://github.com/' not in html, filename_to_check
assert 'pip install --upgrade echotime' in (site/'installation.html').read_text()
legacy = 'https://zipengwu.me/EchoTime/'
original = locations(root/'data/old-map.xml')
assert all(url.startswith(legacy) for url in original)
old = {base + url.removeprefix(legacy) for url in original}
urls = locations(site/'sitemap.xml')
moved = 'articles/time-series-similarity-guide.zh-CN.html'
destination = 'articles/time-series-similarity-guide.en.html'
assert len(old) == 31 and old - set(urls) == {base + moved}
assert (site/moved).with_suffix('.md').read_bytes() == (site/destination).with_suffix('.md').read_bytes()
catalog = json.loads((site/'articles/catalog.json').read_text())['articles']
assert catalog and all(a['language'].lower().split('-')[0] == 'en' for a in catalog)
assert all(base + a['path'] in urls for a in catalog)
for item in files:
    if item.suffix in ('.html', '.js', '.md', '.json', '.xml'):
        text = item.read_text()
        if item.suffix == '.json':
            text = str(json.loads(text))
        if item.suffix == '.html':
            text = unescape(text)
        assert not re.search(r'[\u3400-\u9fff]|\.zh-CN\.html', text), item
assert len(urls) == len(set(urls))
assert all(u.startswith(base) and (site/filename(u)).is_file() for u in urls)
assert {filename(u) for u in urls} == {f.relative_to(site).as_posix() for f in site.rglob('*.html')} - {'classic.html','404.html',moved}
for f in site.rglob('*.html'):
    name = f.relative_to(site).as_posix()
    source = f.read_text()
    Page().feed(source)
    if name in modern:
        assert source.count('<h1>') == 1 and 'name="description"' in source
        assert 'class="mast"' in source and '{{revision}}' not in source
        assert ('noindex' in source) == (site.resolve() == (root/'site').resolve())
        if 'noindex' not in source:
            references = re.findall(r'(?:href|src)="(assets/[^"?]+\.(?:css|js))(\?[^"]*)?"', source)
            assert references, name
            for path, query in references:
                digest = hashlib.sha256((site / path).read_bytes()).hexdigest()[:12]
                assert query == '?v=' + digest, (name, path, query)
        assert not re.search(r'(/rds/|/Users/|/Volumes/|https?://localhost|https?://127\.0\.0\.1)', source, re.I), name
    if name == moved:
        assert 'noindex' in source and f'rel="canonical" href="{base}{destination}"' in source
        assert f'http-equiv="refresh" content="0; url={Path(destination).name}"' in source
    elif name in ('404.html', 'classic.html'):
        assert 'noindex' in source
    else:
        canonical = base + name.removesuffix('index.html')
        assert canonical in urls and f'rel="canonical" href="{canonical}"' in source, name
        assert 'property="og:image"' in source and 'application/ld+json' in source

assets = site/'assets'
methods = json.loads((assets/'method-animations/catalog.json').read_text())['methods']
assert len(methods) == 137
gallery = (site/'guide/methods.html').read_text()
assert gallery.count("data-animation-lang='en'") == len(methods)
assert 'data-set-language' not in gallery and 'animation-language-controls' not in gallery
for m in methods:
    ids['atlas.html'].add('method-'+m['id'])
    assert 'animation-'+m['id'] in ids['guide/methods.html']
    for ext in ['png','gif']:
        assert (assets/'method-animations/media'/(m['id']+'.'+ext)).stat().st_size > 200
    if m['definition']=='echotime' and m['family']!='native':
        assert 'export-'+m['echotime_api'] in ids['api.html']
states = json.loads((assets/'similarity-lab/states.json').read_text())['data']['states']
ids['examples.html'].update(states)
assert sum(map(len, states.values())) == 147
exports = json.loads((root/'data/api.json').read_text())['exports']
assert all('export-'+key in ids['api.html'] for key in exports)
assert {'SearchIndex','compare_series','PreparedCollection'} <= exports.keys()
assert {'hero-canvas','maintainers'} <= ids['classic.html']
assert 'case-select' in ids['playground.html']
search = json.loads((assets/'search.js').read_text().split(' = ',1)[1].strip()[:-1])
for _, _, uri, _ in search:
    links.append(('search',urljoin(base,uri)))
assert {filename(u) for u in urls} <= {urlsplit(row[2]).path for row in search}
for name, url in links:
    target = filename(url)
    fragment = unquote(urlsplit(url).fragment)
    if not (site/target).is_file():
        issues.append((name,'missing',target))
    elif fragment and fragment not in ids[target]:
        issues.append((name,'anchor',target,fragment))
assert not issues, (len(issues), issues[:12])
print(f'{len(urls)} indexed pages, {len(old)} original routes, {len(exports)} exports, '
      f'{len(methods)} animations, {len(search)} search targets, {len(links)} local links and resources.')
