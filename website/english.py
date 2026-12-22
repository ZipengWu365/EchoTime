"""Select the English edition for Pages, leaving the bilingual offline package intact."""
from html import escape
import json
from pathlib import Path
import re

from echotime.seo import SITE_URL as BASE

ARTICLE_MOVES = {
    'articles/time-series-similarity-guide.zh-CN.html': 'articles/time-series-similarity-guide.en.html',
}


def reading_pages(site, routes):
    """Keep a single entry per guide in navigation, search, metadata and downloads."""
    manifest = site/'manifest/knowledge_sources.json'
    data = json.loads(manifest.read_text())
    entries = []
    for article in data['articles']:
        path = article['path']
        if not re.fullmatch(r'articles/[\w.-]+\.html', path):
            raise ValueError(f'Invalid article path {path!r}')
        if article['language'].lower().split('-')[0] != 'en':
            routes.discard(BASE + path)
            data['sources'].pop(article['source'])
            (site/path).unlink()
            continue
        article['description'] = article['description'].removesuffix(' 中文版')
        entries.append(article)
    data['articles'] = entries
    manifest.write_text(json.dumps(data, indent=2) + '\n')
    catalog = {'articles': [{k: v for k, v in a.items() if k != 'source'} for a in entries]}
    (site/'articles/catalog.json').write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + '\n')

    for file in [*site.glob('articles/*.html'), *site.glob('references/*.html')]:
        text = file.read_text().replace(' in English and Chinese.', '.')
        text = text.replace('lang="en">English</a>', 'lang="en">Method selection</a>')
        text = re.sub(r'<a [^>]*lang="zh-CN"[^>]*>中文</a>\n?', '', text)
        text = re.sub(r' <a [^>]*>中文版</a>', '', text)
        if file == site/'articles/index.html':
            # The first list is the automatic article catalog.
            rows = ''.join(f'<li><a href="{escape(Path(a["path"]).name)}">{escape(a["title"])}</a></li>\n'
                           for a in entries)
            text, count = re.subn(r'<ul>\s*<li><a href="[^"]+\.html">.*?</ul>',
                                  lambda m: '<ul>\n' + rows + '</ul>', text, count=1, flags=re.S)
            if not count:
                raise ValueError('Missing reading list')
        file.write_text(text)
    guide = site/'guide/index.html'
    guide.write_text(re.sub(r"Read it in <a href='([^']+\.en\.html)'>English</a>\s+or <a [^>]+>中文</a>,",
                            r"Read the <a href='\1'>method selection guide</a>,", guide.read_text()))

    for old, new in ARTICLE_MOVES.items():
        if BASE + new not in routes or (site/old).exists():
            raise ValueError(f'Invalid article redirect {old} -> {new}')
        target = escape(Path(new).name)
        (site/old).write_text(f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>Time-series similarity guide | EchoTime</title><meta name="robots" content="noindex, follow">
<link rel="canonical" href="{BASE}{new}"><meta http-equiv="refresh" content="0; url={target}">
</head><body><p><a href="{target}">Read the time-series similarity guide</a>.</p></body></html>\n''')


def method_pages(site):
    """Retain all calculations, English explanations, media, search terms and controls."""
    folder = site/'assets/method-animations'
    catalog = json.loads((folder/'catalog.json').read_text())
    gallery = site/'guide/methods.html'
    text = gallery.read_text()
    # The packaged gallery has a separately marked translation and bilingual labels.
    text = re.sub(r"<div data-animation-lang='zh'[^>]*>.*?</div>|<p lang='zh-CN'>.*?</p>", '', text, flags=re.S)
    text = re.sub(r"<div class='animation-language-controls'.*?</div>", '', text, flags=re.S)
    text = re.sub(r"  root\.querySelector\('\.animation-language-controls'\).*?(?=  const search =)", '', text, flags=re.S)
    text = re.sub(r"^\.method-animations\[data-enhanced\]\[data-language=.*\n", '', text, flags=re.M)
    text = text.replace('Both languages and the static images are available; use “Open GIF”',
                        'Static images are available. Use “Open GIF”')
    text = text.replace('spectrum, 频谱', 'spectrum')
    text = re.sub(r' / (?:EchoTime )?[\u3400-\u9fff；，。]+', '', text)
    markdown = {f: f.read_text() for f in (site/'method-animations').glob('*.md')}
    for method in catalog['methods']:
        zh = method.pop('intro_zh')
        text = text.replace(' ' + escape(zh.lower(), quote=True) + "'", "'")
        path = site/'method-animations'/(method['family'] + '.md')
        body = markdown[path].replace(zh + '\n\n', '')
        for step in method.pop('steps_zh'):
            body = body.replace('   ' + step + '\n', '')
        for note in method.pop('caveats_zh'):
            body = body.replace(' ' + note, '')
        markdown[path] = body
        trace = folder/'traces'/(method['id'] + '.json')
        values = json.loads(trace.read_text())
        trace.write_text(json.dumps({k: v for k, v in values.items() if not k.endswith('_zh')},
                                    separators=(',', ':')) + '\n')
    gallery.write_text(text)
    (folder/'catalog.json').write_text(json.dumps(catalog, separators=(',', ':')) + '\n')
    for path, body in markdown.items():
        body = body.replace('English/Chinese text', 'English descriptions')
        body = re.sub(r'^覆盖现有 .*\n|^\*\*中文阅读提示：.*\n', '', body, flags=re.M)
        body = re.sub(r' / (?:EchoTime )?[\u3400-\u9fff]+(?: EchoTime [\u3400-\u9fff]+)?', '', body)
        path.write_text(body.replace('../../src/echotime/data/method_animations/', '../assets/method-animations/'))
