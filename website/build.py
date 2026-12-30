"""Build the complete EchoTime site, including the original documentation."""
from collections import Counter
from html import escape as esc
from pathlib import Path
import argparse
import csv
import hashlib
import json
import re
import shutil
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
from original import BASE, export_original, article_list
from explorer3d import (
    METHOD_FAMILIES,
    explorer_3d_data_json,
    explorer_3d_html,
)

REPO = ROOT.parent
DATA = ROOT / 'data'
PACKAGE = REPO/'src/echotime/data'
ANIMATIONS = PACKAGE/'method_animations'
STATES = PACKAGE/'similarity_lab/states.json'
PERF = REPO/'benchmarks/perf_2026-11.csv'
REFERENCES = PACKAGE/'knowledge/references'
CONTENT = ROOT / 'content'
GIT = 'https://github.com/ZipengWu365/EchoTime'
API = json.loads((DATA/'api.json').read_text())
PIN = API['revision']
ATLAS = json.loads((ANIMATIONS/'catalog.json').read_text())['methods']
FAMILIES = {'native':'Report components', 'lock-step':'Pointwise', 'sliding':'Shifts', 'elastic':'Elastic',
            'feature-based':'Features', 'model-based':'Models', 'kernel':'Kernels', 'embedding':'Embeddings'}
PAGES = {
 'index': ('EchoTime', 'Compare time series and datasets in Python with EchoTime. Explore shape, trend, rhythm and alignment in 3D, then reproduce the comparison in code.'),
 'getting-started': ('Getting started', 'Compare two signals in Python and interpret the components of the EchoTime report.'),
 'installation': ('Installation', 'Install EchoTime from PyPI with pip, upgrade an existing environment and check that the tutorial data and optional CPU kernels are available.'),
 'local_demo': ('Local demo', 'Run EchoTime locally to compare your own recordings, inspect a JSON summary and reproduce the comparison in Python.'),
 'industrial': ('Industrial diagnostics', 'Analyze real IBM AssetOpsBench sensor telemetry with EchoTime across hydraulic rigs, air compressors, 4 kHz motor vibration and commercial chillers.'),
 'guide': ('User guide', 'Prepare samples and channels, choose a representation and interpret a time series comparison.'),
 'metrics': ('Similarity metrics', 'Choose between absolute error, time warping, global shifts and spectral distances.'),
 'datasets': ('Dataset comparison', 'Compare profiles of multivariate time series and identify which temporal properties differ.'),
 'tutorials': ('Tutorials', 'Find analogs, follow local changes and pass a compact report to an analysis tool.'),
 'examples': ('Interactive examples', 'Compare eleven definitions on the same pair of signals. Change one property at a time and inspect the alignment.'),
 'atlas': ('Method atlas', 'Explore 137 visual explanations of similarity methods, their definitions and the limits of each comparison.'),
 'library': ('Articles and case studies', 'Read the method guides, inspect six worked examples and explore the original EchoTime playground.'),
 'api': ('API reference', 'Browse Python signatures and source links for the EchoTime 0.18.0 release.'),
 'performance': ('Performance', 'Select a batch interface, budget memory and interpret measured CPU timings for EchoTime.'),
 'research': ('Research and citation', 'Cite EchoTime, read the method papers and download the bibliography.'),
 'releases': ('Release notes', 'Check changes to installation, search and numerical results across EchoTime releases.'),
 'about': ('About EchoTime', 'Research motivation, related TimeInfra tools, maintenance and contributions.'),
}
SECTIONS = {'Start here':['getting-started','installation','local_demo'], 'Analysis':['industrial','guide','metrics','datasets','tutorials','examples','atlas','library'],
            'Reference':['api','performance','research','releases','about']}
MAIN = [('getting-started','Documentation'), ('examples','Examples'),('atlas','Methods'),('api','API'),('research','Research'),('library','Library')]
SEARCH = '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" aria-hidden="true"><circle cx="10" cy="10" r="7"/><path d="M15.5 15.5 21 21"/></svg>'
ARROW = '<span aria-hidden="true">→</span>'
UP = '<span aria-hidden="true">↗</span>'

def strip(text):
    import html
    return ' '.join(html.unescape(re.sub('<[^>]+>', ' ',text)).split())

def link(key, current, label=None):
    active = ' aria-current="page"' if key == current else ''
    return f'<a href="{key}.html"{active}>{label or PAGES[key][0]}</a>'

def sidebar(key):
    return ''.join(f'<div><strong>{title}</strong>' + ''.join(link(i,key) for i in group)+'</div>' for title,group in SECTIONS.items())

def header(key):
    nav = ''.join(link(i,key,n) for i,n in MAIN)
    return f'''
<a class="skip" href="#main">Skip to content</a>
<header class="mast"><div class="wrap mast-row">
<div class="brand-lockup">
<a class="ti-brand" href="https://timeinfra.tech/" aria-label="TimeInfra portal" title="Part of TimeInfra"><picture><source srcset="assets/Sphere-Live.svg" media="(prefers-reduced-motion:no-preference)"><img src="assets/Sphere.svg" alt="" width="30" height="30"></picture><span>TimeInfra</span></a>
<span class="brand-divider" aria-hidden="true">/</span>
<a class="brand" href="index.html" aria-label="EchoTime home"><img class="et-logo" src="assets/logo.png" alt="EchoTime" width="136" height="23"></a>
</div>
<nav aria-label="Main" class="mainlinks">{nav}</nav>
<div class="actions">
<button class="find" aria-label="Search site" aria-keyshortcuts="Meta+k Control+k" type="button" hidden>{SEARCH}<span>Search</span><kbd>⌘ K</kbd></button>
<a class="repo" href="{GIT}" aria-label="EchoTime on GitHub"><svg aria-hidden="true" viewBox="0 0 16 16" width="23" height="23" fill="currentColor"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82a7.65 7.65 0 0 1 4 0c1.53-1.04 2.2-.82 2.2-.82.44 1.10.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8Z"/></svg></a>
<button class="menu" type="button" aria-expanded="false" aria-controls="mobile" aria-label="Menu"><svg aria-hidden="true" width="23" height="23" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2"><path d="M2 7h20M2 16h20"/></svg></button>
</div></div>
<nav id="mobile" aria-label="All pages" class="wrap rail" hidden>{sidebar(key)}</nav>
</header>
<dialog id="finder" aria-label="Search EchoTime"><div class="query">{SEARCH}<input aria-label="Search EchoTime" placeholder="Find a method, guide or Python function" type="search" autocomplete="off"><button type="button" aria-label="Close search">×</button></div><div id="matches"></div></dialog>'''

def footer():
    return f'''<footer class="foot wrap">
<div><a href="https://timeinfra.tech/" class="parent"><img width="29" height="29" src="assets/Sphere.svg" alt="">TimeInfra</a>
<span>Maintained by <a href="https://zipengwu.me/">Zipeng Wu</a> and <a href="about.html#maintainers">Jiajun Chen</a></span></div>
<nav aria-label="Project"><a href="about.html">About</a><a href="research.html#citation">Cite EchoTime</a><a href="releases.html">Releases</a><a href="https://pypi.org/project/echotime/">PyPI {UP}</a><a href="{GIT}">GitHub {UP}</a><button type="button" class="motion" hidden>Pause motion</button></nav></footer>'''

def cover(text, key):
    if key == 'index':
        return '<main id="main" class="wrap home">'+text+'</main>'
    index = list(PAGES).index(key)
    next_key = list(PAGES)[(index+1) % len(PAGES)]
    big = key in ('examples','atlas')
    body = f'''<article class="prose"><div class="crumb"><a href="index.html">EchoTime</a> <span>/</span> {next(g for g,v in SECTIONS.items() if key in v)}</div><h1>{PAGES[key][0]}</h1>
{text}<div class="next"><a href="{next_key}.html">{PAGES[next_key][0]} {ARROW}</a></div></article>'''
    if big:
        return f'<main id="main" class="wrap wide {key}">{body}</main>'
    return f'<main id="main" class="wrap doc"><nav class="rail" aria-label="Documentation">{sidebar(key)}</nav>{body}</main>'

def html_page(key, text, base, public, urls):
    title, description = PAGES[key]
    titles = {
        'index': 'EchoTime · Explainable time series similarity in Python',
        'installation': 'Install EchoTime for Python',
        'industrial': 'Industrial sensor time series comparison · EchoTime',
        'guide': 'Time series comparison in Python · EchoTime user guide',
        'api': 'EchoTime Python API reference',
        'metrics': 'Choosing a time series similarity metric · EchoTime',
        'examples': 'Interactive time series distance examples · EchoTime',
        'atlas': 'Time series similarity method atlas · EchoTime',
        'datasets': 'Comparing time series datasets · EchoTime',
        'about': 'About EchoTime and TimeInfra',
    }
    title = titles.get(key, f'{title} · EchoTime')
    url = base + ('' if key=='index' else key+'.html')
    robots = 'index, follow, max-image-preview:large' if public else 'noindex,nofollow'
    scripts = {'index':['lab','explorer3d-data','hero-cube','signal-scene','explorer3d'], 'examples':['states','examples'], 'atlas':['catalog','atlas']}.get(key,[])
    scripts = ''.join(f'<script defer src="{urls[i + ".js"]}"></script>' for i in ['search','site']+scripts)
    styles = ['site.css']
    if key == 'index':
        styles.extend(['lab.css', 'home-echo.css', 'hero-instrument.css', 'explorer3d.css'])
    styles = ''.join(f'<link rel="stylesheet" href="{urls[name]}">' for name in styles)
    page = {'@type':'WebPage','@id':url+'#webpage','name':title,'url':url,
            'description':description,'inLanguage':'en',
            'isPartOf':{'@id':base+'#website'},'about':{'@id':base+'#software'}}
    graph = [page, {'@type':'WebSite','@id':base+'#website','url':base,'name':'EchoTime'},
             {'@type':'SoftwareSourceCode','@id':base+'#software','name':'EchoTime',
              'codeRepository':GIT,'programmingLanguage':'Python','version':'0.18.0',
              'author':{'@type':'Person','name':'Zipeng Wu'},'license':'https://opensource.org/license/mit','url':base}]
    if key != 'index':
        page['breadcrumb'] = {'@id':url+'#breadcrumbs'}
        graph.append({'@type':'BreadcrumbList','@id':url+'#breadcrumbs','itemListElement':[
            {'@type':'ListItem','position':1,'name':'EchoTime','item':base},
            {'@type':'ListItem','position':2,'name':PAGES[key][0],'item':url}]})
    schema = '<script type="application/ld+json">'+json.dumps({'@context':'https://schema.org','@graph':graph})+'</script>'
    return f'''<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(title)}</title><meta name="description" content="{esc(description)}">
<meta name="robots" content="{robots}"><meta name="theme-color" content="#ffffff">
<link rel="canonical" href="{url}"><meta property="og:url" content="{url}">
<meta property="og:type" content="website"><meta property="og:title" content="{esc(title)}">
<meta property="og:description" content="{esc(description)}">
<meta property="og:site_name" content="EchoTime">
<meta property="og:image" content="{base}social/echotime_title_card.png">
<meta property="og:image:alt" content="EchoTime: explainable time-series similarity">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:image:alt" content="EchoTime: explainable time-series similarity">
<meta name="twitter:title" content="{esc(title)}">
<meta name="twitter:description" content="{esc(description)}">
<meta name="twitter:image" content="{base}social/echotime_title_card.png">
<link rel="sitemap" type="application/xml" href="sitemap.xml">
<link rel="manifest" href="site.webmanifest">
<link rel="icon" href="assets/mark.svg" type="image/svg+xml">
{styles}{schema}{scripts}
</head><body>{header(key)}{cover(text,key)}{footer()}</body></html>'''

def api_table(search):
    parts = ['''<h2 id="exports">Public names</h2><p>The index follows <code>echotime.__all__</code> in the
    <a href="https://github.com/ZipengWu365/EchoTime/tree/'''+PIN+'''">documented revision</a>.
    Open a name to inspect its signature or follow the link to the definition. The list includes classes, constants and documentation helpers.</p>
    <label class="filter">Filter the API <input id="apifilter" type="search" placeholder="e.g. distance" autocomplete="off"></label>
    <p id="api-count" role="status"></p><div class="symbols">''']
    for name, data in API['exports'].items():
        ref = 'export-'+name
        path = data['source']
        search.append((name,'Python API','api.html#'+ref,path.split('#')[0]))
        parts.append(f'''<details id="{ref}"><summary><code>{name}</code></summary><pre><code>{esc(name+data['signature'] if data['signature'].startswith('(') else name+' = '+data['signature'])}</code></pre><a href="{GIT}/blob/{PIN}/src/echotime/{path}">View {path.split('#')[0]} {UP}</a></details>''')
    return ''.join(parts)+'</div>'

def perf_table():
    with (PERF).open() as fp:
        rows = [row for row in csv.DictReader(fp) if row['function'] in ('dtw','sbd') and row['frames']=='290']
    assert len(rows)==6
    return ''.join('<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>'.format(
            r['function'].upper(),f"{int(r['n_pairs']):,}",r['after_1thread_s'],r['after_nthreads_s']) for r in rows)

def bibliography():
    items = json.loads((REFERENCES/'time-series-similarity-literature.json').read_text())['references']
    return ''.join(f'''<li><a href="{esc(r["primary_url"])}">{esc(r["title"])}</a>
        <span>{esc(r["authors"][0])}{" et al." if len(r["authors"])>1 else ""} · {r['year']} · {esc(r["venue"])}</span></li>'''
        for r in sorted(items,key=lambda r:-int(r['year'])))

def method_list(search):
    result=[]
    for m in ATLAS:
        name=m['title']
        target='#method-'+m['id']
        search.append((name,'Method atlas','atlas.html'+target,m['id']+' '+FAMILIES[m['family']]))
        result.append(f'<a href="{target}">{esc(name)}</a>')
    return ''.join(result)

def family_cards():
    counts = Counter(m['family'] for m in ATLAS)
    cards = []
    for fam in METHOD_FAMILIES:
        n = counts.get(fam['key'], 0)
        cards.append(
            f'<a href="atlas.html?family={fam["key"]}" class="et-path-card">'
            '<div class="et-path-top">'
            f'<svg class="et-wave" viewBox="0 0 98 34" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{fam["svg"]}</svg>'
            f'<span class="et-path-right"><span class="et-count">{n}</span><span class="et-arrow" aria-hidden="true">↗</span></span></div>'
            f'<h3>{esc(fam["title"])}</h3>'
            f'<p>{esc(fam["desc"])}</p>'
            f'<small>{esc(fam["examples"])}</small>'
            '</a>'
        )
    return ''.join(cards)

def miniatures(text):
    raw = json.loads((STATES).read_text())
    data, pool = raw['data'],raw['arrays']
    a=pool[data['x']['$array']]
    for mode in ('gain','phase','warp'):
        s=data['states'][mode][16]
        b=pool[s['y']['$array']]
        low,high=min(a+b),max(a+b)
        point=lambda i,v:f"{i*5},{78-(v-low)*68/(high-low):.1f}"
        chart='<svg aria-hidden="true" viewBox="0 0 315 88" fill="none" stroke-linejoin="round">'
        if mode=='warp':
            for i,j in pool[s['methods']['dtw']['pairs']['$array']][::2]:
                chart+=f'<polyline stroke="#98aac8" points="{point(i,a[i])} {point(j,b[j])}"/>'
        for seq,color in ((b,'#d86a36'),(a,'#3164d4')):
            chart+='<polyline stroke="'+color+'" stroke-width="2.1" points="'+' '.join(point(i,v) for i,v in enumerate(seq))+'"/>'
        text=text.replace('<!--'+mode+'-->',chart+'</svg>')
    return text

def build(site, public_base):
    base = public_base or BASE
    if base != BASE or BASE != 'https://timeinfra.tech/echotime/':
        raise ValueError('Install this checkout before building. Expected https://timeinfra.tech/echotime/.')
    if site.exists() and (public_base or site.resolve() != (ROOT/'site').resolve()):
        raise ValueError('Choose a new output folder.')
    site.mkdir(exist_ok=True,parents=True)
    routes, search = export_original(site, bool(public_base))
    assets = site/'assets'
    shutil.copytree(ROOT/'assets',assets,dirs_exist_ok=True)
    for ext in ('bib','json'):
        shutil.copyfile(REFERENCES/('time-series-similarity-literature.'+ext),assets/('literature.'+ext))
    shutil.copyfile(PERF,assets/'perf.csv')
    shutil.copyfile(REPO/'CITATION.cff',assets/'CITATION.cff')
    shutil.copyfile(REPO/'LICENSE',assets/'LICENSE.txt')
    copy=json.loads((CONTENT/'atlas-copy.json').read_text())
    catalog=json.loads((assets/'method-animations/catalog.json').read_text())
    assert set(copy)=={m['id'] for m in ATLAS}
    for m in catalog['methods']:
        edit=copy[m['id']]
        assert set(edit)=={'steps_en','caveats_en'}
        assert len(edit['steps_en'])==4 and edit['caveats_en']
        m.update(edit)
        for key in ('intro_en','animation_steps_en','echotime_status'):
            m.pop(key,None)
        for src in m['sources']:
            src['url']=src['url'].replace(GIT+'/blob/main/',GIT+'/blob/'+PIN+'/')
    (assets/'catalog.js').write_text('window.echoCatalog = '+json.dumps(catalog,ensure_ascii=False)+';\n')
    (assets/'states.js').write_text('window.echoStates = '+(STATES).read_text()+';\n')
    (assets/'explorer3d-data.js').write_text('window.echoExplorerData = '+explorer_3d_data_json()+';\n')
    bodies = {}
    for key,(title,description) in PAGES.items():
        body=(CONTENT/(key+'.html')).read_text()
        if key=='library':
            body=body.replace('<!--articles-->',article_list(site))
        if key=='index':
            body=(miniatures(body)
                  .replace('<!--explorer3d-->', explorer_3d_html())
                  .replace('<!--method-families-->', family_cards())
                  .replace('<!--lab-->', (CONTENT/'lab.html').read_text()))
        if key=='api':
            body += api_table(search)
        if key=='atlas':
            body=body.replace('<!--method-list-->',method_list(search))
        if key=='research':
            body=body.replace('<!--bibliography-->',bibliography())
        if key=='performance':
            body=body.replace('<!--perf-->',perf_table())
        body=re.sub(r'(<table\b.*?</table>)',r'<div class="scroller" tabindex="0" role="region" aria-label="Scrollable table">\1</div>',body,flags=re.S) if key!='index' else body
        body=body.replace('{{revision}}',PIN).replace('{{short}}',PIN[:7])
        search.append((title,'Guide' if key!='index' else 'Home',key+'.html',description))
        for h in re.finditer(r'<h[23] id="([^"]+)">(.+?)</h[23]>',body):
            search.append((strip(h[2]),title,key+'.html#'+h[1],''))
        bodies[key] = body
    (assets/'search.js').write_text('window.echoIndex = '+json.dumps(search,ensure_ascii=False)+';\n')
    # Invalidate cached styles and scripts only when their contents change.
    urls = {}
    for asset in assets.iterdir():
        if asset.suffix in {'.js', '.css'}:
            url = 'assets/' + asset.name
            if public_base:
                url += '?v=' + hashlib.sha256(asset.read_bytes()).hexdigest()[:12]
            urls[asset.name] = url
    for key, body in bodies.items():
        (site/(key+'.html')).write_text(html_page(key, body, base, bool(public_base), urls))
    (site/'.nojekyll').touch()
    routes.update(base+('' if k=='index' else k+'.html') for k in PAGES)
    root=ET.Element('urlset',{'xmlns':'http://www.sitemaps.org/schemas/sitemap/0.9'})
    for url in sorted(routes):
        ET.SubElement(ET.SubElement(root,'url'),'loc').text=url
    ET.ElementTree(root).write(site/'sitemap.xml',encoding='utf-8',xml_declaration=True)
    print(f'Built {len(routes)} indexed pages and {len(search)} search entries in {site}')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'site')
    parser.add_argument('--public-base',help='For approved release builds only, specify the destination HTTPS directory.')
    args=parser.parse_args()
    if args.public_base and args.out.resolve()==(ROOT/'site').resolve():
        parser.error('Keep the private preview separate. Use --out with a new directory.')
    build(args.out,args.public_base)
