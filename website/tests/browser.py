"""Playwright functional checks for a local build, including optional axe-core."""
import json
import os
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright

root=Path(__file__).resolve().parents[1]
site=root/'site'
engine=sys.argv[1] if len(sys.argv)>1 else 'chromium'
axe=os.getenv('AXE')
base=os.getenv('ECHO_LOCAL',site.as_uri()+'/')
if not base.startswith(('file://','http://127.0.0.1:')):
    raise SystemExit('Local test only')
errors=[]
widths=[320,390,768,980,1440]
counts={}
violations={}
with sync_playwright() as pw:
    b=getattr(pw,engine).launch()
    page=b.new_page(reduced_motion='reduce')
    page.set_default_timeout(6000)
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.on('request',lambda r:errors.append('Unexpected network '+r.url)
            if r.url.startswith('http') and not r.url.startswith('http://127.0.0.1:') else None)
    def check(name):
        if not axe: return
        if not page.evaluate('typeof axe==="object"'):
            page.add_script_tag(path=axe)
        issues=page.evaluate("""async () => (await axe.run(document, {
          runOnly:{type:'tag',values:['wcag2a','wcag2aa','wcag21a','wcag21aa','wcag22aa']}})).violations.map(v=>
            [v.id,v.nodes.map(n=>[n.target,n.failureSummary])])""")
        if issues: violations[name]=issues
    def layout(name):
        wide=page.evaluate('document.documentElement.scrollWidth-innerWidth')
        if wide>1:errors.append(f'{name}: {wide}px overflow')
    # Use the current source list when ECHO_LOCAL points at an external build.
    # lab.html is an embedded fragment of the homepage.
    pages = sorted(f.name for f in (root/'content').glob('*.html') if f.name != 'lab.html')
    assert 'index.html' in pages and 'industrial.html' in pages
    for name in pages:
        page.goto(base+name)
        page.evaluate('document.fonts.ready')
        assert page.locator('h1').count()==1, name
        for w in widths:
            page.set_viewport_size({'width':w,'height':900})
            layout(name+str(w))
            if w in [390,1440]:
                check(name+str(w))
        assert page.locator('.brand img').evaluate('x=>x.currentSrc.endsWith("logo.png")')
        if name=='index.html':
            for tab in ['structure','datasets','analogs','signals']:
                page.click('#'+tab)
                assert page.is_visible('#et-'+tab)
                check(tab)
            page.click('#et-match')
            assert page.locator('.et-metrics strong').all_inner_texts()==['0.000']*4
            page.locator('#et-gain').press("End")
            assert float(page.locator('.et-metrics strong').first.inner_text())>0
            page.click('#et-std')
            assert page.locator('.et-metrics strong').all_inner_texts()==['0.000']*4
            page.click('#et-method summary')
            check('open methods')
            page.set_viewport_size({'width':390,'height':810})
            page.click('.menu')
            assert page.is_visible('#mobile')
            check('menu')
            page.keyboard.press('Escape')
            page.click('.find')
            page.fill('#finder input','compare_series')
            check('search')
            page.keyboard.press('Enter')
            page.wait_for_selector('#export-compare_series[open]')
            page.fill('#apifilter','dtw')
            assert page.locator('.symbols details:visible').count()==1
            page.fill('#apifilter','')
            counts['api']=page.locator('.symbols details:visible').count()
            assert counts['api']==139
            page.click('.find')
            page.fill('#finder input','choosing between DTW')
            assert page.locator('#matches a').first.get_attribute('href').endswith('time-series-similarity-guide.en.html')
            page.keyboard.press('Escape')
        if name=='atlas.html':
            page.fill('#method-search','sbd')
            assert 0<page.locator('#methods a:visible').count()<137
            page.fill('#method-search','')
            page.select_option('#scope','echotime')
            assert page.locator('#methods a:visible').count()==24
            page.select_option('#scope','')
            page.locator('a[href="#method-dtw"]').click()
            page.wait_for_selector('#method-panel img[src$="dtw.png"]')
            page.locator('#method-panel button').click()
            page.wait_for_selector('#method-panel img[src$="dtw.gif"]')
            page.locator('#method-panel button').click()
            assert page.locator('#method-panel img').evaluate('x=>x.decode().then(()=>x.naturalWidth===1000)')
            counts['methods']=page.locator('#methods a:visible').count()
            assert page.evaluate("""async ()=> {
              const links = [...document.querySelectorAll('#methods a')];
              for(const a of links){
                location.hash=a.hash;
                window.dispatchEvent(new Event("hashchange"));
                const panel=document.getElementById("method-panel");
                if(panel.querySelectorAll("ol")[0]?.children.length!==4 ||
                   panel.querySelector("h2").textContent!==a.textContent ||
                   !panel.querySelector("img").src.endsWith(a.hash.slice(8)+".png")) return false;
              }
              return links.length===137;
            }""")
        if name=='examples.html':
            counts['calculations']=page.evaluate("""()=>{
              const t=document.querySelector('#change'),s=document.querySelector('#amount');
              let n=0;
              for(const item of t.options){
                t.value=item.value;t.dispatchEvent(new Event('change'));
                for(let k=0;k<21;k++) {
                  s.value=k;s.dispatchEvent(new Event('input'));
                  for(const v of document.querySelectorAll('#readings b')) {
                    if(!Number.isFinite(parseFloat(v.textContent))) throw Error(item.value+k);
                    n++;
                  }
                }
                for(const b of document.querySelectorAll('#readings button')){
                  b.click();
                  if(document.querySelector('#curves').innerHTML.includes('NaN')) throw Error(b.textContent);
                }
              }return n}""")
            assert counts['calculations']==147*11
            page.select_option('#change','phase')
            with page.expect_download() as download:
                page.click('#save')
            data=json.loads(download.value.path().read_text())
            assert len(data['x'])==64 and len(data['state']['y'])==64
            assert abs(data['state']['methods']['dft']['value'])<1e-8
        print(name,'checked',flush=True)
    b.close()
report=dict(engine=engine,pages=len(pages),widths=widths,checks=counts,errors=errors,axe=bool(axe),violations=violations)
(root.parent/'reports').mkdir(exist_ok=True)
(root.parent/'reports'/('browser-'+engine+'.json')).write_text(json.dumps(report,indent=2)+'\n')
print(str(report)[:1600])
assert not errors and not violations
