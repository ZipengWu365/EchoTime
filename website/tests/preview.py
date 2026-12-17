from pathlib import Path
from playwright.sync_api import sync_playwright
import sys

root = Path(__file__).resolve().parents[1]
out = root.parent / "reports"
out.mkdir(exist_ok=True)
with sync_playwright() as pw:
    b = pw.chromium.launch()
    page=b.new_page(reduced_motion="reduce")
    page.on("pageerror", lambda e:print(e))
    for spec in sys.argv[1:]:
        name, w, h = spec.split(":")
        key, _, view = name.partition("#")
        page.set_viewport_size(dict(width=int(w),height=int(h)))
        page.goto((root/'site'/(key+'.html')).as_uri()+('#'+view if view else ''))
        page.evaluate('document.fonts.ready')
        page.evaluate('window.scrollTo(0,0)')
        file=out/(name.replace('#','-')+'-'+w+'.png')
        page.screenshot(path=file)
        print(file)
