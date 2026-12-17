"""Local QA for the four lab views under file:// in a Chromium browser."""
import csv
from pathlib import Path
from playwright.sync_api import sync_playwright
import sys

root = Path(__file__).resolve().parent.parent


def open_preview(p, url=None):
    if url:
        p.goto(url)
    else:
        p.goto((root / "content/lab.html").as_uri())
        p.add_style_tag(content=f"""
        @font-face {{font-family:Inter; src:url('{(root / "assets/inter.woff2").as_uri()}')}}
        body {{margin: 24px auto; width:90vw; max-width:1160px; font-family:Inter, sans-serif}}
        """)
        p.add_style_tag(path=root / "assets/lab.css")
        p.add_script_tag(path=root / "assets/lab.js")
    p.wait_for_selector("#et-plot svg")


def check(p, width):
    p.set_viewport_size({"width": width, "height": 1000})
    p.get_by_role("tab", name="Signals").click()
    p.locator("#et-reset").click()
    p.locator("#et-plot").focus()
    p.keyboard.press("ArrowRight")
    assert p.locator("#et-plot").get_attribute("aria-valuenow") == "97"
    p.locator("#et-plot").hover(position={"x": 52, "y": 85})
    assert p.locator("#et-cursor circle").count() == 2
    p.locator("#et-method summary").click()
    with p.expect_download() as result:
        p.locator("#et-download").click()
    assert result.value.suggested_filename == "echotime-signals.csv"
    with result.value.path().open() as data:
        rows = list(csv.reader(data))
    assert rows[0] == ["sample", "A", "B"] and len(rows) == 194
    rmse = (sum((float(a) - float(b))**2 for _, a, b in rows[1:]) / 193)**.5
    assert p.locator(".et-metrics strong").first.inner_text() == f"{rmse:.3f}"
    p.locator("#et-method summary").click()
    p.locator("#et-match").click()
    assert p.locator(".et-metrics strong").all_inner_texts() == ["0.000"] * 4
    p.locator("#et-gain").focus()
    p.keyboard.press("ArrowRight")
    assert p.locator(".et-metrics strong").first.inner_text() != "0.000"
    p.locator("#et-std").click()
    assert p.locator(".et-metrics strong").all_inner_texts() == ["0.000"] * 4
    p.locator("#et-reset").click()
    for label in ("Amplitude", "Time shift", "Frequency", "Trend", "Noise"):
        slider = p.get_by_role("slider", name=label, exact=True)
        slider.focus()
        for key in ("Home", "End"):
            p.keyboard.press(key)
            assert all(float(x) >= 0 for x in p.locator(".et-metrics strong").all_inner_texts())
    p.locator("#et-reset").click()
    for view in ("signals", "structure", "datasets", "analogs"):
        p.locator("#" + view).click()
        assert p.locator("#et-" + view).is_visible()
        assert p.url.endswith("#" + ("lab" if view == "signals" else view))
        assert p.locator("#lab").evaluate("el=>el.scrollWidth <= el.clientWidth + 1")
        if view == "signals":
            assert p.locator("#et-plot svg text").evaluate_all(
                "ticks=>ticks.every(t=>t.getBBox().x>=0 && t.getBBox().x+t.getBBox().width<=t.ownerSVGElement.viewBox.baseVal.width)"
            )
            assert len(set(p.locator(".et-metrics strong").all_inner_texts())) == 4
            for btn in p.locator(".et-metrics button").all():
                btn.click()
                assert btn.get_attribute("aria-pressed") == "true"
        if view == "structure":
            assert p.locator("#et-features button").count() == 6
            p.locator("#et-features button").last.click()
            assert "straight line" in p.locator("#et-feature-note").inner_text()
        if view == "datasets":
            assert p.locator("#et-matrix button").count() == 25
            p.locator("#et-matrix button").first.click()
            assert "identical" in p.locator("#et-gaps").inner_text()
            p.locator("#et-matrix button").nth(1).click()
            assert p.locator("#et-gaps strong").inner_text() == "0.995"
        if view == "analogs":
            for method in ("dtw","sbd","rmse","spectrum"):
                p.locator("#et-rank").select_option(method)
                scores = [float(x) for x in p.locator("#et-ranking div span:last-child").all_inner_texts()]
                assert len(scores) == 6 and scores == sorted(scores)
    p.locator("#analogs").focus()
    p.keyboard.press("ArrowRight")
    assert p.locator("#et-signals").is_visible()
    print(f"{width}px: four views, sliders, CSV export, chart bounds, hash, keyboard, matrix and ranks passed")


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda err: errors.append(err))
        page.set_default_timeout(4000)
        open_preview(page, sys.argv[1] if len(sys.argv) > 1 else None)
        for width in (1440, 900, 760, 390, 320):
            check(page, width)
        assert not errors, errors
        browser.close()
