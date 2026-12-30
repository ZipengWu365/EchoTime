"""Check the built homepage's 3D lab locally. Run explorer3d.py [chromium|firefox|webkit]."""
import os
from pathlib import Path
import re
import sys

from playwright.sync_api import expect, sync_playwright


def check_value(locator, expected, precision=0.0051):
    """Allow display rounding and compact units, but compare to the bundled observation."""
    text = locator.inner_text().replace(",", "").replace("−", "-")
    # A standalone suffix abbreviates a number. The k in kW belongs to the unit.
    match = re.search(r"(-?\d+(?:\.\d+)?)(?:\s*([kKM])\b)?", text)
    assert match, text
    value, suffix = match.groups()
    factor = {"k": 1e3, "K": 1e3, "M": 1e6}.get(suffix, 1)
    assert abs(float(value) * factor - expected) <= precision * factor, (text, expected)


def check_cases(page):
    find = page.locator
    cases = page.evaluate("window.echoExplorerData.cases")
    assert len(cases) == find(".x3d-case-btn").count() == 9
    for case in cases:
        button = find(f'.x3d-case-btn[data-case="{case["id"]}"]')
        button.click()
        expect(button).to_have_attribute("aria-pressed", "true")
        expect(find("#x3d-title")).to_have_text(case["title"])
        expect(find("#x3d-code")).to_have_text(case["python"])
        expect(find("#x3d-report-link")).to_have_attribute("href", case["reportHref"])
        check_value(find("#x3d-mean"), case["componentMean"])
        check_value(find("#x3d-pearson"), case["refs"]["pearson"])
        for layer, score in case["scores"].items():
            check_value(find(f'[data-score-for="{layer}"]'), score)
        slider = find("#x3d-time")
        for key, i in (("Home", 0), ("End", len(case["labels"]) - 1)):
            slider.press(key)
            expect(slider).to_have_value(str(i))
            expect(find("#x3d-time-out")).to_have_text(case["labels"][i])
            check_value(find("#x3d-ro-va"), case["rawA"][i], 0.051)
            check_value(find("#x3d-ro-vb"), case["rawB"][i], 0.051)
            check_value(find("#x3d-ro-vr"), case["rolling"][i])

    card = find("[data-load-case]").first
    selected = card.get_attribute("data-load-case")
    card.click()
    expect(find('.x3d-case-btn[aria-pressed="true"]')).to_have_attribute("data-case", selected)


def check_controls(page):
    find = page.locator
    rows = find(".x3d-layer-row")
    expect(rows).to_have_count(6)
    for row in rows.all():
        row.click()
        expect(row).to_have_attribute("aria-pressed", "true")
        expect(find('.x3d-layer-row[aria-pressed="true"]')).to_have_count(1)
    find("#x3d-show-all").click()
    expect(find('.x3d-layer-row[aria-pressed="true"]')).to_have_count(0)
    for view in ("front", "side", "top", "iso"):
        button = find(f'.x3d-cam-btn[data-view="{view}"]')
        button.click()
        expect(button).to_have_attribute("aria-pressed", "true")
    canvas = find("#x3d-canvas")
    canvas.press("ArrowRight")
    expect(find('.x3d-cam-btn[data-view="iso"]')).to_have_attribute("aria-pressed", "false")
    for action in ("in", "out"):
        find("#x3d-zoom-" + action).click()
    for key, value in (("Home", "0"), ("End", "100")):
        find("#x3d-explode").press(key)
        expect(find("#x3d-explode")).to_have_value(value)
    find('.x3d-cam-btn[data-view="reset"]').click()
    expect(find('.x3d-cam-btn[data-view="iso"]')).to_have_attribute("aria-pressed", "true")
    speed = find("#x3d-speed")
    label = speed.inner_text()
    speed.click()
    expect(speed).not_to_have_text(label)

    # Check both global pause controls independently without timing a scan or tour.
    for action, pause in (("#x3d-play", "#pause"), ("#x3d-tour", ".motion")):
        find(action).click()
        expect(find(action)).to_have_attribute("aria-pressed", "true")
        find(pause).click()
        expect(find(action)).to_have_attribute("aria-pressed", "false")
        expect(find("html")).to_have_attribute("data-motion", "paused")
        find(pause).click()
        expect(find("html")).to_have_attribute("data-motion", "running")


def check_theme_and_scan(page):
    find = page.locator
    for theme in ("light", "dark"):
        find(f'[data-theme="{theme}"]').click()
        expect(find("html")).to_have_attribute("data-lab-theme", theme)
    find("#hero-theme").click()
    expect(find("html")).to_have_attribute("data-lab-theme", "light")
    page.emulate_media(reduced_motion="reduce")
    # Frequency bins and timestamps use independent cursors.
    find("#x3d-time").press("Home")
    date = find("#x3d-time-out").inner_text()
    find('[data-layer="spectral"]').click()
    expect(find("#x3d-time")).to_have_attribute("max", "31")
    find("#x3d-time").press("End")
    expect(find("#x3d-time-out")).to_have_text("Bin 32 / 32")
    find('[data-theme="dark"]').click()
    expect(find("#x3d-time-out")).to_have_text("Bin 32 / 32")
    expect(find('[data-layer="spectral"]')).to_have_attribute("aria-pressed", "true")
    find("#x3d-back").click()
    expect(find("#x3d-time-out")).to_have_text(date)
    find('[data-case="btc_vix"]').click()
    assert find('[data-bar-for="shape"]').evaluate("el => el.offsetWidth") == 0
    canvas = find("#x3d-canvas")
    canvas.scroll_into_view_if_needed()
    box = canvas.bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 64, y + 26, steps=6)
    page.mouse.up()
    expect(find('.x3d-cam-btn[data-view="iso"]')).to_have_attribute("aria-pressed", "false")
    expect(find('.x3d-layer-row[aria-pressed="true"]')).to_have_count(0)
    find('[data-view="reset"]').click()


def check_layout(page):
    expand = page.locator("#x3d-expand")
    for width in (1360, 390, 320):
        page.set_viewport_size({"width": width, "height": 850})
        for expanded in (False, True):
            if expanded:
                expand.click()
            expect(expand).to_have_attribute("aria-pressed", str(expanded).lower())
            expect(page.locator("#x3d-canvas")).to_be_visible()
            assert page.locator("#x3d-root").evaluate("""el =>
                el.scrollWidth <= el.clientWidth + 1 &&
                document.documentElement.scrollWidth <= window.innerWidth + 1
            """), (width, expanded)
        page.keyboard.press("Escape")
        expect(expand).to_have_attribute("aria-pressed", "false")


if __name__ == "__main__":
    site = Path(__file__).resolve().parents[1] / "site"
    base = os.getenv("ECHO_LOCAL", site.as_uri() + "/")
    if not base.startswith(("file://", "http://127.0.0.1:")):
        raise SystemExit("Local test only")
    engine = sys.argv[1] if len(sys.argv) > 1 else "chromium"
    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch()
        page = browser.new_page(reduced_motion="no-preference")
        page.set_default_timeout(6000)
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.goto(base.rstrip("/") + "/index.html#explore-3d")
        check_cases(page)
        check_controls(page)
        check_theme_and_scan(page)
        expect(page.locator("html")).to_have_attribute("data-motion", "paused")
        check_layout(page)
        browser.close()
        assert not errors, errors
        print(engine, "3D cases, readouts, controls, motion and responsive theatre passed")
