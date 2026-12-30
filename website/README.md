# EchoTime website

The [live site](https://timeinfra.tech/echotime/) combines the Python package's
original static pages with the interactive comparison and guides in this
directory. Build from the repository root with Python 3.10 or newer and Node
on your path. A clean virtual environment keeps the installed package and
the source in sync.

```sh
python -m pip install Markdown==3.9
python tools/build_knowledge_pages.py
python -m pip install .
python website/build.py
python website/tests/static.py
python website/preview.py
```

Open [the local preview](http://127.0.0.1:8784/) or open
`website/site/index.html` directly. The static site contains synthetic
experiments, frozen public examples and links to publications. For your own
signals use `echotime-demo --open-browser` separately.

## What to edit

- `content/` holds the English guides. Update titles, navigation, signatures,
  metadata and search in `build.py`. Use `{{revision}}` for source links and
  `{{short}}` for the matching short identifier. The Python API snapshot lives
  in `data/api.json`. After installing a release,
  set its version tag in `refresh.py`, run `python -IB website/refresh.py`
  and review the public names, signatures, source lines and version notices.
- `original.py` exports the original package pages and their downloads.
  It retains direct URLs and preserves the two maintainers' contact links on
  `classic.html`. The old sitemap in `data/old-map.xml` is a regression fixture.
  [Article publishing](../PAGES_DEPLOYMENT.md) uses Markdown under
  `docs/articles/`. English articles join the library, search and sitemap on
  build. The hosted edition uses `english.py` to select English content from
  the multilingual offline bundle. Keep published aliases in `ARTICLE_MOVES`
  and verify the English destination in the static tests. The previous guide
  URL redirects to the English article, and its Markdown URL serves English.
- `assets/lab.js` implements the homepage. `website/tests/lab.py --print-data`
  computes the reference dataset matrix. Inspect numerical differences
  before changing the browser constants. The examples read the packaged
  similarity lab states. Method illustrations come from the package and use
  English annotations from `content/atlas-copy.json`.
- `explorer3d.py` calculates the nine examples and generates the 3D lab markup.
  Four use the public sensor excerpts in `assetops_data.py`.
  `assets/signal-scene.js` projects the curves, linked alignments and pick targets.
  `assets/explorer3d.js` controls the camera, scan, tour and themes, shared with
  `assets/hero-cube.js`. Append `?theme=light#explore-3d` or
  `?theme=dark#explore-3d` to the homepage URL to preview either palette.
  The spectrum has a separate bin cursor. The rolling mean is reported
  separately from the five global similarity scores.
- The local TimeInfra sphere marks share a motion control. The tab icon comes
  from EchoTime. The Inter license is included alongside the font.

## Checks

```sh
python -IB -W error website/tests/lab.py
ECHOTIME_BACKEND=python python -IB -W error website/tests/snippets.py
ECHOTIME_BACKEND=native python -IB -W error website/tests/snippets.py
```

The last command requires a working C++17 extension. For browser checks install
Playwright and its browsers. Use installed Chrome for the detailed lab test.
Set `AXE` to a local axe-core script for the optional accessibility checks.

```sh
python website/tests/browser.py chromium
python website/tests/browser.py webkit
python website/tests/browser.py firefox
python website/tests/explorer3d.py chromium
python website/tests/lab_browser.py "file://$PWD/website/site/index.html"
```

The Pages workflow uses a new output directory for each build. To test the
same configuration locally without deploying, use

```sh
python website/build.py --public-base https://timeinfra.tech/echotime/ --out _site
python website/tests/static.py _site
python website/tests/seo.py _site
python website/legacy.py _site _legacy
```

Publish the reviewed site on TimeInfra before updating the previous domain.
Follow the [release order](../PAGES_DEPLOYMENT.md) to record the deployed
commit, documented software revision, article catalog hash and sitemap hash
in `publication-source.json`. Never place experiment logs, credentials or
private recordings in the publishing tree.
