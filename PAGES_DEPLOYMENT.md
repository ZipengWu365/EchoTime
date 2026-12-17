# Publishing the EchoTime site

The [Pages workflow](.github/workflows/pages.yml) builds the site from the
Python package, public articles and [website sources](website/README.md).
A push to `main` runs tests, exports both sets of pages to `_site/`, checks
links and runs the Python examples before uploading that directory.

The canonical base is https://zipengwu.me/EchoTime/. Keep the existing
project path when updating examples. The original home is at
[classic.html](https://zipengwu.me/EchoTime/classic.html). All guide, playground,
article, blog, report and reference URLs remain in place. The root domain
controls robots.txt. If the site moves, update the package URLs, sitemap,
manifest scope, old bookmarks and the personal site's article catalog together.

Use `echotime --export-pages DIRECTORY` for the original standalone bundle.
Use the website builder for a complete local preview.

## Automatic article publication

Add or edit a public Markdown article at `docs/articles/<filename>.md`, then
push it to `main`. The Pages workflow rebuilds the reading bundle before
installing/exporting EchoTime; no generated HTML needs to be committed for a
new article. The filename determines its stable address:
`https://zipengwu.me/EchoTime/articles/<filename>.html`.

Include one `#` heading and, optionally, simple metadata at the top:

```markdown
---
title: A descriptive article title
description: A short summary of what the reader will learn.
lang: en
---

# A descriptive article title

Article text.
```

Use `.en.md` or `.zh-CN.md` for language variants, or set `lang` explicitly.
`README.md`, `index.md`, dot/underscore files, draft/internal prefixes and
`.draft.` files are not published as articles. The article index, source
fingerprints, metadata and sitemap are built automatically. To keep an
existing address, retain its filename. Relative links to other public articles
are rewritten to their published pages; links to repository-only files stay
on GitHub. Local Markdown image links use the raw GitHub image URL.

The build also publishes `articles/catalog.json` with an `articles` array of
`path`, `title`, `language` and `description` records for the personal site's
combined index. `publication-source.json` records the deployed repository and
source revision, plus SHA-256 hashes of the exported article catalog and
sitemap. The combined publisher verifies these together before linking to newly
added articles, avoiding mixed versions during deployment or CDN propagation.
Failed builds leave the last deployed site available.
