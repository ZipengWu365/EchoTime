# Publishing EchoTime on TimeInfra

[TimeInfra](https://timeinfra.tech/echotime/) serves EchoTime from its
`/echotime/` directory. This repository owns the Python package, articles,
[interactive site](website/README.md) and redirects for old bookmarks.

## Release order

1. Build from a clean EchoTime commit with the package installed from that
   revision. Run the checks in [the site guide](website/README.md), then run
   `python website/provenance.py _site "$(git rev-parse HEAD)" ZipengWu365/EchoTime`.
2. Use the [TimeInfra publisher](https://github.com/ZipengWu365/TimeInfra)
   to pin the reviewed files in `portal/documents.json` and merge their
   sitemap entries into `portal/static/sitemap.xml`. Keep the root CNAME,
   robots.txt and .nojekyll in TimeInfra. Verify the public build, publish
   the TimeInfra Pages branch and check the live publication record, asset
   URLs, sitemap and old guide paths over HTTPS.
3. Push the matching EchoTime commit to main. The [Pages workflow](.github/workflows/pages.yml)
   rebuilds and tests the site, then deploys only the compatibility bundle
   on the former host. A push here alone cannot update the TimeInfra branch.
   Check that the two publication records agree on the source revision and
   canonical sitemap hash.

Each old HTML address points to its page on TimeInfra. JavaScript preserves
the query and fragment, including `?theme=dark#explore-3d`. A zero-delay
refresh and a visible link work without JavaScript. Keep direct downloads
available and unknown paths as 404s. The old sitemap lists old addresses for
recrawling. The [root sitemap](https://timeinfra.tech/sitemap.xml) and
[EchoTime sitemap](https://timeinfra.tech/echotime/sitemap.xml) list the
new canonical URLs. The original homepage remains at
[classic.html](https://timeinfra.tech/echotime/classic.html).

Use `echotime --export-pages DIRECTORY` for the original standalone bundle.
Use the website builder for a complete local preview.

## Adding an article

Add or edit a public Markdown file under `docs/articles/`. The builder reads
the Markdown directly. Follow the release order above to publish it. The
filename determines its stable address, for example
`https://timeinfra.tech/echotime/articles/<filename>.html`.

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
