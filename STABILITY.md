# Stability and release notes

**stage:** Beta

The 0.18.0 distribution is a final release. It retains the pre-1.0 API
stability policy. The optional CUDA implementation remains experimental.
For the installation fix, search APIs and timestamp handling, see the
[release notes](CHANGELOG.md).

### Earlier changes in 0.17.1

- CLI output now degrades safely on non-UTF-8 consoles instead of failing on HTML-heavy guides.
- `python -m echotime.demo_server --help` no longer triggers the previous runpy warning path.
- `start-here.html` unifies static preview, local live demo, one-line quickstart, environment doctor, and Pages export.
- `echotime --export-pages docs` writes a GitHub-Pages-ready bundle with `index.html`, `start-here.html`, `playground.html`, flagship reports, social cards, and `404.html`.
- Agent contracts stay Beta-level and versioned at schema `2.4.0`.
