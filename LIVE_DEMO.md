# Local live demo

Run the local EchoTime live demo when you want a real interactive similarity surface without building a web stack.

## Commands

- `python -m pip install https://github.com/ZipengWu365/EchoTime/archive/refs/heads/main.zip`
- `echotime-demo --open-browser`
- `echotime --serve-demo --open-browser`
- `python -m echotime.demo_server --open-browser`

## Notes

- The local live demo is compute-backed: pasted arrays and starter cases generate real similarity verdicts and HTML reports.
- The GitHub Pages playground stays static and showcase-oriented; use the live demo when you need real computation.
