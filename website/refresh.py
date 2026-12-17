"""Rebuild the checked-in public examples and signature snapshot in the documented venv."""
from pathlib import Path
import importlib.metadata as meta
import inspect
import json
import echotime as et

HERE = Path(__file__).resolve().parent
OUT = HERE / 'data'
PIN = '54a506dd2a25d54381df864eac97e61c385c831e'
dist = meta.distribution('echotime')
origin = json.loads(dist.read_text('direct_url.json') or '{}')
if PIN not in origin.get('url', '') and origin.get('vcs_info', {}).get('commit_id') != PIN:
    raise SystemExit('Install the documented EchoTime revision before regenerating the public reference.')
base = Path(et.__file__).resolve().parent
if dist.version != '0.18.0.dev0' or not base.samefile(dist.locate_file('echotime')):
    raise SystemExit("Version or import path mismatch")
out = {}
for name in sorted(et.__all__, key=str.lower):
    value = getattr(et, name)
    if not callable(value):
        out[name] = {'signature': repr(value), 'source': '__init__.py'}
        continue
    path = Path(inspect.getfile(value)).relative_to(base)
    line = inspect.getsourcelines(value)[1]
    out[name] = dict(signature=str(inspect.signature(value, eval_str=False)),
                     source=f'{path}#L{line}')
if any('0x' in v['signature'] for v in out.values()):
    raise ValueError('Unstable object representation in signatures')
(OUT/'api.json').write_text(json.dumps(dict(revision=PIN, exports=out), indent=2)+'\n')

print('Read', len(out), 'exports from', PIN)
