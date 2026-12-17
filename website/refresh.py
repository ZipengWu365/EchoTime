"""Rebuild the checked-in public examples and signature snapshot in the documented venv."""
from pathlib import Path
import importlib.metadata as meta
import inspect
import json
import echotime as et

HERE = Path(__file__).resolve().parent
OUT = HERE / 'data'
PIN = 'v0.18.0'
dist = meta.distribution('echotime')
base = Path(et.__file__).resolve().parent
if dist.version != PIN[1:] or et.__version__ != dist.version or not base.samefile(dist.locate_file('echotime')):
    raise SystemExit('Install the matching EchoTime release before refreshing the API.')
for source in (HERE.parent/'src/echotime').rglob('*.py'):
    path = base / source.relative_to(HERE.parent/'src/echotime')
    if source.read_bytes() != path.read_bytes():
        raise SystemExit(f'Installed source differs from the checkout at {source.name}.')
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
