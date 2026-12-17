"""Check both PyPI archives against the runtime sources in this checkout."""
from __future__ import annotations

import hashlib
import json
import sys
import tarfile
import zipfile
from email.parser import BytesParser
from pathlib import Path, PurePosixPath


def check(directory: Path, version: str) -> None:
    release = f"echotime-{version}"
    wheel = directory / f"{release}-py3-none-any.whl"
    sdist = directory / f"{release}.tar.gz"
    if set(directory.iterdir()) != {wheel, sdist}:
        raise ValueError(f"Expected only {wheel.name} and {sdist.name}")
    root = Path(__file__).resolve().parents[1]
    manifest = "echotime/data/runtime/manifest.json"
    assets = json.loads((root / "src" / manifest).read_bytes())["sources"]
    if "examples/data/real_example_sources.json" not in assets:
        raise ValueError("Missing tutorial source registry")
    for path, digest in assets.items():
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Stale runtime manifest for {path}")
    with zipfile.ZipFile(wheel) as z, tarfile.open(sdist) as t:
        for name in z.namelist() + t.getnames():
            path = PurePosixPath(name)
            if (path.is_absolute() or ".." in path.parts
                    or path.suffix in {".so", ".pyd", ".dll", ".pyc", ".pyo", ".pem", ".key"}
                    or path.name in {".pypirc", ".env", ".DS_Store"}):
                raise ValueError(f"Unexpected archive entry {name}")
        if any(not (entry.isfile() or entry.isdir()) for entry in t.getmembers()):
            raise ValueError("Source archive contains links or special files")
        for raw in (z.read(f"{release}.dist-info/METADATA"),
                    t.extractfile(f"{release}/PKG-INFO").read()):
            metadata = BytesParser().parsebytes(raw)
            if metadata["Name"] != "echotime" or metadata["Version"] != version:
                raise ValueError("Incorrect distribution metadata")
        for name in (manifest, *("echotime/data/runtime/" + path for path in assets)):
            if not (z.read(name) == t.extractfile(f"{release}/src/{name}").read()
                    == (root / "src" / name).read_bytes()):
                raise ValueError(f"Runtime file differs across archives for {name}")
            if name != manifest and hashlib.sha256(z.read(name)).hexdigest() != assets[name.split("runtime/", 1)[1]]:
                raise ValueError(f"Wrong content for {name}")
        for file in (root / "src").rglob("*.py"):
            name = file.relative_to(root / "src").as_posix()
            if not (z.read(name) == t.extractfile(f"{release}/src/{name}").read() == file.read_bytes()):
                raise ValueError(f"Package code differs for {name}")
        print(f"Verified {len(assets)} runtime files and Python sources in {release}")


if __name__ == "__main__":
    check(Path(sys.argv[1]), sys.argv[2])
