"""Record the source revision and public indexes for this static release."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import re


def write_record(site: Path, revision: str, repository: str) -> None:
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("Supply the full source commit SHA.")
    api = Path(__file__).resolve().parent / "data/api.json"
    record = {
        "source_revision": revision,
        "software_revision": json.loads(api.read_bytes())["revision"],
        "repository": repository,
        "catalog_sha256": sha256((site / "articles/catalog.json").read_bytes()).hexdigest(),
        "sitemap_sha256": sha256((site / "sitemap.xml").read_bytes()).hexdigest(),
    }
    (site / "publication-source.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    parser.add_argument("revision")
    parser.add_argument("repository")
    args = parser.parse_args()
    write_record(args.site, args.revision, args.repository)
