#!/usr/bin/env python3
"""Check study-input SHA-256 and byte counts before union-primary training."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(4 << 20), b""):
            h.update(part)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--mouse-dir", required=True, type=Path)
    args = ap.parse_args()
    rows = json.loads(args.manifest.read_text())["files"]
    assert len(rows) == 14
    for row in rows:
        sid = row["id"]
        if str(sid).startswith("151"):
            path = args.data_dir / f"dlpfc_{sid}.h5ad"
        else:
            path = args.mouse_dir / f"{sid}.h5ad"
        if not path.is_file():
            raise SystemExit(f"Missing: {path}")
        if path.stat().st_size != row["size_bytes"] or digest(path) != row["sha256"]:
            raise SystemExit(f"Input mismatch: {path}")
        print("PASS", sid, row["sha256"], flush=True)
    print("PASS: 14 archived input files", flush=True)


if __name__ == "__main__":
    main()
