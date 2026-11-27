#!/usr/bin/env python3
"""Verify all 12 DLPFC H5AD files against the frozen study-input manifest."""
import argparse
import hashlib
import json
from pathlib import Path

IDS = {"151507", "151508", "151509", "151510", "151669", "151670",
       "151671", "151672", "151673", "151674", "151675", "151676"}


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', required=True, type=Path)
    ap.add_argument('--manifest', required=True, type=Path)
    args = ap.parse_args()
    rows = {x['id']: x for x in json.loads(args.manifest.read_text())['files'] if x['id'] in IDS}
    assert set(rows) == IDS, 'Manifest lacks one or more of the 12 DLPFC sections'
    for sid in sorted(IDS):
        path = args.data_dir / f'dlpfc_{sid}.h5ad'
        row = rows[sid]
        if not path.is_file() or path.stat().st_size != row['size_bytes'] or sha256(path) != row['sha256']:
            raise SystemExit(f'INPUT MISMATCH: {sid}: {path}')
        print('OK', sid, row['sha256'])
    print('PASS: all 12 exact study inputs')


if __name__ == '__main__':
    main()
