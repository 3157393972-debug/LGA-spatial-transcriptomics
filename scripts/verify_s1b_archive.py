#!/usr/bin/env python3
"""Check that the nine saved Donor 1 embeddings match the archive manifest."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('latent_dir', type=Path)
    parser.add_argument('--manifest', type=Path, default=Path(__file__).resolve().parents[1] / 'results/s1b/latent_sha256.json')
    args = parser.parse_args()
    expected = json.loads(args.manifest.read_text())['files']
    actual = {p.name for p in args.latent_dir.glob('*.npz')}
    if actual != set(expected):
        raise SystemExit(f'Wrong file set: missing={sorted(set(expected)-actual)}, extra={sorted(actual-set(expected))}')
    for name, digest in expected.items():
        h = hashlib.sha256()
        with (args.latent_dir / name).open('rb') as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                h.update(chunk)
        if h.hexdigest() != digest:
            raise SystemExit(f'SHA-256 mismatch: {name}')
    print('Nine S1B NPZ files match archive SHA-256 manifest')


if __name__ == '__main__':
    main()
