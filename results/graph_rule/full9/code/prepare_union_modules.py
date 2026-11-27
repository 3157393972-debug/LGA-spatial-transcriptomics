#!/usr/bin/env python3
"""Create non-overwriting union-kNN variants of archived graph modules.

This generator changes only which unordered kNN pairs are evaluated; the
spatial kernel, Spearman similarity, symmetrization and downstream code stay
in the source copies. It does not run experiments or edit the archived files.
"""
import argparse
import hashlib
import json
from pathlib import Path

MODULES = (
    'src/archive_original/run_rotation.py',
    'src/historical/run_rotation_historical.py',
    'src/historical/paired_entry/run_rotation.py',
    'src/historical/figure6/data.py',
)
OLD = 'for i, j in zip(rows, cols):\n        if i < j:'
NEW = ('for i, j in np.argwhere(np.triu((dist_matrix > 0) | '
       '(dist_matrix.T > 0), k=1)):\n        if i < j:')


def hashbytes(data):
    return hashlib.sha256(data).hexdigest()


def generate(repo, dest):
    if dest.exists() and any(dest.iterdir()):
        raise ValueError(f'Output must be a new empty directory: {dest}')
    rows = []
    for rel in MODULES:
        source = (repo / rel).read_bytes()
        text = source.decode()
        if text.count(OLD) != 1:
            raise ValueError(f'Unexpected source structure: {rel}')
        result = text.replace(OLD, NEW).encode()
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(result)
        rows.append({'path':rel,'source_sha256':hashbytes(source),'union_sha256':hashbytes(result),
                     'edit':'iterate over the upper triangle of the undirected union of directed nonzero-distance kNN edges'})
    (dest/'module_manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[3])
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    for row in generate(args.repo,args.output):
        print(row['path'],row['source_sha256'],row['union_sha256'])


if __name__=='__main__': main()
