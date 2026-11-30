"""Verify the twelve fixed DLPFC inputs before the GPU run."""
import hashlib
import json
import sys
from pathlib import Path

here = Path(__file__).parent
data_dir = Path(sys.argv[1])
manifest = json.loads((here / 'paper1_input_manifest.json').read_text())
files = [x for x in manifest['files'] if x['id'].startswith('151')]
assert len(files) == 12, len(files)
for record in files:
    path = data_dir / f"dlpfc_{record['id']}.h5ad"
    if path.stat().st_size != record['size_bytes']:
        raise SystemExit(f"Size mismatch: {path}")
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    if h.hexdigest() != record['sha256']:
        raise SystemExit(f"SHA256 mismatch: {path}")
print('12/12 H5AD fingerprints match the frozen union-kNN input manifest')
