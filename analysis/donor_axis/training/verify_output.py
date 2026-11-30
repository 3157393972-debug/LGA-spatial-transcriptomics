"""Check completeness, shared inputs and numerical aggregation of a dual-arm run."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1]); payload = json.loads((root / 'records.json').read_text())
records = payload['records']
if len(records) != 27 or len({(r['pair'], r['seed']) for r in records}) != 27:
    raise SystemExit('Expected 27 distinct pair-seed records')
if len(list((root / 'latent').glob('*.npz'))) != 27:
    raise SystemExit('Expected 27 latent archives')
keys = ('lt_baseline', 'mdiag_baseline', 'lt_zca_only', 'lt_zca_oracle',
        'mdiag_zca_oracle', 'lt_zca_auto_gt', 'mdiag_zca_auto',
        'lt_proc_oracle', 'mdiag_proc_oracle', 'lt_proc_auto_gt', 'mdiag_proc_auto')
hashes = {}
for rec in records:
    rotations = rec['rotations']
    if len(rotations) != 10:
        raise SystemExit(f"Rotation count: {rec['pair']} seed {rec['seed']}")
    for key in keys:
        observed = float(np.mean([v[key] for v in rotations]))
        if abs(observed - rec[key + '_mean']) > 5.1e-7:
            raise SystemExit(f"Aggregate mismatch: {rec['pair']} {rec['seed']} {key}")
    path = root / 'latent' / rec['latent_npz']
    hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=True) as z:
        if z['rot_mats'].shape != (10, rec['dim'], rec['dim']):
            raise SystemExit(f"Rotation matrix shape mismatch: {path}")
        errs = [np.max(np.abs(q.T @ q - np.eye(rec['dim']))) for q in z['rot_mats']]
        if max(errs) > 1e-9:
            raise SystemExit(f"Non-orthogonal rotation: {path}")
        mask = z['mask_t']
        if int(mask.sum()) != rec['eval_population']['n_common_target']:
            raise SystemExit(f"Scoring population mismatch: {path}")
        if not np.array_equal(mask, np.asarray(rec['eval_population']['mask_t'], bool)):
            raise SystemExit(f"Mask contents mismatch: {path}")
        if len(mask) != rec['n_spots_target'] or z['H_s'].shape[0] != rec['n_spots_source']:
            raise SystemExit(f"Embedding rows mismatch: {path}")
summary = {key: float(np.mean([r[key + '_mean'] for r in records])) for key in keys}
report = {'n_records': 27, 'n_rotations': 270, 'n_latent_npz': 27,
          'graph_rule': payload['meta']['graph_rule'],
          'scoring_population': payload['meta']['scoring_population'],
          'source_sha256': payload['meta']['source_sha256'],
          'summary': summary, 'latent_sha256': hashes}
(root / 'VERIFIED_REPORT.json').write_text(json.dumps(report, indent=2) + '\n')
print('PASS: 27 records, 270 rotations, 27 matched latent archives; all aggregates and masks valid')
