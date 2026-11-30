"""Independent score audit from archived embeddings and saved predictions.

This verifier does not refit the rank-deficient Procrustes SVD.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
root = here.parent / 'dualarm_union_fixed_20261130' / 'full'
result = json.loads((here / 'results/donor_axis_matched_all_arms.json').read_text())
source = json.loads((root / 'records.json').read_text())['records']
assert result['n_records'] == len(source) == 27
assert result['n_rotations'] == 270
assert len({(r['pair'], r['seed']) for r in result['records']}) == 27

for record, old in zip(result['records'], source):
    assert (record['pair'], record['seed']) == (old['pair'], old['seed'])
    latent = root / 'latent' / old['latent_npz']
    assert hashlib.sha256(latent.read_bytes()).hexdigest() == record['source_npz_sha256']
    with np.load(latent, allow_pickle=True) as z:
        source_labels = np.asarray(z['labels_s']).astype(str)
        target_labels = np.asarray(z['labels_t']).astype(str)
        expected_mask = np.asarray(z['mask_t'], dtype=bool)
        assert record['n_scored'] == int(expected_mask.sum())
        assert len(record['rotations']) == 10
        with np.load(here / 'results' / record['fitted_archive']) as fit:
            assert np.array_equal(fit['mask_t'], expected_mask)
            assert len(fit['Q']) == 10
            for i, row in enumerate(record['rotations']):
                assert row['rot_idx'] == i
                for name, key in [('baseline', 'baseline_nn'),
                                  ('zca_only', 'zca_only_nn'),
                                  ('proc_oracle', 'nn_proc_oracle'),
                                  ('proc_auto', 'nn_proc_auto'),
                                  ('zca_oracle', 'nn_zca_oracle'),
                                  ('zca_auto', 'nn_zca_auto')]:
                    nn = fit[f'{key}_{i}']
                    assert len(nn) == len(target_labels)
                    actual = np.mean(source_labels[nn][expected_mask] == target_labels[expected_mask])
                    assert abs(actual - row[f'lt_{name}']) < 1e-12, (record['pair'], i, name)
                for name in ('proc_oracle', 'proc_auto', 'zca_oracle', 'zca_auto'):
                    R = fit[f'R_{name}_{i}']
                    assert np.max(np.abs(R.T @ R - np.eye(len(R)))) < 1e-10
                assert abs(row['lt_baseline'] - old['rotations'][i]['lt_baseline']) < 6e-7
    assert abs(record['lt_orig'] - old['lt_orig']) < 6e-7
    for key in ('lt_baseline', 'lt_zca_only', 'lt_proc_oracle', 'lt_proc_auto',
                'lt_zca_oracle', 'lt_zca_auto', 'mdiag_baseline',
                'mdiag_proc_oracle', 'mdiag_proc_auto', 'mdiag_zca_oracle',
                'mdiag_zca_auto'):
        assert abs(record[key+'_mean'] - np.mean([r[key] for r in record['rotations']])) < 1e-12

print('PASS: 27 source archives; 270 rotations; fixed masks; six LT stages; 1080 orthogonal fits; aggregate means')
