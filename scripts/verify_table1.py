#!/usr/bin/env python3
"""Check Table 1 cells against their method-specific retained records."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
T1 = ROOT / 'results/table1'


def read(path):
    return json.loads(path.read_text())


def close(label, value, expected, tol=0.0005):
    if abs(value - expected) >= tol:
        raise AssertionError((label, value, expected))
    print(f'{label}: {value:.6f} (table {expected:.3f})')


def main():
    st = list(read(T1 / 'staligner_results.json')['results'].values())
    pca = list(read(T1 / 'baseline_results.json')['results'].values())
    assert len(st) == len(pca) == 9
    for i, donor, st_v, h_v, p_v in [
        (0, 'D1', .722, .438, .453),
        (3, 'D2', .802, .621, .624),
        (6, 'D3', .729, .298, .507),
    ]:
        close(f'STAligner {donor}', mean(x['lt'] for x in st[i:i + 3]), st_v)
        # Only D1 is a three-pair mean in the Harmony-PCA and Oracle-PCA rows.
        pairs = pca[i:i + 3] if i == 0 else pca[i:i + 1]
        close(f'Harmony-PCA {donor}', mean(x['Harmony']['lt'] for x in pairs), h_v)
        close(f'LGA-Oracle-PCA {donor}', mean(x['LGA-Oracle']['lt'] for x in pairs), p_v)

    paste = read(T1 / 'results_paper_settings.json')['dlpfc']['alpha=0.1']
    assert len(paste['lts']) == 3
    close('PASTE D3', mean(paste['lts']), .757)

    replay = ROOT / 'results/union_primary/table1_graphsage'
    config = read(replay / 'manifest.json')
    saved = read(replay / 'table1_gs_summary.json')
    records = {}
    for path in replay.glob('*_seed*.json'):
        rec = read(path)
        records[(rec['pair'], rec['seed'])] = rec
    assert len(records) == 15
    for donor, pairs in config['pairs_harmony'].items():
        b, h = [], []
        for pair in pairs:
            for seed in config['seeds']:
                rotations = records[(pair, seed)]['rotations']
                assert len(rotations) == config['rotations_per_seed'] == 3
                assert len({r['n_target'] for r in rotations}) == 1
                h.append(mean(r['harmony_LT'] for r in rotations))
                if pair == config['pairs_baseline'][donor]:
                    b.append(mean(r['baseline_LT'] for r in rotations))
        assert abs(mean(b) - saved[donor]['baseline_GS']) < 1e-12
        assert abs(mean(h) - saved[donor]['harmony_GS']) < 1e-12
        close(f'Baseline-GS {donor} (union)', mean(b),
              {'D1': .130, 'D2': .471, 'D3': .137}[donor])
        close(f'Harmony-GS {donor} (union)', mean(h),
              {'D1': .190, 'D2': .485, 'D3': .134}[donor])
    original = ROOT / 'results/union_primary/paired'
    expected_pairs = {
        'D1': ['151507->151508', '151508->151509', '151509->151510'],
        'D2': ['151669->151670', '151670->151671', '151671->151672'],
        'D3': ['151673->151674', '151674->151675', '151675->151676'],
    }
    for i, donor in enumerate(('D1', 'D2', 'D3'), 1):
        rows = read(original / f'donor{i}_unified.json')
        assert len(rows) == 9
        assert sorted({r['pair'] for r in rows}) == expected_pairs[donor]
        assert sorted({r['seed'] for r in rows}) == [42, 123, 456]
        assert len({(r['pair'], r['seed']) for r in rows}) == 9
        assert all(len(r['rotations']) == 10 for r in rows)
        for field, published in (
            ('lt_lga_oracle', {'D1': .509, 'D2': .619, 'D3': .547}[donor]),
            ('lt_lga_auto_gt', {'D1': .441, 'D2': .550, 'D3': .410}[donor]),
        ):
            value = mean(r[field] for r in rows)
            close(f'LGA-{"Oracle" if field == "lt_lga_oracle" else "Auto"}-GS {donor} '
                  '(union 10-rotation run)', value, published)


if __name__ == '__main__':
    main()
