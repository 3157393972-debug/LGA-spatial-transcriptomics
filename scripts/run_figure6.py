#!/usr/bin/env python3
"""Run one Figure 6 historical script with configurable input/output paths.

The archived source files are never edited. This launcher copies the selected
script and its hash-verified data.py dependency to a temporary directory,
substitutes only the server-specific path literals, and executes the copy.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'src/historical/figure6'
SCRIPTS = {
    'pca-rp': ('cross_method_lga.py', 'cross_method_lga_results.json'),
    'gcn-ae': ('cross_method_gcn_v2.py', 'cross_method_gcn_results.json'),
    'vae': ('vae_lga.py', 'vae_lga_results.json'),
}
DATA_SHA256 = 'e83d717d0679f378fb8db0aaf453efd6c70fb339d783e1140e8d5a2f38651c43'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', required=True, type=Path,
                    help='Directory containing dlpfc_151673.h5ad through dlpfc_151676.h5ad')
    ap.add_argument('--output-dir', required=True, type=Path)
    ap.add_argument('--method', required=True, choices=SCRIPTS)
    ap.add_argument('--prepare-only', action='store_true',
                    help='Check dependencies and print transformed script hash without training')
    args = ap.parse_args()
    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()
    if not args.prepare_only:
        for sid in ('151673', '151674', '151675', '151676'):
            p = data_dir / f'dlpfc_{sid}.h5ad'
            if not p.is_file():
                ap.error(f'missing input: {p}')
    data_module = SOURCE / 'data.py'
    observed = hashlib.sha256(data_module.read_bytes()).hexdigest()
    if observed != DATA_SHA256:
        ap.error('Figure 6 archived data.py SHA-256 mismatch')
    filename, result = SCRIPTS[args.method]
    source = (SOURCE / filename).read_text()
    with tempfile.TemporaryDirectory(prefix='lga_figure6_') as temp:
        stage = Path(temp)
        shutil.copy2(data_module, stage / 'data.py')
        path_line = "sys.path.insert(0, '/root/autodl-tmp/j')"
        if source.count(path_line) != 1:
            ap.error('unexpected archived import path')
        source = source.replace(path_line, 'sys.path.insert(0, ' + json.dumps(str(stage)) + ')')
        input_literal = '/root/autodl-tmp/j/dlpfc_'
        if source.count(input_literal) != 2:
            ap.error('unexpected archived input paths')
        source = source.replace(input_literal, str(data_dir / 'dlpfc_'))
        old_result = "'/root/autodl-tmp/" + result + "'"
        if source.count(old_result) != 1:
            ap.error('unexpected archived output path')
        source = source.replace(old_result, json.dumps(str(output_dir / result)))
        if '/root/autodl-tmp/' in source:
            ap.error('unhandled server path in archived script')
        staged_script = stage / filename
        staged_script.write_text(source)
        print('Archived script:', filename)
        print('Archived data.py SHA-256:', observed)
        print('Configured script SHA-256:', hashlib.sha256(source.encode()).hexdigest())
        print('Output:', output_dir / result)
        if args.prepare_only:
            return
        output_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, str(staged_script)], cwd=stage, check=True,
                       env=os.environ.copy())


if __name__ == '__main__':
    if '--method' in sys.argv and sys.argv[sys.argv.index('--method') + 1] == 'gcn-ae':
        union_launcher = (Path(__file__).resolve().parents[1] /
                          'analysis/union_primary/verified_stage/scripts/run_figure6.py')
        subprocess.run([sys.executable, str(union_launcher), *sys.argv[1:]], check=True)
    else:
        main()
