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
DATA_SHA256 = '6d5b77816e2395e2d4aa49593fd07f791204d0b0ac4a8fa32de57e6ff6ef96c4'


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
        if source.count(old_result) == 1:
            source = source.replace(old_result, json.dumps(str(output_dir / result)))
        else:
            # Some archived scripts write their results via an env variable;
            # keep the launcher's hash/data.py guard and pass the path through.
            if 'FIGURE6_OUT' not in source:
                ap.error('unexpected archived output path')
        residual = [ln for ln in source.splitlines() if '/root/autodl-tmp/' in ln
                    and 'dlpfc_' not in ln]
        if residual:
            ap.error('unhandled server path in archived script: ' + residual[0])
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
    main()
