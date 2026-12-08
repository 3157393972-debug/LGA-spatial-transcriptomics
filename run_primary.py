#!/usr/bin/env python3
"""Portable launcher for the archived primary Protocol v2 training/posthoc entry points.

Does not alter the frozen source or configuration. Running on public H5AD inputs
still requires the correct input population and a validated scientific environment.
"""
from pathlib import Path
import argparse, subprocess, sys, os

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--prepare-only',action='store_true',help='write runtime configuration, do not train')
    ap.add_argument('--posthoc',action='store_true',help='run archived matched posthoc controls after training')
    args=ap.parse_args()
    import yaml
    base=Path(__file__).resolve().parent/'analysis'/'protocol_v2'
    data=args.data_dir.resolve();out=args.out.resolve()
    if out.exists() and any(out.iterdir()):ap.error('output must be a new or empty directory')
    if not data.is_dir():ap.error('data directory does not exist')
    frozen=base/'config'/'primary_protocol_v2.yaml'
    cfg=yaml.safe_load(frozen.read_text())
    expected=[data/f'dlpfc_{sid}.h5ad' for sids in cfg['data']['donors'].values() for sid in sids]
    if not args.prepare_only:
        missing=[str(p) for p in expected if not p.is_file()]
        if missing:ap.error('missing inputs: '+', '.join(missing))
    out.mkdir(parents=True,exist_ok=True)
    cfg['data']['dlpfc_dir']=str(data);cfg['output']['root']=str(out/'pilot')
    runtime=out/'runtime_primary_protocol_v2.yaml';runtime.write_text(yaml.safe_dump(cfg,sort_keys=False))
    cmd=[sys.executable,str(base/'src'/'run_pilot.py'),'--config',str(runtime),'--code-dir',str(base)]
    full=[sys.executable,str(base/'src'/'run_full.py'),'--config',str(runtime),'--code-dir',str(base),'--full-root',str(out/'full')]
    post=[sys.executable,str(base/'src'/'posthoc_v2.py'),'--config',str(runtime),'--posthoc-config',str(base/'config'/'posthoc_controls_v2.yaml'),'--full-root',str(out/'full'),'--out',str(out/'posthoc')]
    print('Runtime config (path-dependent SHA differs from frozen config):',runtime)
    for c in [cmd,full]+([post] if args.posthoc else []):
        print(' '.join(c),flush=True)
        if not args.prepare_only:subprocess.run(c,check=True,env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
if __name__=='__main__':main()
