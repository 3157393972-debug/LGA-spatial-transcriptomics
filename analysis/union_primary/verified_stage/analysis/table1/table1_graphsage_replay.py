#!/usr/bin/env python3
"""Re-evaluate Table 1 GraphSAGE baseline and Harmony with explicit populations.

New analysis, not a claim of exact historical replay. Uses hash-checked archived
paired training code, three rotations per seed, and fixed common-class target LT.
Each pair/seed is saved immediately so interrupted runs can resume.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np

PAIRS = {
    "D1": [("151507", "151508"), ("151508", "151509"), ("151509", "151510")],
    "D2": [("151669", "151670")],
    "D3": [("151673", "151674")],
}
BASELINE_PAIRS = {donor: pairs[0] for donor, pairs in PAIRS.items()}
SEEDS = (42, 123, 456)
N_ROTATIONS = 3


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, obj):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def import_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_archive(path: Path):
    ver = json.loads((path / "code_versions.json").read_text())
    rp, up = path / "run_rotation.py", path / "unified_experiment.py"
    if sha(rp) != ver["run_rotation_sha256"] or sha(up) != ver["base_unified_sha256"]:
        raise RuntimeError("Archived paired sources do not match code_versions.json")
    R = import_file("run_rotation", rp)
    U = import_file("unified_experiment", up)
    if U.R is not R or R.CONFIG != ver["config"]:
        raise RuntimeError("Imported source/config mismatch")
    if tuple(R.CONFIG["seeds"]) != SEEDS or R.CONFIG["n_rotations"] != 10:
        raise RuntimeError("Unexpected archived seed/rotation config")
    return R, U


def lt_fixed(Hs, Ht, ys, yt):
    from sklearn.preprocessing import normalize

    shared = np.intersect1d(np.unique(ys), np.unique(yt))
    mask = np.isin(yt, shared)
    if not mask.any():
        raise ValueError("No target spot in a class shared by source")
    pred = ys[(normalize(Ht[mask]) @ normalize(Hs).T).argmax(axis=1)]
    return float(np.mean(pred == yt[mask])), int(mask.sum())


def harmony(Hs, Ht, seed):
    import harmonypy
    import pandas as pd

    n = len(Hs)
    emb = np.vstack((Hs, Ht))
    meta = pd.DataFrame({"batch": ["src"] * n + ["tgt"] * len(Ht)})
    res = harmonypy.run_harmony(emb, meta, "batch", max_iter_harmony=10,
                                random_state=seed, verbose=False)
    Z = np.asarray(res.Z_corr)
    if Z.shape == emb.T.shape:
        Z = Z.T
    if Z.shape != emb.shape or not np.isfinite(Z).all():
        raise RuntimeError(f"Unexpected Harmony output {Z.shape} for input {emb.shape}")
    return Z[:n], Z[n:]


def input_hashes(data_dir: Path, input_manifest: Path):
    manifest = json.loads(input_manifest.read_text())
    expected = {x["id"]: x["sha256"] for x in manifest["files"]}
    ids = sorted({sid for pairs in PAIRS.values() for a, b in pairs for sid in (a, b)})
    observed = {}
    for sid in ids:
        path = data_dir / f"dlpfc_{sid}.h5ad"
        if not path.exists():
            raise FileNotFoundError(path)
        observed[sid] = sha(path)
        if observed[sid] != expected.get(sid):
            raise RuntimeError(f"H5AD hash mismatch: {sid}")
    return observed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive-dir", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--input-manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--max-runs", type=int, default=0,
                   help="Stop after this many new pair/seed records; 0 runs all")
    args = p.parse_args()
    import torch
    import scanpy as sc
    import harmonypy

    R, U = load_archive(args.archive_dir)
    fingerprints = input_hashes(args.data_dir, args.input_manifest)
    audit = {
        "analysis": "new Table 1 GS baseline/Harmony reanalysis; not historical numeric replay",
        "pairs_harmony": {k: [f"{a}->{b}" for a, b in v] for k, v in PAIRS.items()},
        "pairs_baseline": {k: f"{v[0]}->{v[1]}" for k, v in BASELINE_PAIRS.items()},
        "seeds": list(SEEDS), "rotations_per_seed": N_ROTATIONS,
        "population": "target spots whose true class is also in the source; fixed across methods",
        "source_sha256": {n: sha(args.archive_dir / n) for n in
                          ("run_rotation.py", "unified_experiment.py", "code_versions.json")},
        "script_sha256": sha(Path(__file__)), "h5ad_sha256": fingerprints,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "torch": torch.__version__, "scanpy": sc.__version__,
                     "harmonypy": getattr(harmonypy, "__version__", "unreported")},
    }
    if args.preflight:
        print(json.dumps(audit, indent=2))
        return
    out = args.output.resolve()
    if out.exists() and (out / "manifest.json").exists():
        if json.loads((out / "manifest.json").read_text()) != audit:
            raise RuntimeError("Output manifest differs; use a new directory")
    elif out.exists() and any(out.iterdir()):
        raise RuntimeError("Nonempty output without matching manifest")
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / "manifest.json", audit)

    new_runs = 0
    for donor, pairs in PAIRS.items():
        for sid, tid in pairs:
            remaining = [seed for seed in SEEDS if not (out / f"{sid}_{tid}_seed{seed}.json").exists()]
            if not remaining:
                continue
            first = U.filter_nan_labels(sc.read_h5ad(str(args.data_dir / f"dlpfc_{sid}.h5ad")))
            second = U.filter_nan_labels(sc.read_h5ad(str(args.data_dir / f"dlpfc_{tid}.h5ad")))
            a = R.preprocess_st_adata(first, n_hvg=R.CONFIG["n_hvg"], n_pca=R.CONFIG["n_pca"])
            b = R.preprocess_st_adata(second, n_hvg=R.CONFIG["n_hvg"], n_pca=R.CONFIG["n_pca"])
            ys = np.asarray(a.obs["layer_guess_reordered"])
            yt = np.asarray(b.obs["layer_guess_reordered"])
            ds = R.prepare_single_slice(a, k=R.CONFIG["spatial_k"])
            dt = R.prepare_single_slice(b, k=R.CONFIG["spatial_k"])
            anchor = R.generate_anchors_mnn(ds, dt, k_nn=R.CONFIG["mnn_k"],
                                            top_pct=R.CONFIG["mnn_top_pct"])
            for seed in remaining:
                print(f"TRAIN {donor} {sid}->{tid} {seed}", flush=True)
                embeddings = R.train_model_a(ds, dt, anchor, R.CONFIG["n_communities"], seed)
                hs, ht = embeddings["H_s"], embeddings["H_t"]
                rng = np.random.RandomState(seed * 1000)
                records = []
                for rot in range(N_ROTATIONS):
                    hs_rot = hs @ R.random_orthogonal_matrix(hs.shape[1], rng)
                    base, n = lt_fixed(hs_rot, ht, ys, yt)
                    chs, cht = harmony(hs_rot, ht, seed)
                    harm, n2 = lt_fixed(chs, cht, ys, yt)
                    assert n == n2
                    records.append({"rotation": rot, "baseline_LT": base,
                                    "harmony_LT": harm, "n_target": n})
                atomic_json(out / f"{sid}_{tid}_seed{seed}.json",
                            {"donor": donor, "pair": f"{sid}->{tid}", "seed": seed,
                             "rotations": records})
                new_runs += 1
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if args.max_runs and new_runs >= args.max_runs:
                    print(f"PARTIAL: saved {new_runs} new pair/seed record(s); resume without --max-runs", flush=True)
                    return

    expected = {(f"{a}->{b}", seed) for pairs in PAIRS.values() for a, b in pairs for seed in SEEDS}
    values = {}
    for path in out.glob("*_seed*.json"):
        r = json.loads(path.read_text())
        k = (r["pair"], r["seed"])
        if k in values or len(r["rotations"]) != N_ROTATIONS:
            raise RuntimeError(f"Duplicate/incomplete record: {path}")
        values[k] = r
    if set(values) != expected:
        raise RuntimeError(f"Missing/extra records: {expected ^ set(values)}")
    summary = {}
    for donor, pairs in PAIRS.items():
        baseline_pair = f"{BASELINE_PAIRS[donor][0]}->{BASELINE_PAIRS[donor][1]}"
        base = [np.mean([x["baseline_LT"] for x in values[baseline_pair, seed]["rotations"]])
                for seed in SEEDS]
        harm = [np.mean([x["harmony_LT"] for x in values[f"{a}->{b}", seed]["rotations"]])
                for a, b in pairs for seed in SEEDS]
        summary[donor] = {"baseline_GS": float(np.mean(base)),
                          "harmony_GS": float(np.mean(harm)),
                          "n_baseline_pair_seed": len(base), "n_harmony_pair_seed": len(harm)}
    atomic_json(out / "table1_gs_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
