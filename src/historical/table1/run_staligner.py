#!/usr/bin/env python3
"""Run STAligner on DLPFC slice pairs for fair comparison.
Uses same preprocessed spots as LGA/PASTE/Harmony.
STAligner gets raw expression, builds its own spatial graph, trains encoder.
"""
import sys, os, time, json, gc, resource, warnings
import numpy as np
import scanpy as sc
import torch
warnings.filterwarnings("ignore")

sys.path.insert(0, "/root/autodl-tmp")
# sys.path.insert(0, "/root/autodl-tmp/STAligner")  # removed: interferes with pip-installed package
import run_rotation as R
import unified_experiment as U
from STAligner import Cal_Spatial_Net, train_STAligner

SECTION_PAIRS = {
    "Donor1": [("151507","151508"),("151508","151509"),("151509","151510")],
    "Donor2": [("151669","151670"),("151670","151671"),("151671","151672")],
    "Donor3": [("151673","151674"),("151674","151675"),("151675","151676")],
}
SEED = 42
LOG_PATH = "/root/autodl-tmp/staligner_run.log"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def log(msg):
    print(msg, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(msg + "\n")

def mem_mb():
    gc.collect()
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

def compute_lt(H_s, H_t, labels_s, labels_t):
    from sklearn.metrics.pairwise import cosine_similarity
    sim = cosine_similarity(H_t, H_s)
    pred = labels_s[np.argmax(sim, axis=1)]
    return np.mean(pred == labels_t)

def load_and_prep(sid):
    raw = sc.read_h5ad(f"{R.DATA_DIR}/dlpfc_{sid}.h5ad")
    no_nan = U.filter_nan_labels(raw.copy())
    pp = R.preprocess_st_adata(no_nan.copy(), n_hvg=2000, n_pca=50)
    labels = pp.obs["layer_guess_reordered"].values.astype(str)
    coords = pp.obsm["spatial"]
    return raw, pp, labels, coords

def run_staligner(raw_s, raw_t, pp_s, pp_t, ls, lt, sid_s, sid_t):
    common_s = list(set(raw_s.obs_names) & set(pp_s.obs_names))
    common_t = list(set(raw_t.obs_names) & set(pp_t.obs_names))
    a_s = raw_s[common_s].copy()
    a_t = raw_t[common_t].copy()
    obs_s = list(pp_s.obs_names); obs_t = list(pp_t.obs_names)
    idx_s = np.array([obs_s.index(n) for n in common_s])
    idx_t = np.array([obs_t.index(n) for n in common_t])
    lls = ls[idx_s]; llt = lt[idx_t]
    n_s, n_t = a_s.n_obs, a_t.n_obs

    a_s.obs["batch_name"] = sid_s
    a_t.obs["batch_name"] = sid_t
    adata_concat = a_s.concatenate(a_t, batch_key="batch_name_orig", index_unique=None)
    adata_concat.obs["batch_name"] = list(a_s.obs["batch_name"]) + list(a_t.obs["batch_name"])

    sc.pp.normalize_total(adata_concat, target_sum=1e4)
    sc.pp.log1p(adata_concat)
    sc.pp.highly_variable_genes(adata_concat, n_top_genes=2000, flavor="seurat_v3")
    adata_concat = adata_concat[:, adata_concat.var["highly_variable"]].copy()

    log(f"    STAligner input: {adata_concat.n_obs} spots x {adata_concat.n_vars} genes")

    Cal_Spatial_Net(a_s, rad_cutoff=150)
    Cal_Spatial_Net(a_t, rad_cutoff=150)
    import scipy.linalg
    adj_concat = scipy.linalg.block_diag(a_s.uns["adj"].todense(), a_t.uns["adj"].todense())
    adata_concat.uns["edgeList"] = np.nonzero(adj_concat)

    t0 = time.time()
    mem0 = mem_mb()

    train_STAligner(adata_concat,
                    hidden_dims=[512, 30],
                    n_epochs=1000,
                    lr=0.001,
                    key_added="STAligner",
                    gradient_clipping=5.,
                    weight_decay=0.0001,
                    margin=1.0,
                    verbose=False,
                    random_seed=SEED,
                    iter_comb=[(0, 1)],
                    knn_neigh=100,
                    device=DEVICE)

    elapsed = time.time() - t0
    mem_used = mem_mb() - mem0

    Z = adata_concat.obsm["STAligner"]
    H_s_align = Z[:n_s, :]
    H_t_align = Z[n_s:, :]
    lt_val = compute_lt(H_s_align, H_t_align, lls, llt)

    return {"lt": float(lt_val), "time": elapsed, "memory_mb": max(mem_used, 0.1),
            "n_src": n_s, "n_tgt": n_t}

def main():
    with open(LOG_PATH, "w") as f:
        f.write("")
    log("=" * 70)
    log("STAligner on DLPFC slice pairs")
    log(f"Device: {DEVICE}  Seed: {SEED}")
    log("=" * 70)

    all_results = {}
    for donor, pairs in SECTION_PAIRS.items():
        log(f"\n{'='*60}\n  {donor}\n{'='*60}")
        for sid_s, sid_t in pairs:
            pair_key = f"{sid_s}->{sid_t}"
            log(f"\n  --- {pair_key} ---")

            raw_s, pp_s, ls, cs = load_and_prep(sid_s)
            raw_t, pp_t, lt, ct = load_and_prep(sid_t)
            log(f"    Spots: {len(ls)} -> {len(lt)}")

            try:
                r = run_staligner(raw_s, raw_t, pp_s, pp_t, ls, lt, sid_s, sid_t)
                all_results[pair_key] = r
                log(f"    LT={r['lt']:.4f}  {r['time']:.1f}s  {r['memory_mb']:.0f}MB")
            except Exception as e:
                log(f"    ERROR: {e}")
                import traceback
                traceback.print_exc()
                all_results[pair_key] = {"lt": None, "error": str(e)}

            del raw_s, raw_t, pp_s, pp_t
            gc.collect(); torch.cuda.empty_cache()

    log("\n\n" + "=" * 70)
    log("  STAligner SUMMARY")
    log("=" * 70)
    lts = [r["lt"] for r in all_results.values() if r.get("lt") is not None]
    times = [r["time"] for r in all_results.values() if r.get("time") is not None]
    mems = [r["memory_mb"] for r in all_results.values() if r.get("memory_mb") is not None]
    if lts:
        log(f"LT: {np.mean(lts):.4f} +/- {np.std(lts):.4f}  (N={len(lts)})")
        log(f"Time: {np.mean(times):.1f} +/- {np.std(times):.1f}s")
        log(f"Memory: {np.mean(mems):.0f} +/- {np.std(mems):.0f}MB")

    def convert(obj):
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [convert(v) for v in obj]
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj) if isinstance(obj, np.floating) else int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    with open("/root/autodl-tmp/staligner_results.json", "w") as f:
        json.dump(convert({"results": all_results, "aggregate": {
            "lt_mean": float(np.mean(lts)) if lts else None,
            "lt_std": float(np.std(lts)) if lts else None,
            "time_mean": float(np.mean(times)) if times else None,
            "mem_mean": float(np.mean(mems)) if mems else None,
        }}), f, indent=2)
    log(f"\nSaved to /root/autodl-tmp/staligner_results.json")

if __name__ == "__main__":
    main()