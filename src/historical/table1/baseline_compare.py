#!/usr/bin/env python3
"""Fair baseline: LGA vs PASTE vs Harmony on DLPFC.
All methods use the SAME preprocessed spots (from preprocess_st_adata).
PASTE subsamples to 2500 due to OT complexity (noted).
Memory measured via resource.getrusage.
"""
import sys, os, time, json, gc, resource, warnings
import numpy as np
import scanpy as sc
import torch
warnings.filterwarnings("ignore")

sys.path.insert(0, "/root/autodl-tmp")
import run_rotation as R
import unified_experiment as U

SECTION_PAIRS = {
    "Donor1": [("151507","151508"),("151508","151509"),("151509","151510")],
    "Donor2": [("151669","151670"),("151670","151671"),("151671","151672")],
    "Donor3": [("151673","151674"),("151674","151675"),("151675","151676")],
}
SEED = 42
LOG_PATH = "/root/autodl-tmp/baseline_compare.log"

def log(msg):
    print(msg, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(msg + "\n")

def mem_mb():
    """Peak resident memory in MB."""
    gc.collect()
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

def load_and_prep(sid):
    """Load, filter NaN, preprocess. Returns preprocessed-only data."""
    raw = sc.read_h5ad(f"{R.DATA_DIR}/dlpfc_{sid}.h5ad")
    no_nan = U.filter_nan_labels(raw.copy())
    pp = R.preprocess_st_adata(no_nan.copy(), n_hvg=2000, n_pca=50)
    labels = pp.obs["layer_guess_reordered"].values.astype(str)
    coords = pp.obsm["spatial"]
    return raw, pp, labels, coords

def compute_lt(H_s, H_t, labels_s, labels_t):
    from sklearn.metrics.pairwise import cosine_similarity
    sim = cosine_similarity(H_t, H_s)
    pred = labels_s[np.argmax(sim, axis=1)]
    return np.mean(pred == labels_t)

# ---- LGA ----
def run_lga_oracle(H_s, H_t, ls, lt):
    t0 = time.time()
    mem0 = mem_mb()
    H_s_a, H_t_w = R.lga_harmonize(H_s, ls, H_t, lt)
    elapsed = time.time() - t0
    mem_used = mem_mb() - mem0
    lt_val = compute_lt(H_s_a, H_t_w, ls, lt)
    return {"lt": float(lt_val), "time": elapsed, "memory_mb": max(mem_used, 0.1)}

def run_lga_auto(H_s, H_t, cs, ct, ls, lt):
    t0 = time.time()
    mem0 = mem_mb()
    axis_s, int_s = U.fit_depth_hull_normal(cs)
    axis_t, int_t = U.fit_depth_hull_normal(ct)
    auto_s, _ = U.auto_label(cs, axis_s, int_s)
    auto_t, _ = U.auto_label(ct, axis_t, int_t)
    H_s_a, H_t_w = R.lga_harmonize(H_s, auto_s, H_t, auto_t)
    elapsed = time.time() - t0
    mem_used = mem_mb() - mem0
    lt_val = compute_lt(H_s_a, H_t_w, ls, lt)
    return {"lt": float(lt_val), "time": elapsed, "memory_mb": max(mem_used, 0.1)}

# ---- PASTE (subsampled to 2500 due to OT O(n^2)) ----
def run_paste(raw_s, raw_t, pp_s, pp_t, ls, lt):
    import paste
    # Filter raw to same cells as preprocessed
    common_s = raw_s.obs_names.intersection(pp_s.obs_names)
    common_t = raw_t.obs_names.intersection(pp_t.obs_names)
    a_s = raw_s[common_s].copy()
    a_t = raw_t[common_t].copy()
    # Get corresponding labels
    obs_s = list(pp_s.obs_names); obs_t = list(pp_t.obs_names)
    idx_s = np.array([obs_s.index(n) for n in common_s])
    idx_t = np.array([obs_t.index(n) for n in common_t])
    lls = ls[idx_s]; llt = lt[idx_t]

    n_full_s = a_s.n_obs; n_full_t = a_t.n_obs

    max_spots = 2500
    if a_s.n_obs > max_spots:
        np.random.seed(SEED)
        ii = np.random.choice(a_s.n_obs, max_spots, replace=False)
        a_s = a_s[ii].copy(); lls = lls[ii]
    if a_t.n_obs > max_spots:
        np.random.seed(SEED)
        ii = np.random.choice(a_t.n_obs, max_spots, replace=False)
        a_t = a_t[ii].copy(); llt = llt[ii]

    sc.pp.normalize_total(a_s, target_sum=1e4); sc.pp.log1p(a_s); sc.pp.pca(a_s, n_comps=50)
    sc.pp.normalize_total(a_t, target_sum=1e4); sc.pp.log1p(a_t); sc.pp.pca(a_t, n_comps=50)

    t0 = time.time()
    mem0 = mem_mb()
    pi = paste.pairwise_align(a_s, a_t, alpha=0.1, dissimilarity="euclidean",
                               use_rep="X_pca", G_init=None, norm=True,
                               return_obj=True, verbose=False, use_gpu=False)
    elapsed = time.time() - t0
    mem_used = mem_mb() - mem0

    pi_mat = pi[0] if isinstance(pi, tuple) else pi
    pi_norm = pi_mat / (pi_mat.sum(axis=1, keepdims=True) + 1e-12)
    pred = lls[np.argmax(pi_norm, axis=1)]
    lt_val = np.mean(pred == llt[:len(pred)])
    return {"lt": float(lt_val), "time": elapsed, "memory_mb": max(mem_used, 0.1),
            "n_src": a_s.n_obs, "n_tgt": a_t.n_obs, "n_full": f"{n_full_s}/{n_full_t}"}

# ---- Harmony (same PCA space as LGA) ----
def run_harmony(pp_s, pp_t, ls, lt, sid_s, sid_t):
    import harmonypy
    n_s = pp_s.n_obs; n_t = pp_t.n_obs

    # Stack PCA from preprocessed data (same as LGA)
    pca_s = pp_s.obsm["X_pca"].copy()
    pca_t = pp_t.obsm["X_pca"].copy()
    pca_emb = np.vstack([pca_s, pca_t])

    meta_data = {"batch": np.array([sid_s]*n_s + [sid_t]*n_t)}

    t0 = time.time()
    mem0 = mem_mb()
    ho = harmonypy.run_harmony(pca_emb, meta_data, "batch",
                                max_iter_harmony=10, random_state=SEED,
                                verbose=False)
    elapsed = time.time() - t0
    mem_used = mem_mb() - mem0

    Z = ho.Z_corr  # (n_total, n_pcs)
    H_s_corrected = Z[:n_s, :]
    H_t_corrected = Z[n_s:, :]
    lt_val = compute_lt(H_s_corrected, H_t_corrected, ls, lt)
    return {"lt": float(lt_val), "time": elapsed, "memory_mb": max(mem_used, 0.1)}

def main():
    with open(LOG_PATH, "w") as f:
        f.write("")
    log("=" * 70)
    log("Fair Baseline: LGA vs PASTE vs Harmony")
    log(f"All methods use same preprocessed spots. PASTE subsampled to 2500 (OT limit).")
    log(f"Seed: {SEED}  Data: {R.DATA_DIR}")
    log("=" * 70)

    all_results = {}
    for donor, pairs in SECTION_PAIRS.items():
        log(f"\n{'='*60}\n  {donor}\n{'='*60}")
        for sid_s, sid_t in pairs:
            pair_key = f"{sid_s}->{sid_t}"
            log(f"\n  --- {pair_key} ---")

            raw_s, pp_s, ls, cs = load_and_prep(sid_s)
            raw_t, pp_t, lt, ct = load_and_prep(sid_t)
            H_s = pp_s.obsm["X_pca"].copy()
            H_t = pp_t.obsm["X_pca"].copy()
            log(f"    Spots: {len(ls)} -> {len(lt)}")

            results = {}

            log("    LGA-Oracle...")
            try:
                results["LGA-Oracle"] = run_lga_oracle(H_s, H_t, ls, lt)
                r = results["LGA-Oracle"]
                log(f"      LT={r['lt']:.4f}  {r['time']:.2f}s  {r['memory_mb']:.0f}MB")
            except Exception as e:
                log(f"      ERROR: {e}")
                results["LGA-Oracle"] = {"lt": None, "error": str(e)}

            log("    LGA-Auto...")
            try:
                results["LGA-Auto"] = run_lga_auto(H_s, H_t, cs, ct, ls, lt)
                r = results["LGA-Auto"]
                log(f"      LT={r['lt']:.4f}  {r['time']:.2f}s  {r['memory_mb']:.0f}MB")
            except Exception as e:
                log(f"      ERROR: {e}")
                results["LGA-Auto"] = {"lt": None, "error": str(e)}

            log("    PASTE (2500 spots)...")
            try:
                results["PASTE"] = run_paste(raw_s, raw_t, pp_s, pp_t, ls, lt)
                r = results["PASTE"]
                log(f"      LT={r['lt']:.4f}  {r['time']:.1f}s  {r['memory_mb']:.0f}MB  (full:{r.get('n_full','?')})")
            except Exception as e:
                log(f"      ERROR: {e}")
                results["PASTE"] = {"lt": None, "error": str(e)}

            log("    Harmony...")
            try:
                results["Harmony"] = run_harmony(pp_s, pp_t, ls, lt, sid_s, sid_t)
                r = results["Harmony"]
                log(f"      LT={r['lt']:.4f}  {r['time']:.1f}s  {r['memory_mb']:.0f}MB")
            except Exception as e:
                log(f"      ERROR: {e}")
                results["Harmony"] = {"lt": None, "error": str(e)}

            all_results[pair_key] = results
            del raw_s, raw_t, pp_s, pp_t
            gc.collect(); torch.cuda.empty_cache()

    # == Summary ==
    log("\n\n" + "=" * 70)
    log("  SUMMARY")
    log("=" * 70)

    methods = ["LGA-Oracle", "LGA-Auto", "PASTE", "Harmony"]
    agg = {m: {"lt": [], "time": [], "mem": []} for m in methods}
    for pk, results in all_results.items():
        for m in methods:
            r = results.get(m, {})
            if r.get("lt") is not None:
                agg[m]["lt"].append(r["lt"])
                agg[m]["time"].append(r["time"])
                agg[m]["mem"].append(r["memory_mb"])

    log(f"\n{'Method':<16} {'LT mean+/-std':<22} {'Time(s)':<10} {'Mem(MB)':<10} N")
    log("-" * 65)
    for m in methods:
        lts = agg[m]["lt"]
        if lts:
            log(f"{m:<16} {np.mean(lts):.4f} +/- {np.std(lts):.4f}   {np.mean(agg[m]['time']):>7.1f}  {np.mean(agg[m]['mem']):>7.0f}   {len(lts)}")
        else:
            log(f"{m:<16} N/A")

    log(f"\nPer-pair LT:")
    log(f"{'Pair':<16}  " + "  ".join(f"{m:<12}" for m in methods))
    log("-" * 70)
    for pk, results in all_results.items():
        parts = [f"{pk:<16}"]
        for m in methods:
            r = results.get(m, {})
            lt = r.get("lt")
            parts.append(f"  {lt:.4f}     " if lt is not None else "  ERROR     ")
        log("".join(parts))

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

    with open("/root/autodl-tmp/baseline_results.json", "w") as f:
        json.dump(convert({"results": all_results, "aggregate": agg}), f, indent=2)
    log(f"\nSaved to /root/autodl-tmp/baseline_results.json")

if __name__ == "__main__":
    main()