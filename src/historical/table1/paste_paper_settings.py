"""PASTE baseline - PAPER settings: raw counts, all genes, KL divergence."""
import os, json, time
import numpy as np
import scanpy as sc
import paste
import warnings
warnings.filterwarnings('ignore')

OUT_DIR = "/root/autodl-tmp/j/outputs/paste_benchmark"
os.makedirs(OUT_DIR, exist_ok=True)

def preprocess_raw(adata):
    """PASTE paper: only basic QC, keep raw counts, all genes."""
    sc.pp.filter_genes(adata, min_cells=10)
    sc.pp.filter_cells(adata, min_genes=100)
    return adata

def compute_lt(pi, labels_s, labels_t):
    best_match = np.argmax(pi, axis=1)
    labels_s = np.array(list(labels_s))
    labels_t = np.array(list(labels_t))
    correct = sum(1 for i in range(len(best_match)) if best_match[i] < len(labels_t) and labels_s[i] == labels_t[best_match[i]])
    return correct / len(best_match) if len(best_match) > 0 else 0.0

def run_paste(adata_s, adata_t, labels_s, labels_t, alpha=0.1, n_sub=500, seed=42):
    np.random.seed(seed)
    idx_s = np.random.choice(adata_s.n_obs, n_sub, replace=False)
    idx_t = np.random.choice(adata_t.n_obs, n_sub, replace=False)
    s = adata_s[idx_s].copy()
    t = adata_t[idx_t].copy()
    ls = labels_s[idx_s]; lt = labels_t[idx_t]
    cg = list(set(s.var_names) & set(t.var_names))
    s, t = s[:, cg].copy(), t[:, cg].copy()
    t0 = time.time()
    pi = paste.pairwise_align(s, t, alpha=alpha, dissimilarity="kl", use_rep=None, norm=True, numItermax=200, verbose=False)
    t1 = time.time()
    return compute_lt(pi, ls, lt), t1-t0

print("Loading/preprocessing DLPFC (raw counts, all genes)...", flush=True)
data_dir = "/root/autodl-tmp/j"
adata_s = preprocess_raw(sc.read_h5ad(os.path.join(data_dir, "dlpfc_151673.h5ad")))
adata_t = preprocess_raw(sc.read_h5ad(os.path.join(data_dir, "dlpfc_151674.h5ad")))
labels_s = adata_s.obs["layer_guess_reordered"].values.astype(str)
labels_t = adata_t.obs["layer_guess_reordered"].values.astype(str)
print(f"  DLPFC done: {adata_s.shape}, {adata_t.shape}", flush=True)

dlpfc_results = {}
for alpha in [0.1, 0.3, 0.5]:
    lts, times = [], []
    for seed in [42, 123, 456]:
        lt, t = run_paste(adata_s, adata_t, labels_s, labels_t, alpha=alpha, n_sub=500, seed=seed)
        lts.append(lt); times.append(t)
        print(f"  DLPFC alpha={alpha} seed={seed}: LT={lt:.4f}, time={t:.1f}s", flush=True)
    dlpfc_results[f"alpha={alpha}"] = {"lt_mean": float(np.mean(lts)), "lt_std": float(np.std(lts)), "lts": lts, "times": times}

print("Loading/preprocessing Embryo (raw counts, all genes)...", flush=True)
embryo_dir = os.path.join(data_dir, "embryo_data")
adata_s_e = preprocess_raw(sc.read_h5ad(os.path.join(embryo_dir, "E11.5_binned.h5ad")))
adata_t_e = preprocess_raw(sc.read_h5ad(os.path.join(embryo_dir, "E12.5_binned.h5ad")))
labels_s_e = adata_s_e.obs["annotation"].values.astype(str)
labels_t_e = adata_t_e.obs["annotation"].values.astype(str)
print(f"  Embryo done: {adata_s_e.shape}, {adata_t_e.shape}", flush=True)

embryo_results = {}
for alpha in [0.1, 0.3, 0.5]:
    lts, times = [], []
    for seed in [42, 123, 456]:
        lt, t = run_paste(adata_s_e, adata_t_e, labels_s_e, labels_t_e, alpha=alpha, n_sub=500, seed=seed)
        lts.append(lt); times.append(t)
        print(f"  Embryo alpha={alpha} seed={seed}: LT={lt:.4f}, time={t:.1f}s", flush=True)
    embryo_results[f"alpha={alpha}"] = {"lt_mean": float(np.mean(lts)), "lt_std": float(np.std(lts)), "lts": lts, "times": times}

all_results = {
    "note": "PASTE paper settings: raw counts, all genes, KL divergence, use_rep=None, numItermax=200, 500 subsample, 3 seeds",
    "dlpfc": dlpfc_results,
    "embryo": embryo_results,
    "tdreg": {"dlpfc": 0.4082, "embryo": 0.1521, "fgwot": 0.138}
}
with open(os.path.join(OUT_DIR, "results_paper_settings.json"), "w") as f:
    json.dump(all_results, f, indent=2)

print()
print("="*60)
for ds, res in [("DLPFC", dlpfc_results), ("Embryo", embryo_results)]:
    best = max(res, key=lambda k: res[k]["lt_mean"])
    print(f"  {ds}: PASTE best ({best}) = {res[best][lt_mean]:.4f} +/- {res[best][lt_std]:.4f}")
print(f"Saved: {OUT_DIR}/results_paper_settings.json")
