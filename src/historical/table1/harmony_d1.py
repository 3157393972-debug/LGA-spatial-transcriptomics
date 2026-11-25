"""Quick Harmony on D1 all 3 pairs."""
import warnings; warnings.filterwarnings("ignore")
import sys, os, json, time, gc, numpy as np
import torch, scanpy as sc
import harmonypy
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, "/root/autodl-tmp")
import run_rotation as R
import unified_experiment as U

DATA_DIR = "/root/autodl-tmp/j"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_ROT = 3
PAIRS = [
    ("donor1", "151507","151508"),
    ("donor1", "151508","151509"),
    ("donor1", "151509","151510"),
]

def compute_lt(H_s, H_t, ls, lt):
    sim = cosine_similarity(H_t, H_s)
    return np.mean(ls[np.argmax(sim, axis=1)] == lt)

def run_harmony(H_s, H_t, seed):
    n_s = H_s.shape[0]
    emb = np.vstack([H_s, H_t])
    meta = {"batch": np.array(["src"]*n_s + ["tgt"]*H_t.shape[0])}
    ho = harmonypy.run_harmony(emb, meta, "batch", max_iter_harmony=10, random_state=seed, verbose=False)
    Z = ho.Z_corr
    return Z[:n_s, :], Z[n_s:, :]

results = {}
for donor, s_id, t_id in PAIRS:
    print("=== %s %s->%s ===" % (donor, s_id, t_id), flush=True)
    a_s = sc.read_h5ad("%s/dlpfc_%s.h5ad" % (DATA_DIR, s_id))
    a_t = sc.read_h5ad("%s/dlpfc_%s.h5ad" % (DATA_DIR, t_id))
    a_s = U.filter_nan_labels(a_s.copy())
    a_t = U.filter_nan_labels(a_t.copy())
    adata_s = R.preprocess_st_adata(a_s.copy(), n_hvg=R.CONFIG["n_hvg"], n_pca=R.CONFIG["n_pca"])
    adata_t = R.preprocess_st_adata(a_t.copy(), n_hvg=R.CONFIG["n_hvg"], n_pca=R.CONFIG["n_pca"])
    gt_s = np.array(adata_s.obs["layer_guess_reordered"])
    gt_t = np.array(adata_t.obs["layer_guess_reordered"])
    data_s = R.prepare_single_slice(adata_s, k=R.CONFIG["spatial_k"])
    data_t = R.prepare_single_slice(adata_t, k=R.CONFIG["spatial_k"])
    anchor_pairs = R.generate_anchors_mnn(data_s, data_t, k_nn=R.CONFIG["mnn_k"], top_pct=R.CONFIG["mnn_top_pct"])

    pair_results = {}
    for seed in [42, 123, 456]:
        t0 = time.time()
        outputs = R.train_model_a(data_s, data_t, anchor_pairs, R.CONFIG["n_communities"], seed)
        H_s = outputs["H_s"]; H_t = outputs["H_t"]; D = H_s.shape[1]
        print("  seed=%d (%.0fs)" % (seed, time.time()-t0), flush=True)

        lt_orig = compute_lt(H_s, H_t, gt_s, gt_t)
        H_s_hpre, H_t_hpre = run_harmony(H_s, H_t, seed)
        lt_hpre = compute_lt(H_s_hpre, H_t_hpre, gt_s, gt_t)

        rng = np.random.RandomState(seed * 1000)
        lts_rot = []; lts_hpost = []
        for ri in range(N_ROT):
            R_mat = R.random_orthogonal_matrix(D, rng)
            H_s_rot = H_s @ R_mat
            lts_rot.append(compute_lt(H_s_rot, H_t, gt_s, gt_t))
            H_s_hp, H_t_hp = run_harmony(H_s_rot, H_t, seed)
            lts_hpost.append(compute_lt(H_s_hp, H_t_hp, gt_s, gt_t))

        sr = {
            "lt_orig": float(lt_orig), "lt_harmony_pre": float(lt_hpre),
            "lt_rot_mean": float(np.mean(lts_rot)), "lt_harmony_post_mean": float(np.mean(lts_hpost)),
        }
        pair_results["seed_%d" % seed] = sr
        print("    LT_orig=%.3f Hpre=%.3f LT_rot=%.3f Hpost=%.3f" % (lt_orig, lt_hpre, np.mean(lts_rot), np.mean(lts_hpost)), flush=True)
        del outputs; gc.collect(); torch.cuda.empty_cache()

    results["%s->%s" % (s_id, t_id)] = pair_results

with open("/root/autodl-tmp/harmony_d1_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\n=== D1 SUMMARY ===", flush=True)
for pk, pr in results.items():
    lto = np.mean([s["lt_orig"] for s in pr.values()])
    ltr = np.mean([s["lt_rot_mean"] for s in pr.values()])
    lth = np.mean([s["lt_harmony_post_mean"] for s in pr.values()])
    print("%s: LT_orig=%.3f LT_rot=%.3f Harmony_post=%.3f" % (pk, lto, ltr, lth), flush=True)

all_rot = np.mean([s["lt_rot_mean"] for pr in results.values() for s in pr.values()])
all_harmony = np.mean([s["lt_harmony_post_mean"] for pr in results.values() for s in pr.values()])
print("D1 OVERALL: LT_rot=%.3f Harmony_post=%.3f" % (all_rot, all_harmony), flush=True)
