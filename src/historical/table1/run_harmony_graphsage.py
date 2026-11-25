#!/usr/bin/env python3
"""Run Harmony on the SAME GraphSAGE+rotation embeddings as LGA paper.
Fair comparison: Harmony vs LGA, same input, same task, post-hoc correction.
"""
import warnings; warnings.filterwarnings('ignore')
import sys, os, json, time, gc, numpy as np
import torch, scanpy as sc
import harmonypy

sys.path.insert(0, '/root/autodl-tmp')
import run_rotation as R
import unified_experiment as U

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA_DIR = '/root/autodl-tmp/j'
OUT_PATH = '/root/autodl-tmp/harmony_graphsage_results.json'
LOG_PATH = '/root/autodl-tmp/harmony_graphsage.log'

SECTION_PAIRS = {
    "donor1": [("151507","151508"),("151508","151509"),("151509","151510")],
    "donor2": [("151669","151670"),("151670","151671"),("151671","151672")],
    "donor3": [("151673","151674"),("151674","151675"),("151675","151676")],
}

def log(msg):
    print(msg, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(msg + "\n")

def compute_lt(H_s, H_t, labels_s, labels_t):
    from sklearn.metrics.pairwise import cosine_similarity
    sim = cosine_similarity(H_t, H_s)
    pred = labels_s[np.argmax(sim, axis=1)]
    return np.mean(pred == labels_t)

def run_harmony(H_s, H_t, ls, lt, seed):
    """Run Harmony on stacked embeddings (post-hoc batch correction)."""
    n_s = H_s.shape[0]; n_t = H_t.shape[0]
    emb = np.vstack([H_s, H_t])
    meta = {"batch": np.array(["src"]*n_s + ["tgt"]*n_t)}
    ho = harmonypy.run_harmony(emb, meta, "batch",
                                max_iter_harmony=10, random_state=seed,
                                verbose=False)
    Z = ho.Z_corr
    H_s_corrected = Z[:n_s, :]
    H_t_corrected = Z[n_s:, :]
    lt = compute_lt(H_s_corrected, H_t_corrected, ls, lt)
    return lt

def main():
    with open(LOG_PATH, "w") as f: f.write("")
    log("=" * 70)
    log("Harmony on GraphSAGE+rotation (same as LGA paper)")
    log("=" * 70)

    all_results = {}

    for donor, pairs in SECTION_PAIRS.items():
        section_ids = []
        for s, t in pairs:
            if s not in section_ids: section_ids.append(s)
            if t not in section_ids: section_ids.append(t)
        section_ids = sorted(set(section_ids))

        log("\n" + "=" * 60)
        log("  %s | Sections: %s" % (donor, section_ids))
        log("=" * 60)

        # Load and preprocess (same as unified experiment)
        adatas = {}
        for sid in section_ids:
            a = sc.read_h5ad("%s/dlpfc_%s.h5ad" % (DATA_DIR, sid))
            a = U.filter_nan_labels(a.copy())
            adatas[sid] = a

        # Fit depth axis from first section (same as LGA)
        first_sid = section_ids[0]
        first_coords = adatas[first_sid].obsm['spatial']
        axis, intercept = U.fit_depth_hull_normal(first_coords)

        for s_id, t_id in pairs:
            pair_key = "%s->%s" % (s_id, t_id)
            log("\n  --- %s ---" % pair_key)

            adata_s = R.preprocess_st_adata(adatas[s_id].copy(),
                n_hvg=R.CONFIG['n_hvg'], n_pca=R.CONFIG['n_pca'])
            adata_t = R.preprocess_st_adata(adatas[t_id].copy(),
                n_hvg=R.CONFIG['n_hvg'], n_pca=R.CONFIG['n_pca'])

            gt_s = np.array(adata_s.obs['layer_guess_reordered'])
            gt_t = np.array(adata_t.obs['layer_guess_reordered'])

            data_s = R.prepare_single_slice(adata_s, k=R.CONFIG['spatial_k'])
            data_t = R.prepare_single_slice(adata_t, k=R.CONFIG['spatial_k'])
            anchor_pairs = R.generate_anchors_mnn(data_s, data_t,
                k_nn=R.CONFIG['mnn_k'], top_pct=R.CONFIG['mnn_top_pct'])

            pair_results = {}
            for seed in R.CONFIG['seeds']:
                t0 = time.time()
                log("    Training seed %d..." % seed)
                outputs = R.train_model_a(data_s, data_t, anchor_pairs,
                                          R.CONFIG['n_communities'], seed)
                H_s = outputs['H_s']
                H_t = outputs['H_t']
                D = H_s.shape[1]
                elapsed = time.time() - t0
                log("      (%.0fs)" % elapsed)

                # Pre-rotation Harmony
                lt_harmony_pre = run_harmony(H_s, H_t, gt_s, gt_t, seed)
                lt_orig = R.compute_lt(H_s, H_t, gt_s, gt_t)

                # Rotation experiment
                rng = np.random.RandomState(seed * 1000)
                lt_harmony_rots = []
                lt_rots = []

                for rot_idx in range(R.CONFIG['n_rotations']):
                    R_mat = R.random_orthogonal_matrix(D, rng)
                    H_s_rot = H_s @ R_mat

                    lt_rot = R.compute_lt(H_s_rot, H_t, gt_s, gt_t)
                    lt_rots.append(lt_rot)

                    lt_harmony = run_harmony(H_s_rot, H_t, gt_s, gt_t, seed)
                    lt_harmony_rots.append(lt_harmony)

                seed_result = {
                    "seed": seed,
                    "lt_orig": float(lt_orig),
                    "lt_harmony_pre": float(lt_harmony_pre),
                    "lt_rot_mean": float(np.mean(lt_rots)),
                    "lt_rot_std": float(np.std(lt_rots)),
                    "lt_harmony_post_mean": float(np.mean(lt_harmony_rots)),
                    "lt_harmony_post_std": float(np.std(lt_harmony_rots)),
                }
                pair_results["seed_%d" % seed] = seed_result
                log("      LT_orig=%.3f  Harmony_pre=%.3f  LT_rot=%.3f  Harmony_post=%.3f" % (
                    lt_orig, lt_harmony_pre, np.mean(lt_rots), np.mean(lt_harmony_rots)))

                del outputs, H_s, H_t
                gc.collect(); torch.cuda.empty_cache()

            all_results[pair_key] = pair_results

    # === Summary ===
    log("\n\n" + "=" * 70)
    log("  SUMMARY: Harmony on GraphSAGE+rotation")
    log("=" * 70)

    # Aggregate by donor
    donor_agg = {}
    for donor, pairs in SECTION_PAIRS.items():
        donor_agg[donor] = {"lt_orig": [], "lt_harmony_pre": [],
                            "lt_rot": [], "lt_harmony_post": []}
        for s_id, t_id in pairs:
            pk = "%s->%s" % (s_id, t_id)
            if pk in all_results:
                for sk, sr in all_results[pk].items():
                    donor_agg[donor]["lt_orig"].append(sr["lt_orig"])
                    donor_agg[donor]["lt_harmony_pre"].append(sr["lt_harmony_pre"])
                    donor_agg[donor]["lt_rot"].append(sr["lt_rot_mean"])
                    donor_agg[donor]["lt_harmony_post"].append(sr["lt_harmony_post_mean"])

    for donor in ["donor1", "donor2", "donor3"]:
        d = donor_agg[donor]
        log("\n  %s:" % donor)
        log("    LT_orig:       %.3f +/- %.3f" % (np.mean(d["lt_orig"]), np.std(d["lt_orig"])))
        log("    Harmony_pre:   %.3f +/- %.3f" % (np.mean(d["lt_harmony_pre"]), np.std(d["lt_harmony_pre"])))
        log("    LT_rot:        %.3f +/- %.3f" % (np.mean(d["lt_rot"]), np.std(d["lt_rot"])))
        log("    Harmony_post:  %.3f +/- %.3f" % (np.mean(d["lt_harmony_post"]), np.std(d["lt_harmony_post"])))

    # Save
    def convert(obj):
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    with open(OUT_PATH, "w") as f:
        json.dump(convert({"results": all_results, "aggregate": donor_agg}), f, indent=2)
    log("\nSaved to %s" % OUT_PATH)

if __name__ == "__main__":
    main()