#!/usr/bin/env python3
"""Unified v3 trial: one representative pair-seed, full chain, no historical writes.

Chain: config fingerprint -> h5ad -> preprocessing -> stable-ID union graph
-> paired GraphSAGE training with pre-init seedfix -> frozen latent
-> Source->Target alignment -> frozen common-class LT + Mdiag
-> one raw record per arm -> statistics-chain validation from READ-ONLY inputs.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, save_npz

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from data import (auto_groups, donor_first_axis, load_no_nan_section,
                  map_labels_for_audit, oracle_groups, preprocess_pair)
from evaluate import (align_procrustes, center, frozen_common_mask,
                      lt_accuracy, zca_whiten)
from graph import build_historical_graph, build_stable_graph, compare_graphs
from model import DEVICE, generate_anchors_mnn, prepare_slice, train_paired
from posthoc_v2 import compute_mdiag
from protocol import config_fingerprint, load_config, sha256_file, write_json


def git_identity(code_dir: Path) -> dict:
    def run(args):
        try:
            return subprocess.run(["git", *args], cwd=str(code_dir), check=True,
                                  capture_output=True, text=True).stdout.strip()
        except Exception as exc:
            return f"ERROR:{exc}"
    return {
        "commit": run(["rev-parse", "HEAD"]),
        "status_porcelain": run(["status", "--porcelain"]),
        "committer_date": run(["log", "-1", "--format=%cI"]),
        "message": run(["log", "-1", "--format=%s"]),
    }


def permuted_jaccard(coords, expression, spot_ids, cfg, perm_seed: int) -> dict:
    base = build_stable_graph(coords, expression, spot_ids, cfg)
    rng = np.random.default_rng(perm_seed)
    perm = rng.permutation(len(spot_ids))
    shuffled = build_stable_graph(coords[perm], expression[perm], spot_ids[perm], cfg)
    restored = np.empty_like(shuffled["A"])
    restored[np.ix_(perm, perm)] = shuffled["A"]
    e1, e2 = base["A"] > 0, restored > 0
    inter = int(np.count_nonzero(e1 & e2))
    union = int(np.count_nonzero(e1 | e2))
    base_sha = hashlib.sha256(np.ascontiguousarray(base["A"]).tobytes()).hexdigest()
    restored_sha = hashlib.sha256(np.ascontiguousarray(restored).tobytes()).hexdigest()
    return {
        "permutation_seed": int(perm_seed),
        "directed_edge_jaccard": inter / union if union else 1.0,
        "intersection_edges": inter, "union_edges": union,
        "max_abs_weight_difference": float(np.max(np.abs(base["A"] - restored))),
        "adjacency_sha256_original": base_sha,
        "adjacency_sha256_restored": restored_sha,
        "adjacency_sha256_equal": base_sha == restored_sha,
    }


def mean_sd(values: list[float]) -> tuple[float, float]:
    m = float(np.mean(values))
    s = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return m, s


def validate_statistics_chain(hist_v2_csv: Path, hist_t2_csv: Path, out: Path) -> dict:
    """Independent statistics check on historical READ-ONLY raw records.

    This validates the aggregation code only. It does not mix historical and
    trial batches and does not create any new scientific result.
    """
    res: dict = {"inputs": {}, "checks": []}
    if hist_v2_csv.exists():
        rows = list(csv.DictReader(open(hist_v2_csv, encoding="utf-8-sig")))
        # P4 is reported for rotations 1..10; baseline reference is rotation 0.
        # Average P4 rotations WITHIN each pair-seed first, never across batches.
        from collections import defaultdict
        by_ps = defaultdict(list)
        for r in rows:
            if r["arm"] == "P4" and r["mask_rule"] == "frozen_common_class":
                by_ps[(r["donor"], r["pair_id"], r["seed"])].append(float(r["LT"]))
        p4_keys = sorted(by_ps)
        p4_vals = [float(np.mean(by_ps[k])) for k in p4_keys]
        base = [r for r in rows if r["arm"] == "baseline" and r["mask_rule"] == "frozen_common_class"
                and int(r["rotation_id"]) == 0]
        base_by_ps = {(r["donor"], r["pair_id"], r["seed"]): float(r["LT"]) for r in base}
        m, s = mean_sd(p4_vals)
        diffs = []
        for donor in sorted({k[0] for k in p4_keys}):
            a = [v for k, v in zip(p4_keys, p4_vals) if k[0] == donor]
            b = [base_by_ps[k] for k in p4_keys if k[0] == donor and k in base_by_ps]
            if not a or not b:
                continue
            diffs.append(float(np.mean(a) - np.mean(b)))
        dm, ds = mean_sd(diffs)
        t975_df2 = 4.302652729911275
        ci = [dm - t975_df2 * ds / np.sqrt(len(diffs)), dm + t975_df2 * ds / np.sqrt(len(diffs))]
        res["inputs"]["protocol_v2_rotation_csv"] = {
            "path": str(hist_v2_csv), "sha256": sha256_file(hist_v2_csv), "rows": len(rows)}
        res["checks"].append({
            "name": "v3_statistics_on_historical_v2_raw_records",
            "n_pair_seed_observations": len(p4_vals),
            "LT_mean": m, "LT_sample_sd": s,
            "donor_paired_diff_P4_minus_baseline": diffs,
            "donor_diff_mean": dm, "donor_diff_ci95": ci,
            "note": "aggregation-chain validation only; historical batch unchanged"})
    if hist_t2_csv.exists():
        rows = list(csv.DictReader(open(hist_t2_csv, encoding="utf-8-sig")))
        sub = [r for r in rows if r["cond"] == "indep_hvg" and r["code"] == "G0"]
        m, s = mean_sd([float(r["LT_frozen"]) for r in sub])
        res["inputs"]["table2_reaudit_csv"] = {
            "path": str(hist_t2_csv), "sha256": sha256_file(hist_t2_csv), "rows": len(rows)}
        res["checks"].append({
            "name": "v3_statistics_on_historical_table2_reaudit_records",
            "n_observations": len(sub), "LT_frozen_mean": m, "LT_frozen_sample_sd": s,
            "note": "aggregation-chain validation only; historical batch unchanged"})
    write_json(out / "statistics_chain_validation.json", res)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", type=int, default=151507)
    ap.add_argument("--target", type=int, default=151508)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--condition", default="indep_hvg",
                    help="frozen Table2 condition: indep_hvg or indep_enc")
    ap.add_argument("--hist-v2-csv", default="")
    ap.add_argument("--hist-t2-csv", default="")
    args = ap.parse_args()

    base_cfg = load_config(args.config)
    try:
        condition_spec = base_cfg["experiments"]["table2_table_s4"]["conditions"][args.condition]
    except KeyError as exc:
        raise SystemExit(f"unknown frozen Table2 condition: {args.condition}") from exc
    cfg = copy.deepcopy(base_cfg)
    cfg["preprocessing"]["hvg_scope"] = condition_spec["hvg_scope"]
    cfg["graphsage"]["shared_encoder"] = bool(condition_spec["shared_encoder"])
    out = Path(args.out)
    if out.exists() and any(out.rglob("trial_result.json")):
        raise SystemExit(f"REFUSE overwrite: {out} already has trial_result.json")
    for sub in ("", "graphs", "representations", "model", "masks", "results"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    ident = git_identity(HERE)
    code_files = sorted((HERE / "src").glob("*.py")) + [Path(args.config)]
    fp = config_fingerprint(cfg, args.config, code_files)
    fp["git"] = ident
    fp["frozen_condition"] = args.condition
    fp["condition_spec"] = condition_spec
    write_json(out / "effective_config.json", fp)

    donor_of = {int(s): d for d, sids in cfg["data"]["donors"].items() for s in sids}
    donor = donor_of[args.source]
    raw_s, ids_s = load_no_nan_section(cfg["data"]["dlpfc_dir"], args.source)
    raw_t, ids_t = load_no_nan_section(cfg["data"]["dlpfc_dir"], args.target)
    h5ad_sha = {
        str(args.source): sha256_file(Path(cfg["data"]["dlpfc_dir"]) / f"dlpfc_{args.source}.h5ad"),
        str(args.target): sha256_file(Path(cfg["data"]["dlpfc_dir"]) / f"dlpfc_{args.target}.h5ad"),
    }
    ds, dt, shared_genes = preprocess_pair(raw_s, raw_t, cfg, condition_spec["hvg_scope"])
    y_s, y_t = ds["labels"], dt["labels"]
    shared_gene_sha = hashlib.sha256(
        "\n".join(shared_genes).encode("utf-8")).hexdigest() if shared_genes else None

    first_sid = int(cfg["spatial_prior"]["donor_first_sections"][donor])
    raw_first, _ = load_no_nan_section(cfg["data"]["dlpfc_dir"], first_sid)
    axis = donor_first_axis(np.asarray(raw_first.obsm["spatial"], dtype=np.float64))
    auto_s, auto_t = auto_groups(ds["coords"], axis, cfg), auto_groups(dt["coords"], axis, cfg)
    oracle_s, oracle_t = oracle_groups(y_s, cfg), oracle_groups(y_t, cfg)

    gs = build_stable_graph(ds["coords"], ds["expression"], ds["spot_ids"], cfg)
    gt = build_stable_graph(dt["coords"], dt["expression"], dt["spot_ids"], cfg)
    gsh = build_historical_graph(ds["coords"], ds["expression"], cfg)
    gth = build_historical_graph(dt["coords"], dt["expression"], cfg)
    for section, graph, ids in ((args.source, gs, ids_s), (args.target, gt, ids_t)):
        d = out / "graphs" / f"section_{section}"
        d.mkdir(parents=True, exist_ok=True)
        save_npz(d / "A_csr.npz", csr_matrix(graph["A"]))
        np.save(d / "spot_ids.npy", np.asarray(ids, dtype=str))
        write_json(d / "metadata.json", {"stats": graph["stats"], "sigma": graph["sigma"],
                                         "graph_config": cfg["graph"]})
    graph_validation = {
        "source_stable_vs_historical": compare_graphs(gs, gsh),
        "target_stable_vs_historical": compare_graphs(gt, gth),
        "source_permuted_spot_jaccard": permuted_jaccard(
            ds["coords"], ds["expression"], ds["spot_ids"], cfg, 7),
        "target_permuted_spot_jaccard": permuted_jaccard(
            dt["coords"], dt["expression"], dt["spot_ids"], cfg, 11),
    }
    write_json(out / "graph_validation.json", graph_validation)

    # Training stage: labels are NOT passed to prepare_slice / anchors / train_paired.
    data_s, data_t = prepare_slice(ds["X_pca"], gs["A"]), prepare_slice(dt["X_pca"], gt["A"])
    anchor = generate_anchors_mnn(data_s, data_t, cfg)
    train_log = {"label_arguments_in_training_call": False,
                 "training_inputs": ["X_pca_source", "X_pca_target", "A_source", "A_target",
                                     "mnn_anchors_from_expression", "seed", "config"],
                 "seed_set_before_model_init": bool(cfg["runtime"]["seed_before_model_init"]),
                 "seed_value": int(args.seed),
                 "condition": args.condition,
                 "hvg_scope": condition_spec["hvg_scope"],
                 "shared_encoder": bool(condition_spec["shared_encoder"]),
                 "n_hvg_genes_used": len(shared_genes) if shared_genes else None,
                 "hvg_gene_sha256": shared_gene_sha}
    trained = train_paired(data_s, data_t, anchor, cfg, args.seed)
    H_s, H_t = np.asarray(trained["H_s"], float), np.asarray(trained["H_t"], float)
    write_json(out / "training_data_usage.json", train_log)

    if cfg["output"]["save_model_weights"]:
        import torch
        torch.save({"state_dict": trained["model"].state_dict(), "cfg_sha256": fp["config_sha256"],
                    "seed": int(args.seed), "commit": ident["commit"]},
                   out / "model" / f"paired_graphsage_seed{args.seed}.pt")

    rep = out / "representations" / f"{args.source}_to_{args.target}_seed{args.seed}.npz"
    np.savez_compressed(rep, H_s=H_s, H_t=H_t, X_pca_s=ds["X_pca"], X_pca_t=dt["X_pca"],
                        y_s=y_s, y_t=y_t, coords_s=ds["coords"], coords_t=dt["coords"],
                        spot_ids_s=ds["spot_ids"], spot_ids_t=dt["spot_ids"],
                        auto_s=auto_s, auto_t=auto_t, oracle_s=oracle_s, oracle_t=oracle_t,
                        donor_axis=axis, seed=args.seed, condition=args.condition,
                        hvg_scope=condition_spec["hvg_scope"],
                        shared_encoder=bool(condition_spec["shared_encoder"]))
    latent_sha = sha256_file(rep)

    frozen = frozen_common_mask(y_s, y_t)
    layers = cfg["alignment"]["oracle_class_order"]
    write_json(out / "masks" / "frozen_common_class.json", {
        "classes": frozen["classes"], "sha256": frozen["sha256"],
        "n_target_spots": len(y_t), "n_evaluable": len(frozen["indices"]),
        "definition": cfg["evaluation"]["frozen_mask_definition"],
        "class_counts": {c: int(np.sum(np.asarray(y_t)[frozen["indices"]] == c))
                         for c in frozen["classes"]},
        "ba_class_set": layers,
        "ba_missing_class_policy": cfg["evaluation"]["ba_missing_class_policy"],
        "label_audit_source": map_labels_for_audit(y_s, cfg),
        "label_audit_target": map_labels_for_audit(y_t, cfg)})
    np.save(out / "masks" / "frozen_common_class_indices.npy", frozen["indices"])

    arms = [
        ("G0", "none", False, None),
        ("G8", "centered_procrustes", False, "oracle"),
        ("G7", "centered_procrustes", False, "auto"),
        ("G8_ZCA", "zca_svd", True, "oracle"),
    ]
    records = []
    for arm, alignment, use_zca, group in arms:
        if group == "oracle":
            aligned = align_procrustes(H_s, H_t, oracle_s, oracle_t, use_zca, cfg)
            A_, B_ = aligned["H_s_aligned"], aligned["H_t_aligned"]
        elif group == "auto":
            aligned = align_procrustes(H_s, H_t, auto_s, auto_t, use_zca, cfg)
            A_, B_ = aligned["H_s_aligned"], aligned["H_t_aligned"]
        else:
            A_, B_ = center(H_s), center(H_t)
        lt = lt_accuracy(A_, B_, y_s, y_t, "frozen_common_class", frozen)
        records.append({
            "batch_id": "UNIFIED_V3_TRIAL", "table_scope": "Table2_S4_plus_alignment_check",
            "donor": donor, "pair_id": f"{args.source}_to_{args.target}",
            "source": args.source, "target": args.target, "seed": int(args.seed),
            "condition": args.condition, "cond": args.condition, "arm": arm,
            "alignment": alignment,
            "hvg_scope": condition_spec["hvg_scope"],
            "shared_encoder": bool(condition_spec["shared_encoder"]),
            "group_rule": group or "none", "zca": use_zca,
            "direction": cfg["evaluation"]["direction"],
            "mask_rule": "frozen_common_class", "LT": lt["LT"],
            "n_evaluable": lt["n_evaluable"], "mask_sha256": lt["mask_sha256"],
            "Mdiag": compute_mdiag(A_, B_, y_s, y_t),
            "latent_sha256": latent_sha,
            "graph_source_sha256": gs["stats"]["adjacency_sha256"],
            "graph_target_sha256": gt["stats"]["adjacency_sha256"],
            "config_sha256": fp["config_sha256"], "git_commit": ident["commit"],
            "h5ad_source_sha256": h5ad_sha[str(args.source)],
            "h5ad_target_sha256": h5ad_sha[str(args.target)],
        })
    cols = list(records[0].keys())
    with (out / "results" / "trial_raw_records.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(records)

    # Independent recomputation of every raw record from the saved latent.
    z = np.load(rep, allow_pickle=True)
    recheck = []
    for rec in records:
        Hs, Ht = np.asarray(z["H_s"], float), np.asarray(z["H_t"], float)
        ys, yt = z["y_s"], z["y_t"]
        fz = frozen_common_mask(ys, yt)
        if rec["arm"] == "G8_ZCA":
            al = align_procrustes(Hs, Ht, z["oracle_s"], z["oracle_t"], True, cfg)
            As, Bt = al["H_s_aligned"], al["H_t_aligned"]
        elif rec["arm"] == "G8":
            al = align_procrustes(Hs, Ht, z["oracle_s"], z["oracle_t"], False, cfg)
            As, Bt = al["H_s_aligned"], al["H_t_aligned"]
        elif rec["arm"] == "G7":
            al = align_procrustes(Hs, Ht, z["auto_s"], z["auto_t"], False, cfg)
            As, Bt = al["H_s_aligned"], al["H_t_aligned"]
        else:
            As, Bt = center(Hs), center(Ht)
        rr = lt_accuracy(As, Bt, ys, yt, "frozen_common_class", fz)
        md = compute_mdiag(As, Bt, ys, yt)
        recheck.append({"arm": rec["arm"],
                        "lt_abs_diff": abs(rr["LT"] - rec["LT"]),
                        "mdiag_abs_diff": abs(md - rec["Mdiag"]),
                        "mask_sha_equal": rr["mask_sha256"] == rec["mask_sha256"],
                        "n_evaluable_equal": rr["n_evaluable"] == rec["n_evaluable"]})
    write_json(out / "results" / "raw_record_recomputation.json", {"records": recheck})

    if args.hist_v2_csv:
        stat = validate_statistics_chain(
            Path(args.hist_v2_csv), Path(args.hist_t2_csv) if args.hist_t2_csv else Path("/none"), out)
    else:
        stat = {"note": "statistics chain not validated: no read-only historical CSV supplied",
                "inputs": {}, "checks": []}
        write_json(out / "statistics_chain_validation.json", stat)

    manifest = {}
    for p in sorted(out.rglob("*")):
        if p.is_file():
            manifest[str(p.relative_to(out))] = sha256_file(p)
    write_json(out / "sha256_manifest.json", manifest)
    result = {
        "status": "TRIAL_DONE", "batch_id": "UNIFIED_V3_TRIAL",
        "source": args.source, "target": args.target, "seed": int(args.seed),
        "condition": args.condition, "hvg_scope": condition_spec["hvg_scope"],
        "shared_encoder": bool(condition_spec["shared_encoder"]),
        "donor": donor, "device": str(DEVICE), "epochs": trained["epochs"],
        "n_anchors": int(anchor.shape[0]), "H_s_shape": list(H_s.shape),
        "H_t_shape": list(H_t.shape), "latent_sha256": latent_sha,
        "git_commit": ident["commit"], "config_sha256": fp["config_sha256"],
        "raw_records": len(records), "elapsed_sec": round(time.time() - t0, 2),
        "out": str(out),
    }
    write_json(out / "trial_result.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
