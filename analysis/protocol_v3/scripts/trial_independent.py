#!/usr/bin/env python3
"""Unified v3 trial: Table3/S1/S2 independent per-section fit, full chain.

Source and target are fitted separately (no anchors, no cross-section loss).
Alignment and evaluation follow the frozen v3 protocol, with two conditional
ZCA rules recorded side by side because historical implementations differ.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix, save_npz

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "scripts"))

from data import (auto_groups, donor_first_axis, load_no_nan_section,
                  map_labels_for_audit, oracle_groups, preprocess)
from evaluate import (align_procrustes, all_annotated_mask, balanced_accuracy_report,
                      center, conditional_trigger, frozen_common_mask, lt_accuracy,
                      short_labels, transfer_predictions, zca_whiten)
from graph import build_historical_graph, build_stable_graph, compare_graphs
from independent import section_seed, train_independent
from model import DEVICE, prepare_slice
from posthoc_v2 import compute_mdiag
from protocol import config_fingerprint, load_config, sha256_file, write_json
from trial_run import git_identity, permuted_jaccard


def all_annotated_lt(Hs, Ht, ys, yt, layers, cfg):
    pred, _ = transfer_predictions(Hs, Ht, ys)
    meta = all_annotated_mask(yt, layers, cfg)
    idx = meta["indices"]
    pred_s, yt_s = short_labels(pred)[idx], short_labels(yt)[idx]
    ba = balanced_accuracy_report(pred_s, yt_s, layers)
    return {
        "LT": float((pred_s == yt_s).mean()) if len(idx) else None,
        "n_evaluable": int(len(idx)),
        "BA": ba["BA"],
        "meta": meta,
        "ba_report": ba,
    }


def run_single_section_fit(cfg: dict, fp: dict, ident: dict, sid: int, seed: int,
                           out: Path, t0: float) -> None:
    """One of the 36 batch fits; no pair, no alignment, no evaluation records."""
    donor_of = {int(s): d for d, sids in cfg["data"]["donors"].items() for s in sids}
    donor = donor_of[int(sid)]
    raw, raw_ids = load_no_nan_section(cfg["data"]["dlpfc_dir"], sid)
    pre = preprocess(raw, cfg)
    first_sid = int(cfg["spatial_prior"]["donor_first_sections"][donor])
    raw_first, _ = load_no_nan_section(cfg["data"]["dlpfc_dir"], first_sid)
    axis = donor_first_axis(np.asarray(raw_first.obsm["spatial"], dtype=np.float64))
    auto = auto_groups(pre["coords"], axis, cfg)
    oracle = oracle_groups(pre["labels"], cfg)

    gs = build_stable_graph(pre["coords"], pre["expression"], pre["spot_ids"], cfg)
    gh = build_historical_graph(pre["coords"], pre["expression"], cfg)
    gd = out / "graphs" / f"section_{sid}"
    gd.mkdir(parents=True, exist_ok=True)
    save_npz(gd / "A_csr.npz", csr_matrix(gs["A"]))
    np.save(gd / "spot_ids.npy", np.asarray(raw_ids, dtype=str))
    write_json(gd / "metadata.json", {"stats": gs["stats"], "sigma": gs["sigma"],
                                      "graph_config": cfg["graph"]})
    graph_validation = {
        "stable_vs_historical": compare_graphs(gs, gh),
        "permuted_spot_jaccard": permuted_jaccard(
            pre["coords"], pre["expression"], pre["spot_ids"], cfg, seed),
    }
    write_json(out / "graph_validation.json", graph_validation)

    usage = {
        "training_function": "independent.train_independent",
        "training_inputs": ["section_X_pca", "section_A_stable_union", "section_seed", "config"],
        "anchors_used": False, "cross_section_training": False,
        "label_arguments_in_training_call": False,
        "seed_set_before_model_init": True,
        "base_seed": int(seed),
        "section_seed": section_seed(seed, sid),
        "label_access_stage": "evaluation_only",
        "label_audit": map_labels_for_audit(pre["labels"], cfg),
    }
    write_json(out / "training_data_usage.json", usage)

    data = prepare_slice(pre["X_pca"], gs["A"])
    res = train_independent(data, cfg, section_seed(seed, sid))
    H = np.asarray(res["H"], dtype=np.float64)
    path = out / "representations" / f"section_{sid}_seed{seed}_independent.npz"
    np.savez_compressed(path, H=H, y=pre["labels"], coords=pre["coords"],
                        spot_ids=pre["spot_ids"], auto=auto, oracle=oracle,
                        donor_axis=axis,
                        pca_sha256=hashlib.sha256(
                            np.ascontiguousarray(pre["X_pca"]).tobytes()).hexdigest(),
                        graph_sha256=gs["stats"]["adjacency_sha256"],
                        base_seed=int(seed), section_seed=res["seed"],
                        epochs=res["epochs"], cross_section_training=False,
                        anchors_used=False,
                        label_audit=json.dumps(map_labels_for_audit(pre["labels"], cfg)))
    torch.save({"state_dict": res["model"].state_dict(), "section_seed": res["seed"],
                "commit": ident["commit"]}, out / "model" / f"section_{sid}_seed{seed}.pt")
    write_json(out / "model" / f"section_{sid}_loss.json", res["history"])
    latent_sha = sha256_file(path)

    manifest = {str(p.relative_to(out)): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()}
    write_json(out / "sha256_manifest.json", manifest)
    result = {
        "status": "INDEP_FIT_DONE", "batch_id": "UNIFIED_V3_INDEP_BATCH",
        "mode": "single_section_fit", "donor": donor, "section": int(sid),
        "seed": int(seed), "section_seed": section_seed(seed, sid),
        "device": str(DEVICE), "epochs": res["epochs"],
        "section_latent_sha256": {str(sid): latent_sha},
        "graph_sha256": gs["stats"]["adjacency_sha256"],
        "git_commit": ident["commit"], "config_sha256": fp["config_sha256"],
        "elapsed_sec": round(time.time() - t0, 2), "out": str(out),
    }
    write_json(out / "trial_result.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", type=int, default=151507)
    ap.add_argument("--target", type=int, default=151508)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--single-section", action="store_true",
                    help="batch mode: fit one section only; no pair evaluation")
    args = ap.parse_args()

    cfg = load_config(args.config)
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
    write_json(out / "effective_config.json", fp)

    if args.single_section:
        run_single_section_fit(cfg, fp, ident, args.source, args.seed, out, t0)
        return

    donor_of = {int(s): d for d, sids in cfg["data"]["donors"].items() for s in sids}
    donor = donor_of[args.source]
    desc = {}
    for sid in (args.source, args.target):
        raw, ids = load_no_nan_section(cfg["data"]["dlpfc_dir"], sid)
        desc[sid] = {"raw": raw, "raw_ids": ids, "pre": preprocess(raw, cfg)}
    h5ad_sha = {str(sid): sha256_file(Path(cfg["data"]["dlpfc_dir"]) / f"dlpfc_{sid}.h5ad")
                for sid in (args.source, args.target)}

    first_sid = int(cfg["spatial_prior"]["donor_first_sections"][donor])
    raw_first, _ = load_no_nan_section(cfg["data"]["dlpfc_dir"], first_sid)
    axis = donor_first_axis(np.asarray(raw_first.obsm["spatial"], dtype=np.float64))
    auto = {sid: auto_groups(desc[sid]["pre"]["coords"], axis, cfg) for sid in (args.source, args.target)}
    oracle = {sid: oracle_groups(desc[sid]["pre"]["labels"], cfg) for sid in (args.source, args.target)}

    graphs = {}
    graph_validation = {}
    for sid in (args.source, args.target):
        pre = desc[sid]["pre"]
        gs = build_stable_graph(pre["coords"], pre["expression"], pre["spot_ids"], cfg)
        gh = build_historical_graph(pre["coords"], pre["expression"], cfg)
        graphs[sid] = gs
        d = out / "graphs" / f"section_{sid}"
        d.mkdir(parents=True, exist_ok=True)
        save_npz(d / "A_csr.npz", csr_matrix(gs["A"]))
        np.save(d / "spot_ids.npy", np.asarray(desc[sid]["raw_ids"], dtype=str))
        write_json(d / "metadata.json", {"stats": gs["stats"], "sigma": gs["sigma"],
                                         "graph_config": cfg["graph"]})
        graph_validation[f"section_{sid}_stable_vs_historical"] = compare_graphs(gs, gh)
        graph_validation[f"section_{sid}_permuted_spot_jaccard"] = permuted_jaccard(
            pre["coords"], pre["expression"], pre["spot_ids"], cfg, 7 if sid == args.source else 11)

    write_json(out / "graph_validation.json", graph_validation)

    usage = {
        "training_function": "independent.train_independent",
        "training_inputs": ["section_X_pca", "section_A_stable_union", "section_seed", "config"],
        "anchors_used": False, "cross_section_training": False,
        "label_arguments_in_training_call": False,
        "seed_set_before_model_init": True,
        "base_seed": int(args.seed),
        "section_seeds": {str(sid): section_seed(args.seed, sid) for sid in (args.source, args.target)},
        "label_access_stage": "evaluation_only",
    }
    write_json(out / "training_data_usage.json", usage)

    latents = {}
    for sid in (args.source, args.target):
        pre, gs = desc[sid]["pre"], graphs[sid]
        data = prepare_slice(pre["X_pca"], gs["A"])
        res = train_independent(data, cfg, section_seed(args.seed, sid))
        H = np.asarray(res["H"], dtype=np.float64)
        path = out / "representations" / f"section_{sid}_seed{args.seed}_independent.npz"
        np.savez_compressed(path, H=H, y=pre["labels"], coords=pre["coords"],
                            spot_ids=pre["spot_ids"], auto=auto[sid], oracle=oracle[sid],
                            donor_axis=axis, pca_sha256=hashlib.sha256(
                                np.ascontiguousarray(pre["X_pca"]).tobytes()).hexdigest(),
                            graph_sha256=gs["stats"]["adjacency_sha256"],
                            base_seed=args.seed, section_seed=res["seed"],
                            epochs=res["epochs"], cross_section_training=False,
                            anchors_used=False)
        torch.save({"state_dict": res["model"].state_dict(), "section_seed": res["seed"],
                    "commit": ident["commit"]}, out / "model" / f"section_{sid}_seed{args.seed}.pt")
        write_json(out / "model" / f"section_{sid}_loss.json", res["history"])
        latents[sid] = {"H": H, "y": pre["labels"], "path": path,
                        "sha256": sha256_file(path), "seed": res["seed"]}

    Hs, Ht = latents[args.source]["H"], latents[args.target]["H"]
    ys, yt = latents[args.source]["y"], latents[args.target]["y"]
    frozen = frozen_common_mask(ys, yt)
    layers = cfg["alignment"]["oracle_class_order"]
    frozen_meta = {
        "classes": frozen["classes"], "sha256": frozen["sha256"],
        "n_target_spots": len(yt), "n_evaluable": len(frozen["indices"]),
        "definition": cfg["evaluation"]["frozen_mask_definition"],
        "class_counts": {c: int(np.sum(short_labels(yt)[frozen["indices"]] == c))
                         for c in frozen["classes"]},
        "ba_class_set": layers,
        "ba_missing_class_policy": cfg["evaluation"]["ba_missing_class_policy"],
        "label_audit_source": map_labels_for_audit(ys, cfg),
        "label_audit_target": map_labels_for_audit(yt, cfg),
    }
    write_json(out / "masks" / "frozen_common_class.json", frozen_meta)
    np.save(out / "masks" / "frozen_common_class_indices.npy", frozen["indices"])
    legacy_meta = all_annotated_mask(yt, layers, cfg)
    write_json(out / "masks" / "legacy_all_annotated.json", legacy_meta)
    np.save(out / "masks" / "legacy_all_annotated_indices.npy", legacy_meta["indices"])

    tau = float(cfg["experiments"]["table3_table_s1_s2"]["conditional_tau"])
    trig = {
        "single_slice_vs_identity": conditional_trigger(Hs, Ht, tau, "single_slice_vs_identity"),
        "inter_slice": conditional_trigger(Hs, Ht, tau, "inter_slice"),
    }
    write_json(out / "results" / "conditional_zca_trigger.json", trig)
    arms = [
        ("B", False, "none", "baseline"),
        ("N", False, "never", "no_zca"),
        ("C_v3", trig["inter_slice"]["active"], "inter_slice", "conditional_zca"),
        ("C_control", trig["single_slice_vs_identity"]["active"],
         "single_slice_vs_identity", "conditional_zca_control"),
        ("A", True, "always", "always_zca"),
    ]
    records = []
    for arm, use_zca, rule, role in arms:
        group_names = ("none",) if arm == "B" else ("oracle", "auto")
        for gname in group_names:
            if arm == "B":
                As, Bt = center(Hs), center(Ht)
                al = {"common_groups": 0, "rank": 0}
            else:
                gs, gt = (oracle[args.source], oracle[args.target]) if gname == "oracle" \
                    else (auto[args.source], auto[args.target])
                al = align_procrustes(Hs, Ht, gs, gt, use_zca, cfg)
                As, Bt = al["H_s_aligned"], al["H_t_aligned"]
            lt = lt_accuracy(As, Bt, ys, yt, "frozen_common_class", frozen)
            legacy = all_annotated_lt(As, Bt, ys, yt, layers, cfg)
            frozen_ba = balanced_accuracy_report(
                short_labels(lt["pred"])[frozen["indices"]],
                short_labels(yt)[frozen["indices"]], layers)
            records.append({
                "batch_id": "UNIFIED_V3_INDEP_TRIAL", "table_scope": "Table3_S1_S2",
                "donor": donor, "pair_id": f"{args.source}_to_{args.target}",
                "source": args.source, "target": args.target, "seed": int(args.seed),
                "condition": "independent_fit", "arm": arm, "group_rule": gname,
                "zca": bool(use_zca), "conditional_rule": rule,
                "direction": cfg["evaluation"]["direction"],
                "mask_rule": "frozen_common_class", "LT": lt["LT"],
                "n_evaluable": lt["n_evaluable"], "mask_sha256": lt["mask_sha256"],
                "Mdiag": compute_mdiag(As, Bt, ys, yt),
                "legacy_all_annotated_LT": legacy["LT"],
                "legacy_all_annotated_BA": legacy["BA"],
                "legacy_all_annotated_n": legacy["n_evaluable"],
                "legacy_all_annotated_mask_sha256": legacy["meta"]["sha256"],
                "legacy_all_annotated_class_counts": json.dumps(legacy["meta"]["class_counts"]),
                "legacy_all_annotated_missing_classes": json.dumps(legacy["meta"]["missing_classes"]),
                "legacy_all_annotated_unmapped_labels": json.dumps(legacy["meta"]["unmapped_labels"]),
                "frozen_BA": frozen_ba["BA"],
                "frozen_class_counts": json.dumps(frozen_meta["class_counts"]),
                "ba_class_set": json.dumps(layers),
                "ba_missing_class_policy": cfg["evaluation"]["ba_missing_class_policy"],
                "ba_present_classes_legacy": json.dumps(legacy["ba_report"]["present_classes"]),
                "ba_missing_classes_legacy": json.dumps(legacy["ba_report"]["missing_classes"]),
                "ba_per_class_recall_legacy": json.dumps(legacy["ba_report"]["per_class_recall"]),
                "ba_present_classes_frozen": json.dumps(frozen_ba["present_classes"]),
                "ba_missing_classes_frozen": json.dumps(frozen_ba["missing_classes"]),
                "ba_per_class_recall_frozen": json.dumps(frozen_ba["per_class_recall"]),
                "common_groups": al["common_groups"], "rank": al["rank"],
                "latent_source_sha256": latents[args.source]["sha256"],
                "latent_target_sha256": latents[args.target]["sha256"],
                "graph_source_sha256": graphs[args.source]["stats"]["adjacency_sha256"],
                "graph_target_sha256": graphs[args.target]["stats"]["adjacency_sha256"],
                "config_sha256": fp["config_sha256"], "git_commit": ident["commit"],
                "h5ad_source_sha256": h5ad_sha[str(args.source)],
                "h5ad_target_sha256": h5ad_sha[str(args.target)],
            })
    cols = list(records[0].keys())
    with (out / "results" / "trial_raw_records.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(records)

    recheck = []
    for rec in records:
        zs = np.load(latents[args.source]["path"], allow_pickle=True)
        zt = np.load(latents[args.target]["path"], allow_pickle=True)
        if rec["arm"] == "B":
            As, Bt = center(np.asarray(zs["H"], float)), center(np.asarray(zt["H"], float))
        else:
            al = align_procrustes(np.asarray(zs["H"], float), np.asarray(zt["H"], float),
                                  oracle[args.source] if rec["group_rule"] == "oracle" else auto[args.source],
                                  oracle[args.target] if rec["group_rule"] == "oracle" else auto[args.target],
                                  bool(rec["zca"]), cfg)
            As, Bt = al["H_s_aligned"], al["H_t_aligned"]
        fz = frozen_common_mask(zs["y"], zt["y"])
        rr = lt_accuracy(As, Bt, zs["y"], zt["y"], "frozen_common_class", fz)
        legacy_rr = all_annotated_lt(As, Bt, zs["y"], zt["y"], layers, cfg)
        frozen_ba_rr = balanced_accuracy_report(
            short_labels(rr["pred"])[fz["indices"]],
            short_labels(zt["y"])[fz["indices"]], layers)
        recheck.append({"arm": rec["arm"], "group": rec["group_rule"],
                        "lt_abs_diff": abs(rr["LT"] - rec["LT"]),
                        "mdiag_abs_diff": abs(compute_mdiag(As, Bt, zs["y"], zt["y"]) - rec["Mdiag"]),
                        "mask_sha_equal": rr["mask_sha256"] == rec["mask_sha256"],
                        "n_evaluable_equal": rr["n_evaluable"] == rec["n_evaluable"],
                        "legacy_lt_abs_diff": abs(legacy_rr["LT"] - rec["legacy_all_annotated_LT"]),
                        "legacy_ba_abs_diff": abs(legacy_rr["BA"] - rec["legacy_all_annotated_BA"]),
                        "legacy_mask_sha_equal": legacy_rr["meta"]["sha256"] ==
                                                 rec["legacy_all_annotated_mask_sha256"],
                        "legacy_n_equal": legacy_rr["n_evaluable"] == rec["legacy_all_annotated_n"],
                        "frozen_ba_abs_diff": abs(frozen_ba_rr["BA"] - rec["frozen_BA"])})
    write_json(out / "results" / "raw_record_recomputation.json", {"records": recheck})

    manifest = {str(p.relative_to(out)): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()}
    write_json(out / "sha256_manifest.json", manifest)
    result = {
        "status": "INDEP_TRIAL_DONE", "batch_id": "UNIFIED_V3_INDEP_TRIAL",
        "source": args.source, "target": args.target, "seed": int(args.seed), "donor": donor,
        "device": str(DEVICE), "epochs": cfg["pilot"]["epochs"],
        "section_seeds": usage["section_seeds"],
        "section_latent_sha256": {str(sid): latents[sid]["sha256"] for sid in (args.source, args.target)},
        "git_commit": ident["commit"], "config_sha256": fp["config_sha256"],
        "raw_records": len(records), "elapsed_sec": round(time.time() - t0, 2), "out": str(out),
    }
    write_json(out / "trial_result.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
