"""Single-pair pilot for protocol v2. All operational values come from config."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix, save_npz

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from data import auto_groups, donor_first_axis, load_no_nan_section, oracle_groups, preprocess
from evaluate import (align_procrustes, frozen_common_mask, lt_accuracy,
                      orthogonality_error, orthogonal_rotations, probe_accuracy)
from graph import (build_historical_graph, build_stable_graph, compare_graphs,
                   validate_permutation_invariance)
from model import generate_anchors_mnn, prepare_slice, train_paired, DEVICE
from protocol import config_fingerprint, load_config, sha256_file, write_json


MASK_RULES = ["prediction_dependent", "frozen_common_class"]
ARMS = {
    "P1": (True, "prediction_dependent", "historical_downstream_control"),
    "P2": (True, "frozen_common_class", "mask_only_change"),
    "P3": (False, "prediction_dependent", "zca_removed_only"),
    "P4": (False, "frozen_common_class", "new_formal_protocol"),
}


def save_graph_bundle(path: Path, graph: dict, spot_ids: np.ndarray, cfg: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    save_npz(path / "A_csr.npz", csr_matrix(graph["A"]))
    np.save(path / "spot_ids.npy", np.asarray(spot_ids, dtype=str))
    write_json(path / "metadata.json", {
        "stats": graph["stats"],
        "sigma": graph["sigma"],
        "graph_config": cfg["graph"],
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--code-dir", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    out = Path(cfg["output"]["root"])
    for sub in ("", "graphs", "representations", "masks", "perturbations", "model", "results"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    src, tgt = int(cfg["pilot"]["source"]), int(cfg["pilot"]["target"])
    seed = int(cfg["pilot"]["seed"])

    code_files = sorted(Path(args.code_dir).glob("src/*.py")) + [Path(args.config)]
    write_json(out / "effective_config.json",
               config_fingerprint(cfg, args.config, code_files))

    # ---- data and donor-first axis ----
    raw_s, _ = load_no_nan_section(cfg["data"]["dlpfc_dir"], src)
    raw_t, _ = load_no_nan_section(cfg["data"]["dlpfc_dir"], tgt)
    first_sid = cfg["spatial_prior"]["donor_first_sections"]["D1"]
    raw_first, _ = load_no_nan_section(cfg["data"]["dlpfc_dir"], int(first_sid))
    axis = donor_first_axis(np.asarray(raw_first.obsm["spatial"], dtype=np.float64))
    ds, dt = preprocess(raw_s, cfg), preprocess(raw_t, cfg)
    y_s, y_t = ds["labels"], dt["labels"]
    auto_s = auto_groups(ds["coords"], axis, cfg)
    auto_t = auto_groups(dt["coords"], axis, cfg)
    oracle_s = oracle_groups(y_s, cfg)
    oracle_t = oracle_groups(y_t, cfg)

    # ---- graphs ----
    gs_stable = build_stable_graph(ds["coords"], ds["expression"], ds["spot_ids"], cfg)
    gt_stable = build_stable_graph(dt["coords"], dt["expression"], dt["spot_ids"], cfg)
    gs_hist = build_historical_graph(ds["coords"], ds["expression"], cfg)
    gt_hist = build_historical_graph(dt["coords"], dt["expression"], cfg)
    graph_validation = {
        "source_stable_vs_historical": compare_graphs(gs_stable, gs_hist),
        "target_stable_vs_historical": compare_graphs(gt_stable, gt_hist),
        "source_permutation": validate_permutation_invariance(
            ds["coords"], ds["expression"], ds["spot_ids"], cfg, seed=7),
        "target_permutation": validate_permutation_invariance(
            dt["coords"], dt["expression"], dt["spot_ids"], cfg, seed=11),
    }
    write_json(out / "graph_validation.json", graph_validation)
    if cfg["output"]["save_graph"]:
        save_graph_bundle(out / "graphs" / f"section_{src}", gs_stable, ds["spot_ids"], cfg)
        save_graph_bundle(out / "graphs" / f"section_{tgt}", gt_stable, dt["spot_ids"], cfg)

    # ---- training ----
    data_s = prepare_slice(ds["X_pca"], gs_stable["A"])
    data_t = prepare_slice(dt["X_pca"], gt_stable["A"])
    anchor = generate_anchors_mnn(data_s, data_t, cfg)
    trained = train_paired(data_s, data_t, anchor, cfg, seed)
    H_s, H_t = trained["H_s"], trained["H_t"]

    if cfg["output"]["save_model_weights"]:
        torch.save({"state_dict": trained["model"].state_dict(),
                    "config": cfg, "seed": seed, "epochs": trained["epochs"]},
                   out / "model" / "paired_graphsage_seed42.pt")

    frozen = frozen_common_mask(y_s, y_t)
    Qs = orthogonal_rotations(H_s.shape[1], cfg)
    repr_path = out / "representations" / f"{src}_to_{tgt}_seed{seed}.npz"
    np.savez_compressed(
        repr_path,
        H_s=H_s, H_t=H_t, X_pca_s=ds["X_pca"], X_pca_t=dt["X_pca"],
        y_s=y_s, y_t=y_t, coords_s=ds["coords"], coords_t=dt["coords"],
        spot_ids_s=ds["spot_ids"], spot_ids_t=dt["spot_ids"],
        auto_s=auto_s, auto_t=auto_t, oracle_s=oracle_s, oracle_t=oracle_t,
        donor_axis=axis,
    )
    if cfg["output"]["save_mask"]:
        np.save(out / "masks" / "frozen_common_class_indices.npy", frozen["indices"])
        write_json(out / "masks" / "frozen_common_class.json", {
            "classes": frozen["classes"], "sha256": frozen["sha256"],
            "n_target_spots": len(y_t), "n_evaluable": len(frozen["indices"]),
            "definition": cfg["evaluation"]["frozen_mask_definition"],
        })
    if cfg["output"]["save_rotations"]:
        np.savez_compressed(out / "perturbations" / "source_rotations.npz",
                            Q=Qs, seed=seed,
                            orthogonality_error=np.array([orthogonality_error(q) for q in Qs]))

    # ---- scores ----
    rows: list[dict] = []
    probe_orig = probe_accuracy(H_s, y_s, seed)
    for rule in MASK_RULES:
        res = lt_accuracy(H_s, H_t, y_s, y_t, rule, frozen)
        rows.append({
            "rotation_id": 0, "arm": "baseline", "alignment": "none", "group": "none",
            "mask_rule": rule, "LT": res["LT"], "n_evaluable": res["n_evaluable"],
            "mask_sha256": res["mask_sha256"], "probe": probe_orig,
            "common_groups": None, "rank": None,
        })

    probes = [probe_accuracy(H_s @ q, y_s, seed) for q in Qs]
    for rid, q in enumerate(Qs, start=1):
        Hs_rot = H_s @ q
        for rule in MASK_RULES:
            res = lt_accuracy(Hs_rot, H_t, y_s, y_t, rule, frozen)
            rows.append({
                "rotation_id": rid, "arm": "baseline", "alignment": "none", "group": "none",
                "mask_rule": rule, "LT": res["LT"], "n_evaluable": res["n_evaluable"],
                "mask_sha256": res["mask_sha256"], "probe": probes[rid - 1],
                "common_groups": None, "rank": None,
            })
        for arm_id, (use_zca, _rule, _desc) in ARMS.items():
            for gname, gs, gt in (("oracle", oracle_s, oracle_t), ("auto", auto_s, auto_t)):
                aligned = align_procrustes(Hs_rot, H_t, gs, gt, use_zca, cfg)
                for rule in MASK_RULES:
                    res = lt_accuracy(aligned["H_s_aligned"], aligned["H_t_aligned"],
                                      y_s, y_t, rule, frozen)
                    rows.append({
                        "rotation_id": rid, "arm": arm_id, "alignment": "zca_svd" if use_zca else "centered_svd",
                        "group": gname, "mask_rule": rule, "LT": res["LT"],
                        "n_evaluable": res["n_evaluable"], "mask_sha256": res["mask_sha256"],
                        "probe": probes[rid - 1], "common_groups": aligned["common_groups"],
                        "rank": aligned["rank"],
                    })

    long_path = out / "pilot_long.csv"
    with long_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    validation = {
        "device": str(DEVICE),
        "epochs": trained["epochs"],
        "n_anchors": int(anchor.shape[0]),
        "H_s_shape": list(H_s.shape),
        "H_t_shape": list(H_t.shape),
        "finite_representations": bool(np.isfinite(H_s).all() and np.isfinite(H_t).all()),
        "n_rotations": len(Qs),
        "max_orthogonality_error": max(orthogonality_error(q) for q in Qs),
        "probe_original": probe_orig,
        "probe_rotated_min": min(probes),
        "probe_rotated_max": max(probes),
        "probe_max_abs_diff": float(max(abs(p - probe_orig) for p in probes)),
        "frozen_mask_sha256": frozen["sha256"],
        "frozen_mask_classes": frozen["classes"],
        "n_long_rows": len(rows),
    }
    write_json(out / "run_validation.json", validation)

    manifest = {}
    for p in sorted(out.rglob("*")):
        if p.is_file():
            manifest[str(p.relative_to(out))] = sha256_file(p)
    write_json(out / "sha256_manifest.json", manifest)
    print(json.dumps({
        "status": "PILOT_DONE",
        "output": str(out),
        "long_rows": len(rows),
        "validation": validation,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
