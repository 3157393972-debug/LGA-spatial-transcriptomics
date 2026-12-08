"""Full 27-group training for protocol v2.

Trains the remaining 26 (pair, seed) groups on the SAME frozen code/config as the
approved single-pair pilot, and reuses the pilot group's assets without retraining.
Every operation value comes from config/primary_protocol_v2.yaml. The six validated
modules (data/evaluate/graph/model/protocol/run_pilot) are imported unchanged.

Outputs, one directory per group under cfg['output']['full_root']:
  representations/<src>_to_<tgt>_seed<seed>.npz, graphs/, masks/, perturbations/,
  model/, effective_config.json, graph_validation.json, run_validation.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix, save_npz

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from data import auto_groups, donor_first_axis, load_no_nan_section, oracle_groups, preprocess
from evaluate import frozen_common_mask, orthogonality_error, orthogonal_rotations
from graph import (build_historical_graph, build_stable_graph, compare_graphs,
                   validate_permutation_invariance)
from model import DEVICE, generate_anchors_mnn, prepare_slice, train_paired
from protocol import config_fingerprint, load_config, sha256_file, write_json


def save_graph_bundle(path: Path, graph: dict, spot_ids: np.ndarray, cfg: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    save_npz(path / "A_csr.npz", csr_matrix(graph["A"]))
    np.save(path / "spot_ids.npy", np.asarray(spot_ids, dtype=str))
    write_json(path / "metadata.json", {
        "stats": graph["stats"], "sigma": graph["sigma"], "graph_config": cfg["graph"],
    })


def build_group(cfg: dict, args, src: int, tgt: int, seed: int, out: Path) -> dict:
    """Train one (pair, seed) group and persist all frozen assets."""
    for sub in ("", "graphs", "representations", "masks", "perturbations", "model", "results"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    code_files = sorted(Path(args.code_dir).glob("src/*.py")) + [Path(args.config)]
    fp = config_fingerprint(cfg, args.config, code_files)
    fp["group_output_root"] = str(out)
    fp["full_root"] = str(args.full_root)
    write_json(out / "effective_config.json", fp)

    donor_of = {}
    for donor, sids in cfg["data"]["donors"].items():
        for sid in sids:
            donor_of[int(sid)] = donor
    donor = donor_of[src]

    raw_s, _ = load_no_nan_section(cfg["data"]["dlpfc_dir"], src)
    raw_t, _ = load_no_nan_section(cfg["data"]["dlpfc_dir"], tgt)
    first_sid = int(cfg["spatial_prior"]["donor_first_sections"][donor])
    raw_first, _ = load_no_nan_section(cfg["data"]["dlpfc_dir"], first_sid)
    axis = donor_first_axis(np.asarray(raw_first.obsm["spatial"], dtype=np.float64))

    ds, dt = preprocess(raw_s, cfg), preprocess(raw_t, cfg)
    y_s, y_t = ds["labels"], dt["labels"]
    auto_s = auto_groups(ds["coords"], axis, cfg)
    auto_t = auto_groups(dt["coords"], axis, cfg)
    oracle_s = oracle_groups(y_s, cfg)
    oracle_t = oracle_groups(y_t, cfg)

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

    data_s = prepare_slice(ds["X_pca"], gs_stable["A"])
    data_t = prepare_slice(dt["X_pca"], gt_stable["A"])
    anchor = generate_anchors_mnn(data_s, data_t, cfg)
    trained = train_paired(data_s, data_t, anchor, cfg, seed)
    H_s, H_t = trained["H_s"], trained["H_t"]

    if cfg["output"]["save_model_weights"]:
        torch.save({"state_dict": trained["model"].state_dict(),
                    "config": cfg, "seed": seed, "epochs": trained["epochs"]},
                   out / "model" / f"paired_graphsage_seed{seed}.pt")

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
                            Q=Qs, seed=int(cfg["perturbation"]["rotation_seed"]
                                           * cfg["perturbation"]["rotation_seed_multiplier"]),
                            orthogonality_error=np.array([orthogonality_error(q) for q in Qs]))

    validation = {
        "donor": donor, "source": src, "target": tgt, "seed": int(seed),
        "device": str(DEVICE), "epochs": trained["epochs"],
        "n_anchors": int(anchor.shape[0]),
        "H_s_shape": list(H_s.shape), "H_t_shape": list(H_t.shape),
        "finite_representations": bool(np.isfinite(H_s).all() and np.isfinite(H_t).all()),
        "n_rotations": len(Qs),
        "max_orthogonality_error": max(orthogonality_error(q) for q in Qs),
        "frozen_mask_sha256": frozen["sha256"],
        "frozen_mask_classes": frozen["classes"],
        "sigma_source": gs_stable["sigma"], "sigma_target": gt_stable["sigma"],
        "graph_source_stats": gs_stable["stats"], "graph_target_stats": gt_stable["stats"],
    }
    write_json(out / "run_validation.json", validation)

    manifest = {}
    for p in sorted(out.rglob("*")):
        if p.is_file():
            manifest[str(p.relative_to(out))] = sha256_file(p)
    write_json(out / "sha256_manifest.json", manifest)
    return validation


def pairs_from_config(cfg: dict) -> list[tuple[str, int, int]]:
    out = []
    for donor, sids in cfg["data"]["donors"].items():
        sids = [int(s) for s in sids]
        for a, b in zip(sids[:-1], sids[1:]):   # AB, BC, CD
            out.append((donor, a, b))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--code-dir", required=True)
    parser.add_argument("--full-root", required=True)
    parser.add_argument("--only", default="", help="optional donor name to restrict this run")
    args = parser.parse_args()

    cfg = load_config(args.config)
    full_root = Path(args.full_root)
    full_root.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in cfg["graphsage"]["seeds"]]
    pairs = pairs_from_config(cfg)
    pilot_src = int(cfg["pilot"]["source"])
    pilot_tgt = int(cfg["pilot"]["target"])
    pilot_seed = int(cfg["pilot"]["seed"])
    pilot_asset = Path(cfg["output"]["root"])

    log = []
    for donor, src, tgt in pairs:
        if args.only and donor != args.only:
            continue
        for seed in seeds:
            gname = f"{donor}_{src}_to_{tgt}_seed{seed}"
            out = full_root / gname
            vpath = out / "run_validation.json"
            if vpath.exists():
                print(f"SKIP {gname} (already complete)", flush=True)
                log.append({"group": gname, "status": "reused_existing"})
                continue
            if (src, tgt, seed) == (pilot_src, pilot_tgt, pilot_seed):
                if not pilot_asset.exists():
                    raise FileNotFoundError(f"pilot assets missing: {pilot_asset}")
                # Reuse approved pilot assets verbatim; no retraining.
                if out.exists():
                    shutil.rmtree(out)
                shutil.copytree(pilot_asset, out)
                print(f"REUSE {gname} from approved pilot (no retrain)", flush=True)
                log.append({"group": gname, "status": "reused_pilot_no_retrain"})
                continue
            print(f"TRAIN {gname} ...", flush=True)
            val = build_group(cfg, args, src, tgt, seed, out)
            print(f"DONE {gname}: {val['H_s_shape']} / {val['H_t_shape']}", flush=True)
            log.append({"group": gname, "status": "trained", "validation": val})

    write_json(full_root / "full_run_progress.json", {"config": args.config, "groups": log})
    print(json.dumps({"status": "FULL_TRAIN_DONE", "n_groups_logged": len(log)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
