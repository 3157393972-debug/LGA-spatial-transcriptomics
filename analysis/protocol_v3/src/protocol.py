"""Load and validate the single v2 protocol configuration."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import yaml


REQUIRED = {
    "protocol": ["name", "version", "changes_from_v1"],
    "data": ["dlpfc_dir", "donors", "pair_rule"],
    "pilot": ["source", "target", "seed", "epochs"],
    "preprocessing": ["hvg", "pca", "hvg_flavor", "min_cells", "min_genes",
                      "normalize_target_sum", "log1p", "scale", "pca_seed"],
    "graphsage": ["training", "shared_encoder", "input_dim", "hidden_dim", "output_dim",
                  "n_communities", "temperature", "lambda_anchor", "lambda_domain",
                  "lambda_community", "lambda_laplacian", "lambda_entropy", "lambda_balance",
                  "lambda_cst_entropy", "lambda_mu_align", "lr", "weight_decay", "grad_clip",
                  "n_epochs", "seeds", "confidence_mask_threshold"],
    "mnn": ["k_nn", "top_pct", "min_anchors"],
    "graph": ["rule", "k", "tie_break", "distance", "bandwidth", "kernel",
              "self_loops_in_normalization", "symmetric_reduction", "preserve_historical_edge_weight"],
    "spatial_prior": ["axis", "donor_first_sections", "auto_K", "binning"],
    "alignment": ["default", "zca_ablation", "zca_epsilon", "completion", "svd_full_matrices",
                  "group_rule_oracle", "oracle_class_order", "group_rule_auto"],
    "evaluation": ["direction", "transfer_kernel", "primary_lt_mask", "reported_lt_masks",
                   "frozen_mask_definition", "mask_frozen_before_perturbation"],
    "perturbation": ["object", "n_rotations", "matrix", "rng", "rotation_seed",
                     "rotation_seed_multiplier"],
    "output": ["root", "save_model_weights", "save_graph", "save_rotations", "save_mask"],
}


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_config(path: str | Path) -> dict:
    p = Path(path)
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    missing = []
    for section, keys in REQUIRED.items():
        if section not in cfg:
            missing.append(section)
            continue
        for key in keys:
            if key not in cfg[section]:
                missing.append(f"{section}.{key}")
    if missing:
        raise KeyError(f"config missing required keys: {missing}")
    return cfg


def config_fingerprint(cfg: dict, config_path: str | Path, code_paths: list[str | Path]) -> dict:
    return {
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "code_sha256": {str(p): sha256_file(p) for p in code_paths},
        "effective_config": cfg,
    }


def _json_default(obj):
    """Minimal ndarray/scalar support for metadata JSON; no scientific change."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def write_json(path: str | Path, payload: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False,
                            default=_json_default), encoding="utf-8")

