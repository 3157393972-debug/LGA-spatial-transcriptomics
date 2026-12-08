"""Data loading, preprocessing, donor-first axis and group assignment."""
from __future__ import annotations

import numpy as np
import scanpy as sc
from scipy.spatial import ConvexHull


LAYER_RAW_TO_SHORT = {
    "Layer_1": "L1", "Layer_2": "L2", "Layer_3": "L3", "Layer_4": "L4",
    "Layer_5": "L5", "Layer_6": "L6", "WM": "WM",
}


def load_no_nan_section(data_dir: str | int, sid: int) -> tuple[object, np.ndarray]:
    import os
    path = os.path.join(str(data_dir), f"dlpfc_{sid}.h5ad")
    ad = sc.read_h5ad(path)
    mask = ~ad.obs["layer_guess_reordered"].isna()
    ad = ad[mask].copy()
    spot_ids = np.asarray(ad.obs_names.astype(str))
    return ad, spot_ids


def preprocess(adata, cfg: dict):
    p = cfg["preprocessing"]
    a = adata.copy()
    sc.pp.filter_genes(a, min_cells=int(p["min_cells"]))
    sc.pp.filter_cells(a, min_genes=int(p["min_genes"]))
    if a.n_vars > int(p["hvg"]):
        sc.pp.highly_variable_genes(a, n_top_genes=int(p["hvg"]), flavor=p["hvg_flavor"])
        a = a[:, a.var["highly_variable"]].copy()
    sc.pp.normalize_total(a, target_sum=float(p["normalize_target_sum"]))
    if p["log1p"]:
        sc.pp.log1p(a)
    if p["scale"]:
        sc.pp.scale(a)
    sc.tl.pca(a, n_comps=int(p["pca"]), random_state=int(p["pca_seed"]))
    expression = a.X.toarray() if hasattr(a.X, "toarray") else np.asarray(a.X)
    coords = np.asarray(a.obsm["spatial"], dtype=np.float64)
    labels = np.asarray(a.obs["layer_guess_reordered"].astype(str))
    spot_ids = np.asarray(a.obs_names.astype(str))
    x_pca = np.asarray(a.obsm["X_pca"], dtype=np.float32)
    return {
        "adata": a, "expression": expression, "coords": coords,
        "labels": labels, "spot_ids": spot_ids, "X_pca": x_pca,
    }


def donor_first_axis(coords: np.ndarray) -> np.ndarray:
    hull = ConvexHull(coords)
    vertices = coords[hull.vertices]
    center = coords.mean(axis=0)
    d = vertices[np.argmax(np.linalg.norm(vertices - center, axis=1))] - center
    return d / (np.linalg.norm(d) + 1e-8)


def auto_groups(coords: np.ndarray, axis: np.ndarray, cfg: dict) -> np.ndarray:
    k = int(cfg["spatial_prior"]["auto_K"])
    if cfg["spatial_prior"]["binning"] != "equal_width":
        raise ValueError("only equal_width binning is supported")
    depth = np.asarray(coords) @ axis
    depth = (depth - depth.min()) / (np.ptp(depth) + 1e-8)
    edges = np.linspace(0, 1, k + 1)[1:-1]
    return np.digitize(depth, edges)


def oracle_groups(labels: np.ndarray, cfg: dict) -> np.ndarray:
    order = cfg["alignment"]["oracle_class_order"]
    short_to_idx = {str(v): i for i, v in enumerate(order)}
    out = []
    for raw in labels:
        mapped = LAYER_RAW_TO_SHORT.get(str(raw), str(raw))
        if mapped not in short_to_idx:
            raise ValueError(f"unmapped oracle label: {raw}")
        out.append(short_to_idx[mapped])
    return np.asarray(out, dtype=int)
