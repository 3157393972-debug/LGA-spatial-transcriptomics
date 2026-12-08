"""Symmetric union-kNN graph with stable spot-ID tie-breaking."""
from __future__ import annotations

import hashlib

import numpy as np
from scipy.sparse import csgraph
from scipy.spatial.distance import cdist
from scipy.stats import rankdata


def _expr_similarity(expression: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Spearman similarity via average ranks + Pearson on ranks."""
    r = rankdata(np.asarray(expression, dtype=np.float64), axis=1)
    r = r - r.mean(axis=1, keepdims=True)
    n = np.linalg.norm(r, axis=1)
    n[n == 0] = 1.0
    return r / n[:, None], n


def _stable_knn_mask(coords: np.ndarray, spot_ids: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Directed kNN; equal-distance ties broken by lexicographic spot ID."""
    ids = np.asarray(spot_ids).astype(str)
    n = len(ids)
    id_order = np.argsort(ids, kind="stable")           # columns sorted by stable spot ID
    coords_sorted = np.asarray(coords, dtype=np.float64)[id_order]
    d = cdist(coords_sorted, coords_sorted)
    np.fill_diagonal(d, np.inf)
    # stable argsort keeps equal-distance columns in spot-ID order
    nn = np.argsort(d, axis=1, kind="stable")[:, :k]
    mask = np.zeros((n, n), dtype=bool)
    mask[id_order[:, None], id_order[nn]] = True
    nn_dist = d[np.arange(n)[:, None], nn]
    return mask, nn_dist[nn_dist < np.inf]


def _weights_from_edges(i: np.ndarray, j: np.ndarray, coords: np.ndarray,
                        r: np.ndarray, sigma: float) -> np.ndarray:
    d = np.linalg.norm(np.asarray(coords, dtype=np.float64)[i]
                       - np.asarray(coords, dtype=np.float64)[j], axis=1)
    spatial = np.exp(-(d ** 2) / (2.0 * sigma ** 2))
    corr = np.sum(r[i] * r[j], axis=1)
    corr = np.clip(corr, -1.0, 1.0)
    expr_sim = 0.5 * (1.0 + corr)
    return spatial * expr_sim


def _stats(A: np.ndarray, sigma: float) -> dict:
    n = A.shape[0]
    degree = A.sum(axis=1)
    n_components, labels = csgraph.connected_components(csgraph.csgraph_from_dense(A > 0), directed=False)
    sizes = np.bincount(labels)
    return {
        "n_nodes": int(n),
        "sigma": float(sigma),
        "directed_edges": int(np.count_nonzero(A > 0)),
        "undirected_edges": int(np.count_nonzero(np.triu(A > 0, 1))),
        "isolated_nodes": int(np.count_nonzero(degree == 0)),
        "connected_components": int(n_components),
        "largest_component_fraction": float(sizes.max() / n),
        "adjacency_sha256": hashlib.sha256(np.ascontiguousarray(A).tobytes()).hexdigest(),
    }


def build_stable_graph(coords: np.ndarray, expression: np.ndarray, spot_ids: np.ndarray,
                       cfg: dict) -> dict:
    k = int(cfg["graph"]["k"])
    knn_mask, nn_dist = _stable_knn_mask(coords, spot_ids, k)
    if nn_dist.size == 0:
        raise ValueError("no nonzero neighbor distances")
    sigma = float(np.median(nn_dist))
    union_mask = knn_mask | knn_mask.T
    i, j = np.nonzero(np.triu(union_mask, 1))
    r, _ = _expr_similarity(expression)
    base_w = _weights_from_edges(i, j, coords, r, sigma)
    # Historical symmetrisation halves a single-direction edge and keeps a mutual edge whole.
    coeff = 0.5 * (knn_mask[i, j].astype(float) + knn_mask[j, i].astype(float))
    w = coeff * base_w
    A = np.zeros((len(coords), len(coords)), dtype=np.float64)
    A[i, j] = w
    A[j, i] = w
    return {
        "A": A,
        "sigma": sigma,
        "knn_mask": knn_mask,
        "union_mask": union_mask,
        "stats": _stats(A, sigma),
    }


def build_historical_graph(coords: np.ndarray, expression: np.ndarray, cfg: dict) -> dict:
    """Exact run_rotation.py:200-223 edge/weight rule, no stable ID tie-break."""
    from sklearn.neighbors import kneighbors_graph

    k = int(cfg["graph"]["k"])
    coords = np.asarray(coords, dtype=np.float64)
    adj = kneighbors_graph(coords, k, mode="distance", include_self=False).tocsr()
    dist = adj.toarray()
    nonzero = dist[dist > 0]
    sigma = float(np.median(nonzero)) if nonzero.size else 1.0
    spatial = np.exp(-(dist ** 2) / (2.0 * sigma ** 2))
    spatial[dist == 0] = 0.0
    rows, cols = np.nonzero(spatial)
    r, _ = _expr_similarity(expression)
    expr_sim = np.clip(np.sum(r[rows] * r[cols], axis=1), -1.0, 1.0)
    expr_sim = 0.5 * (1.0 + expr_sim)
    A = np.zeros_like(dist)
    A[rows, cols] = spatial[rows, cols] * expr_sim
    A = np.maximum(A, 0.0)
    A = 0.5 * (A + A.T)
    return {"A": A, "sigma": sigma, "stats": _stats(A, sigma)}


def compare_graphs(stable: dict, historical: dict) -> dict:
    A, Ah = stable["A"], historical["A"]
    edge_xor = np.logical_xor(A > 0, Ah > 0)
    return {
        "edge_set_differences": int(np.count_nonzero(edge_xor)),
        "edge_set_differences_undirected": int(np.count_nonzero(np.triu(edge_xor, 1))),
        "max_abs_weight_difference": float(np.max(np.abs(A - Ah))),
        "sigma_stable": stable["sigma"],
        "sigma_historical": historical["sigma"],
        "stable_stats": stable["stats"],
        "historical_stats": historical["stats"],
    }


def validate_permutation_invariance(coords: np.ndarray, expression: np.ndarray,
                                    spot_ids: np.ndarray, cfg: dict, seed: int = 7) -> dict:
    base = build_stable_graph(coords, expression, spot_ids, cfg)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(spot_ids))
    shuffled = build_stable_graph(coords[perm], expression[perm], spot_ids[perm], cfg)
    restored = np.empty_like(shuffled["A"])
    restored[np.ix_(perm, perm)] = shuffled["A"]
    edge_equal = np.array_equal(base["A"] > 0, restored > 0)
    max_w_diff = float(np.max(np.abs(base["A"] - restored)))
    return {
        "permutation_seed": int(seed),
        "directed_edge_set_equal": bool(edge_equal),
        "max_abs_weight_difference": max_w_diff,
        "adjacency_hash_original": base["stats"]["adjacency_sha256"],
        "adjacency_hash_restored": hashlib.sha256(np.ascontiguousarray(restored).tobytes()).hexdigest(),
    }
