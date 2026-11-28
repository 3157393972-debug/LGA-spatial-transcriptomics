"""Pure NumPy graph and scoring helpers for the paired LGA sensitivity run.

The historical graph is constructed by the unmodified archived run_rotation.py.
This module builds the matched conventional union graph and audits topology.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import normalize


def directed_distance(coords: np.ndarray, k: int) -> np.ndarray:
    return kneighbors_graph(coords, k, mode="distance", include_self=False).toarray()


def union_graph(coords: np.ndarray, expression: np.ndarray, k: int = 10) -> np.ndarray:
    """Keep i--j when either directed kNN edge exists; missing weight is zero."""
    dist = directed_distance(coords, k)
    positive = dist[dist > 0]
    sigma = float(np.median(positive)) if positive.size else 1.0
    spatial = np.exp(-dist ** 2 / (2 * sigma ** 2))
    spatial[dist == 0] = 0.0  # exactly the archived treatment of zero entries
    adjacency = np.zeros_like(dist)
    pairs = np.argwhere(np.triu((dist > 0) | (dist.T > 0), k=1))
    for i, j in pairs:
        try:
            correlation, _ = spearmanr(expression[i], expression[j])
        except Exception:
            correlation = 0.0
        correlation = np.clip(correlation, -1.0, 1.0)
        if np.isnan(correlation):
            correlation = 0.0
        sim = 0.5 * (1.0 + correlation)
        adjacency[i, j] = spatial[i, j] * sim
        adjacency[j, i] = spatial[j, i] * sim
    adjacency = np.maximum(adjacency, 0.0)
    return 0.5 * (adjacency + adjacency.T)


def graph_statistics(adjacency: np.ndarray, coords: np.ndarray, k: int) -> dict:
    dist = directed_distance(coords, k)
    directed = dist > 0
    union = np.triu(directed | directed.T, k=1)
    reciprocal = np.triu(directed & directed.T, k=1)
    nonreciprocal = union & ~reciprocal
    retained = np.triu(adjacency > 0, k=1)
    n_comp, component = connected_components(adjacency, directed=False)
    degree = (adjacency > 0).sum(axis=1)
    weighted = adjacency.sum(axis=1)
    return {
        "spots": int(len(coords)), "k": int(k),
        "directed_edges": int(directed.sum()),
        "union_edges": int(union.sum()),
        "retained_edges": int(retained.sum()),
        "nonreciprocal_edges": int(nonreciprocal.sum()),
        "nonreciprocal_retained": int((retained & nonreciprocal).sum()),
        "nonreciprocal_retention": float((retained & nonreciprocal).sum() / nonreciprocal.sum()) if nonreciprocal.any() else None,
        "unweighted_degree_min": int(degree.min()),
        "unweighted_degree_mean": float(degree.mean()),
        "weighted_degree_mean": float(weighted.mean()),
        "weight_sum": float(weighted.sum() / 2),
        "components": int(n_comp),
        "largest_component": int(np.bincount(component).max()),
        "isolated_spots": int((degree == 0).sum()),
    }


def fixed_population_lt(source, target, source_labels, target_labels):
    """Target-to-source cosine transfer with a fixed common-class target mask."""
    source_labels = np.asarray(source_labels)
    target_labels = np.asarray(target_labels)
    common = np.intersect1d(np.unique(source_labels), np.unique(target_labels))
    mask = np.isin(target_labels, common)
    if not mask.any():
        raise ValueError("No target spots in source-shared classes")
    s = normalize(source, axis=1)
    t = normalize(target[mask], axis=1)
    predicted = source_labels[(t @ s.T).argmax(axis=1)]
    return float(np.mean(predicted == target_labels[mask])), int(mask.sum())
