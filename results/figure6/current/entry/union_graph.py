"""Corrected union-kNN spatial weighted graph (stage-D main rule).

Rule (locked 2026-12-03):
  * For every spot select k=10 spatial neighbors by Euclidean distance; ties are
    broken by stable spot ID (barcode) so the graph is invariant to spot row
    permutation once IDs are restored.
  * Keep the undirected edge {i, j} if either directed neighbor relation
    exists: (D>0) | (D.T>0).
  * For each undirected edge compute the spatial Gaussian kernel and the
    expression Spearman similarity ONCE, then write the same weight to both
    A_ij and A_ji. We do NOT take 0.5*(A+A.T) (that would halve a
    one-directional edge), and we do NOT gate pairs by an i<j filter before
    symmetrization (that drops reverse-only nonreciprocal neighbors).

No cross-section edges are introduced; the graph stays within one section.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr


def _id_rank(ids, n):
    """Deterministic integer rank per stable ID (ties on ID share rank)."""
    if ids is None:
        return np.arange(n)
    ids = np.asarray(ids)
    _, rank = np.unique(ids, return_inverse=True)
    return rank.astype(np.int64)


def _directed_knn_mask(coords, k, ids=None):
    """Boolean directed kNN mask; ties on distance broken by stable ID."""
    n = coords.shape[0]
    rank = _id_rank(ids, n)
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=2))
    np.fill_diagonal(dist, np.inf)
    mask = np.zeros((n, n), dtype=bool)
    for i in range(n):
        # lexsort: primary distance, secondary stable ID rank.
        order = np.lexsort((rank, dist[i]))
        mask[i, order[:k]] = True
    return mask, dist


def _expression_sim(expression, i, j, use_spearman):
    if use_spearman:
        try:
            corr, _ = spearmanr(expression[i], expression[j])
        except Exception:
            corr = 0.0
    else:
        corr = np.corrcoef(expression[i], expression[j])[0, 1]
    corr = np.clip(corr, -1.0, 1.0)
    if np.isnan(corr):
        corr = 0.0
    return 0.5 * (1.0 + corr)


def build_union_graph(coords, expression, k=10, sigma_s=None,
                      use_spearman=True, ids=None):
    """Union-kNN weighted graph.

    Returns (A, degrees, total_edge_weight, n_components, stats).
    stats adds n_isolated, n_edges, mean/median degree, sigma_s, k, n_nodes.
    """
    coords = np.asarray(coords, dtype=float)
    expression = np.asarray(expression)
    n = coords.shape[0]

    directed, dist = _directed_knn_mask(coords, k, ids)
    union = np.triu(directed | directed.T, k=1)
    rows, cols = np.nonzero(union)

    if sigma_s is None:
        nz = dist[directed]
        sigma_s = float(np.median(nz)) if nz.size else 1.0

    spatial = np.exp(-dist ** 2 / (2 * sigma_s ** 2))
    spatial[dist == np.inf] = 0.0

    A = np.zeros((n, n), dtype=float)
    for i, j in zip(rows, cols):
        sim = _expression_sim(expression, i, j, use_spearman)
        w = spatial[i, j] * sim  # spatial distance is symmetric; one weight
        A[i, j] = w
        A[j, i] = w

    degrees = np.sum(A, axis=1)
    total_edge_weight = 0.5 * np.sum(degrees)
    n_components, _ = connected_components(csgraph=csr_matrix(A), directed=False)
    n_isolated = int((degrees == 0).sum())

    stats = {
        "sigma_s": float(sigma_s), "k": k, "n_nodes": n,
        "n_edges": int(np.count_nonzero(A) // 2),
        "total_edge_weight": float(total_edge_weight),
        "n_components": int(n_components),
        "n_isolated": n_isolated,
        "mean_degree": float(np.mean(degrees)),
        "median_degree": float(np.median(degrees)),
    }
    return A, degrees, total_edge_weight, n_components, stats


def build_union_A(coords, expression, k=10, use_spearman=True, ids=None):
    """Adjacency only, matching the archived run_rotation_historical call site."""
    A, _, _, _, _ = build_union_graph(
        coords, expression, k=k, use_spearman=use_spearman, ids=ids)
    return A
