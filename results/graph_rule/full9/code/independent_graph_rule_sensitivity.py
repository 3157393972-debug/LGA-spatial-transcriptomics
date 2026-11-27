#!/usr/bin/env python3
"""Graph-rule sensitivity experiment (editor point 1).

Compares the historical triangular kNN rule against a conventional union-kNN
rule on nine adjacent section pairs when --pairs is specified. Same preprocessing, weight formula,
seeds and training settings; only the edge-construction rule changes.

Rules
-----
hist : replica of ``sparse_historical_spatial_graph`` in the archived
       independent arm. Directed kNN -> upper triangle (i<j) BEFORE weighting
       and symmetrization. A non-reciprocal edge that exists only as
       high-index -> low-index is dropped.
union: conventional union-kNN. The undirected edge {i,j} is retained if
       j in N(i) OR i in N(j), before symmetrization.

Tests
-----
P1 fixed-neighbor permutation: hold directed spot relationships fixed, reapply
   each edge rule after reindexing, and map the resulting graph to spot IDs.
P2 stable-ID kNN: recompute kNN after permutation with full distance/ID
   ranking, then reapply each edge rule and compare in spot-ID space.

Outputs written to --output:
  graph_stats.csv          per section / rule / knn-mode graph statistics
  pair_lt.csv               per pair / rule / seed posthoc LT scores
  permutation_tests.json    P1/P2 edge-set and neighbor-set comparisons
  pair_<s>_<t>_seed<seed>_<rule>.json  full archived-protocol score records
"""
from __future__ import annotations
import argparse, gc, hashlib, json, os, platform, random, sys
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import normalize

LAYERS = ['L1', 'L2', 'L3', 'L4', 'L5', 'L6', 'WM']
LABEL_MAP = {f'Layer_{j}': f'L{j}' for j in range(1, 7)}

PAIRS = [('151507', '151508'), ('151669', '151670'), ('151673', '151674')]


# ----------------------------------------------------------------------------
# Preprocessing (verbatim from archived independent arm)
# ----------------------------------------------------------------------------
def normalized_labels(y):
    out = []
    for x in y:
        if x is None or str(x).lower() in ('nan', 'none', 'na', 'unlabeled', ''):
            out.append('UNLABELLED')
        else:
            out.append(LABEL_MAP.get(str(x), str(x)))
    return np.asarray(out)


def set_seed(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_slice(h5ad_path, hvg=2000, n_pca=50):
    import scanpy as sc
    adata = sc.read_h5ad(str(h5ad_path))
    sc.pp.filter_genes(adata, min_cells=10)
    sc.pp.filter_cells(adata, min_genes=100)
    sc.pp.highly_variable_genes(adata, n_top_genes=hvg, flavor='seurat_v3')
    adata = adata[:, adata.var.highly_variable].copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.scale(adata)
    sc.tl.pca(adata, n_comps=n_pca, random_state=0)
    X = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
    pca = np.asarray(adata.obsm['X_pca'], dtype=np.float32)
    coords = np.asarray(adata.obsm['spatial'], dtype=np.float64)
    truth = np.asarray(adata.obs['layer_guess_reordered'] if 'layer_guess_reordered' in adata.obs
                       else np.repeat('UNLABELLED', adata.n_obs))
    out = {'X': X.astype(np.float32), 'pca': pca, 'coords': coords,
           'labels': normalized_labels(truth),
           'barcodes': np.asarray(adata.obs_names, dtype=str),
           'genes': np.asarray(adata.var_names, dtype=str)}
    del adata; gc.collect()
    return out


def local_seed(seed, section_id):
    h = int(hashlib.sha256(str(section_id).encode()).hexdigest()[:8], 16) % 1000000
    return int(seed + h)


# ----------------------------------------------------------------------------
# kNN neighbor lists
# ----------------------------------------------------------------------------
def knn_lists_sklearn(coords, k):
    """Original sklearn choice; retain zero-distance entries if present."""
    D = kneighbors_graph(coords, n_neighbors=k, mode='distance', include_self=False).tocsr()
    n = D.shape[0]
    neighbors = [D.indices[D.indptr[i]:D.indptr[i+1]].copy() for i in range(n)]
    dists = [D.data[D.indptr[i]:D.indptr[i+1]].copy() for i in range(n)]
    return neighbors, dists, D


def knn_lists_stable(coords, barcodes, k):
    """Order-independent kNN with complete (distance, unique ID) ranking.

    Do not use argpartition before breaking kth-neighbor ties: it may choose
    an index-dependent subset even if that subset is sorted afterward.
    """
    n = len(coords)
    bc = np.asarray(barcodes, dtype=str)
    if len(set(bc.tolist())) != n:
        raise ValueError('Stable spot IDs must be unique')
    neighbors, dists = [], []
    boundary_ties = 0
    for i in range(n):
        delta = coords - coords[i]
        row = np.einsum('ij,ij->i', delta, delta)
        row[i] = np.inf
        order = np.lexsort((bc, row))
        if row[order[k-1]] == row[order[k]]:
            boundary_ties += 1
        cand = order[:k]
        dist = np.sqrt(row[cand])
        neighbors.append(cand.astype(int))
        dists.append(dist)
    return neighbors, dists, {'kth_distance_tied_spots': boundary_ties}


# ----------------------------------------------------------------------------
# Graph construction from neighbor lists
# ----------------------------------------------------------------------------
def _spearman_sim(features, pairs_u, pairs_v, rank_block=500):
    X = np.asarray(features, dtype=np.float64)
    ranks = rankdata(X, axis=1)
    ranks -= ranks.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(ranks, axis=1)
    sim = np.zeros(len(pairs_u), dtype=np.float64)
    for first in range(0, len(pairs_u), rank_block):
        last = min(first + rank_block, len(pairs_u))
        u = pairs_u[first:last]; v = pairs_v[first:last]
        num = np.einsum('ij,ij->i', ranks[u], ranks[v], optimize=True)
        den = norms[u] * norms[v]
        cor = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        sim[first:last] = np.clip(cor, -1, 1) * 0.5 + 0.5
    return sim


def build_graph(neighbors, dists, coords, features, k, rule, knn_mode):
    """Return A, A_norm, degree, m, stats.

    rule: 'hist' (upper-triangle before weighting) or 'union' (union kNN).
    """
    n = len(coords)
    # directed entry lookup: dist(i->j)
    fwd = [dict(zip(neighbors[i], dists[i])) for i in range(n)]
    directed = [(i, j) for i in range(n) for j in neighbors[i]]

    # unordered edge set under each rule
    hist_pairs, union_pairs = set(), set()
    for i, j in directed:
        union_pairs.add((min(i, j), max(i, j)))
        if i < j:
            hist_pairs.add((i, j))
    edge_pairs = hist_pairs if rule == 'hist' else union_pairs

    # reciprocal / non-reciprocal accounting (undirected pairs)
    recip = set()
    nonrecip = set()
    for i, j in union_pairs:
        if i in fwd[j] and j in fwd[i]:
            recip.add((i, j))
        else:
            nonrecip.add((i, j))

    pairs = sorted(edge_pairs)
    r = np.array([p[0] for p in pairs], dtype=int)
    c = np.array([p[1] for p in pairs], dtype=int)
    dist_f = np.array([fwd[i].get(j, 0.0) for i, j in pairs])
    dist_r = np.array([fwd[j].get(i, 0.0) for i, j in pairs])

    positive = np.concatenate([np.asarray(d) for d in dists]) if dists[0] is not None else np.array([])
    sigma = float(np.median(positive)) if len(positive) else 1.0
    sigma = max(sigma, 1e-9)

    sim = _spearman_sim(features, r, c)
    has_f = np.array([j in fwd[i] for i, j in pairs], dtype=bool)
    has_r = np.array([i in fwd[j] for i, j in pairs], dtype=bool)
    kf = np.where(has_f, np.exp(-dist_f ** 2 / (2 * sigma ** 2)), 0.0)
    kr = np.where(has_r, np.exp(-dist_r ** 2 / (2 * sigma ** 2)), 0.0)
    a = 0.5 * sim * (kf + kr)

    A = sp.csr_matrix((np.r_[a, a], (np.r_[r, c], np.r_[c, r])), shape=(n, n))
    A.eliminate_zeros()
    degree = np.asarray(A.sum(axis=1)).ravel()
    m = float(degree.sum() * 0.5)
    A_plus = A + sp.eye(n, format='csr')
    deg2 = np.asarray(A_plus.sum(axis=1)).ravel()
    inv = np.divide(1, np.sqrt(deg2), out=np.zeros_like(deg2), where=deg2 > 0)
    A_norm = (sp.diags(inv) @ A_plus @ sp.diags(inv)).tocsr()

    n_comp, labels_cc = connected_components(csgraph=A, directed=False)
    comp_sizes = np.bincount(labels_cc)
    hist_nonrecip_retained = len(hist_pairs & nonrecip)
    union_nonrecip_retained = len(union_pairs & nonrecip)
    unweighted_degree = np.asarray((A > 0).sum(axis=1)).ravel()
    stats = {
        'n_spots': n, 'k': k, 'rule': rule, 'knn_mode': knn_mode,
        'sigma': sigma,
        'directed_entries': len(directed),
        'union_edges': len(union_pairs),
        'edges': len(edge_pairs),
        'reciprocal_edges': len(recip),
        'nonrecip_pairs_total': len(nonrecip),
        'nonrecip_retained': len(edge_pairs & nonrecip),
        'nonrecip_retention': (len(edge_pairs & nonrecip) / len(nonrecip)) if nonrecip else None,
        'hist_nonrecip_retained': hist_nonrecip_retained,
        'union_nonrecip_retained': union_nonrecip_retained,
        'edges_dropped_vs_union': len(union_pairs - edge_pairs),
        'degree_mean': float(degree.mean()), 'degree_median': float(np.median(degree)),
        'degree_min': int(degree.min()), 'degree_max': int(degree.max()),
        'degree_std': float(degree.std()),
        'degree_histogram': np.bincount(degree.astype(int)).tolist(),
        'unweighted_degree_mean': float(unweighted_degree.mean()),
        'unweighted_degree_median': float(np.median(unweighted_degree)),
        'unweighted_degree_min': int(unweighted_degree.min()),
        'unweighted_degree_max': int(unweighted_degree.max()),
        'unweighted_degree_histogram': np.bincount(unweighted_degree).tolist(),
        'n_components': int(n_comp),
        'largest_component': int(comp_sizes.max()),
        'isolated_nodes': int((unweighted_degree == 0).sum()),
        'edge_weight_sum': float(A.sum() * 0.5),
    }
    return A, A_norm, degree, m, stats


# ----------------------------------------------------------------------------
# Encoder (verbatim training objective from archived arm; graph injected)
# ----------------------------------------------------------------------------
def train_local_graphsage(pca, A, A_norm, degree, m, seed, epochs=500, device=None, verbose=False):
    import torch
    from torch import nn
    import torch.nn.functional as F
    set_seed(seed)
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

    def to_tensor(M):
        C = M.tocoo()
        ij = np.stack([C.row, C.col])
        return torch.sparse_coo_tensor(torch.from_numpy(ij).long(),
                                      torch.from_numpy(C.data.astype(np.float32)),
                                      size=M.shape, device=device).coalesce()

    A_t = to_tensor(A); An_t = to_tensor(A_norm)
    deg_t = torch.tensor(degree, dtype=torch.float32, device=device)
    X = torch.tensor(pca, dtype=torch.float32, device=device)

    class Encoder(nn.Module):
        def __init__(self, input_dim):
            super().__init__()
            self.one = nn.Linear(input_dim * 2, 64, bias=False)
            self.two = nn.Linear(64 * 2, 32, bias=False)

        def forward(self, X):
            h = F.leaky_relu(self.one(torch.cat([X, torch.sparse.mm(An_t, X)], dim=1)), 0.2)
            return self.two(torch.cat([h, torch.sparse.mm(An_t, h)], dim=1))

    encoder = Encoder(X.shape[1]).to(device)
    mu = nn.Parameter(torch.empty(7, 32, device=device))
    nn.init.xavier_uniform_(mu)
    optim = torch.optim.Adam(list(encoder.parameters()) + [mu], lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)
    history = []
    for step in range(epochs):
        optim.zero_grad()
        H = encoder(X)
        R = F.softmax(F.normalize(H, dim=1) @ F.normalize(mu, dim=1).T / 0.18, dim=1)
        AR = torch.sparse.mm(A_t, R)
        trace = (R * AR).sum() - ((deg_t @ R) ** 2).sum() / (2 * m + 1e-12)
        domain = -(trace / (m + 1e-12))
        entropy = -(R * torch.log(R + 1e-8)).sum(dim=1).mean()
        conf = R.max(dim=1).values.detach()
        mask = (conf > 0.7).float().unsqueeze(1)
        smooth = R * mask
        lap = (torch.sparse.mm(A_t, smooth) - smooth).square().sum()
        loss = 0.3 * domain + 0.03 * entropy + 0.01 * lap
        loss.backward()
        nn.utils.clip_grad_norm_(list(encoder.parameters()) + [mu], max_norm=1.0)
        optim.step(); sched.step()
        if (step + 1) % 100 == 0 or step == epochs - 1:
            history.append({'epoch': step + 1, 'loss': float(loss.item()),
                            'domain': float(domain.item()), 'entropy': float(entropy.item()),
                            'laplacian': float(lap.item())})
            if verbose:
                print(history[-1], flush=True)
    encoder.eval()
    with torch.no_grad():
        H = encoder(X).detach().cpu().numpy().astype(np.float32)
    del A_t, An_t, deg_t, X, encoder, mu, optim, sched
    gc.collect()
    if device == 'cuda':
        torch.cuda.empty_cache()
    return H, history


# ----------------------------------------------------------------------------
# Posthoc evaluation (verbatim protocol from archived arm)
# ----------------------------------------------------------------------------
def zca(H, eps=1e-8):
    centered = np.asarray(H, dtype=np.float64) - np.mean(H, axis=0)
    cov = (centered.T @ centered) / max(1, len(H) - 1)
    w, U = np.linalg.eigh(cov)
    return ((centered @ U) * np.reciprocal(np.sqrt(np.maximum(w, 0) + eps))) @ U.T


def covariance_distance(X, Y):
    C1 = np.cov(X, rowvar=False); C2 = np.cov(Y, rowvar=False)
    return float(np.linalg.norm(C1 - C2, 'fro') / max(np.linalg.norm(C1, 'fro'), np.linalg.norm(C2, 'fro'), 1e-12))


def axis_from_source(coords):
    from scipy.spatial import ConvexHull
    vertices = coords[ConvexHull(coords).vertices]
    center = coords.mean(axis=0)
    v = vertices[np.argmax(np.linalg.norm(vertices - center, axis=1))] - center
    return v / (np.linalg.norm(v) + 1e-8)


def auto_groups(cs, ct, axis, K=7, scheme='pooled_quantile'):
    a = np.asarray(cs) @ axis; b = np.asarray(ct) @ axis
    an = (a - a.min()) / (np.ptp(a) + 1e-8); bn = (b - b.min()) / (np.ptp(b) + 1e-8)
    edges = np.quantile(np.r_[an, bn], np.arange(1, K) / K)
    return np.searchsorted(edges, an, side='right'), np.searchsorted(edges, bn, side='right'), edges


def canonical_rotation(Cs, Ct):
    """Minimum-change orthogonal completion, from the released independent arm."""
    M = Cs.T @ Ct
    U, s, Vt = np.linalg.svd(M, full_matrices=True)
    r = int(np.sum(s > 1e-6 * s[0])) if s[0] > 0 else 0
    if r == len(U):
        return U @ Vt, r
    U0 = U[:, r:]; V0t = Vt[r:, :]
    A, _, Bt = np.linalg.svd(V0t @ U0, full_matrices=False)
    W = Bt.T @ A.T
    return U[:, :r] @ Vt[:r, :] + U0 @ W @ V0t, r


def harmonize(Hs, Ht, gs, gt, whitening='conditional', tau=0.1, min_group_spots=20, completion='min_change'):
    d = covariance_distance(Hs, Ht)
    active = whitening == 'always' or (whitening == 'conditional' and d > tau)
    S = zca(Hs) if active else Hs.astype(float) - Hs.mean(0)
    T = zca(Ht) if active else Ht.astype(float) - Ht.mean(0)
    common = [int(j) for j in sorted(set(gs) & set(gt))
              if (gs == j).sum() >= min_group_spots and (gt == j).sum() >= min_group_spots]
    if len(common) < 2:
        raise ValueError('insufficient common groups')
    Cs = np.asarray([S[gs == j].mean(0) for j in common])
    Ct = np.asarray([T[gt == j].mean(0) for j in common])
    if completion == 'min_change':
        rotation, rank = canonical_rotation(Cs, Ct)
    elif completion == 'svd_default':
        U, s, Vt = np.linalg.svd(Cs.T @ Ct, full_matrices=True)
        rotation = U @ Vt
        rank = int(np.sum(s > 1e-6 * s[0])) if s[0] > 0 else 0
    else:
        raise ValueError(completion)
    return S @ rotation, T, {'covariance_distance': d, 'whitened': bool(active),
                             'common_groups': common, 'rank': rank,
                             'free_dim': S.shape[1] - rank}


def full_target_lt(Hs, Ht, labels_s, labels_t):
    mask_s = np.isin(labels_s, LAYERS); mask_t = np.isin(labels_t, LAYERS)
    if not mask_s.any() or not mask_t.any():
        return {'LT': None, 'balanced_accuracy': None, 'per_layer_recall': {}, 'n_evaluable': 0}
    S = normalize(Hs[mask_s], axis=1); T = normalize(Ht[mask_t], axis=1)
    y_s = labels_s[mask_s]; y_t = labels_t[mask_t]
    pred = []
    for st in range(0, len(T), 350):
        nearest = (T[st:st + 350] @ S.T).argmax(axis=1)
        pred.extend(y_s[nearest].tolist())
    pred = np.asarray(pred)
    corr = pred == y_t
    recalls = {k: float(np.mean(corr[y_t == k])) for k in LAYERS if (y_t == k).any()}
    return {'LT': float(corr.mean()), 'balanced_accuracy': float(np.mean(list(recalls.values()))),
            'per_layer_recall': recalls, 'n_evaluable': int(len(y_t))}


def posthoc_evaluation(hs, ht, ds, dt, K=7, tau=0.1, min_group_spots=20, completion='min_change'):
    axis = axis_from_source(ds['coords'])
    gs, gt, edges = auto_groups(ds['coords'], dt['coords'], axis, K, 'pooled_quantile')
    scores = {'baseline': full_target_lt(hs, ht, ds['labels'], dt['labels'])}
    cases = {'Auto_conditional': (gs, gt, 'conditional'),
             'Auto_procrustes_only': (gs, gt, 'never'),
             'Auto_always_ZCA': (gs, gt, 'always')}
    ys = ds['labels']; yt = dt['labels']
    label_map_to_int = {k: j for j, k in enumerate(LAYERS)}
    oracle_gs = np.asarray([label_map_to_int.get(y, -1) for y in ys])
    oracle_gt = np.asarray([label_map_to_int.get(y, -1) for y in yt])
    cases['Oracle_conditional'] = (oracle_gs, oracle_gt, 'conditional')
    for name, (a, b, w) in cases.items():
        try:
            if name.startswith('Oracle'):
                xa, xb = a.copy(), b.copy()
                xa[xa < 0] = -100; xb[xb < 0] = -200
                a, b = xa, xb
            S, T, diag = harmonize(hs, ht, a, b, w, tau, min_group_spots, completion=completion)
            scores[name] = {'metrics': full_target_lt(S, T, ys, yt), 'diagnostics': diag}
        except Exception as exc:
            scores[name] = {'error': str(exc)}
    scores['spatial_prior'] = {'K': K, 'axis': axis.tolist(),
                               'source_group_counts': np.bincount(gs, minlength=K).tolist(),
                               'target_group_counts': np.bincount(gt, minlength=K).tolist()}
    return scores


# ----------------------------------------------------------------------------
# Permutation tests
# ----------------------------------------------------------------------------
def edge_set(neighbors):
    e = set()
    for i, js in enumerate(neighbors):
        for j in js:
            e.add((min(i, j), max(i, j)))
    return e


def neighbor_map(neighbors):
    return {i: frozenset(js) for i, js in enumerate(neighbors)}


def run_permutation_tests(desc, k, rng_seed=7):
    """Compare graph rules in spot-ID space after an input-order permutation.

    P1 holds each spot's directed neighbors fixed, then re-applies the graph
    rule using the new row indices. P2 recomputes the directed neighbors with
    a complete, deterministic (distance, spot ID) ordering before graphing.
    """
    coords, features, barcodes = desc['coords'], desc['X'], desc['barcodes']
    n = len(coords)
    rng = np.random.default_rng(rng_seed)
    perm = rng.permutation(n)  # new index -> original index
    inv_perm = np.argsort(perm)  # original index -> new index

    nb_o, ds_o, _ = knn_lists_sklearn(coords, k)
    nb_p1 = [[int(inv_perm[j]) for j in nb_o[old]] for old in perm]
    nb_stable_o, _, tie_info = knn_lists_stable(coords, barcodes, k)
    nb_stable_p, _, _ = knn_lists_stable(coords[perm], barcodes[perm], k)

    agree, total = 0, 0
    original_neighbor_map = neighbor_map(nb_stable_o)
    for q in range(n):
        src_orig = perm[q]
        back = [perm[r] for r in nb_stable_p[q]]
        agree += len(frozenset(back) & original_neighbor_map[src_orig])
        total += k
    neighbor_recovery = agree / total

    def pairs_by_rule(nb, rule, new_to_old=None):
        s = set()
        for i, js in enumerate(nb):
            for j in js:
                if rule == 'hist' and not (i < j):
                    continue
                u = int(new_to_old[i]) if new_to_old is not None else i
                v = int(new_to_old[j]) if new_to_old is not None else int(j)
                s.add((min(u, v), max(u, v)))
        return s

    def comparison(original, permuted):
        return {'edges_original': len(original),
                'edges_permuted': len(permuted),
                'edge_jaccard_in_spot_id_space': len(original & permuted) / len(original | permuted),
                'edges_lost_after_permutation': len(original - permuted),
                'edges_gained_after_permutation': len(permuted - original)}

    out = {
        'n_spots': n, 'k': k, 'permutation_seed': rng_seed,
        'P1_fixed_neighbor': {
            rule: comparison(pairs_by_rule(nb_o, rule),
                             pairs_by_rule(nb_p1, rule, perm))
            for rule in ('hist', 'union')
        },
        'P2_stable_id_knn': {
            'neighbor_set_recovery_after_perm': neighbor_recovery,
            'stable_knn_invariant_to_order': bool(neighbor_recovery == 1.0),
            'kth_distance_tied_spots': tie_info['kth_distance_tied_spots'],
            'graphs': {
                rule: comparison(pairs_by_rule(nb_stable_o, rule),
                                 pairs_by_rule(nb_stable_p, rule, perm))
                for rule in ('hist', 'union')
            },
        },
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default='/root/autodl-tmp/j')
    ap.add_argument('--output', default='/root/autodl-tmp/graph_rule_sensitivity_corrected_20261120')
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 456])
    ap.add_argument('--epochs', type=int, default=500)
    ap.add_argument('--completion', choices=['min_change', 'svd_default'], default='min_change')
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--pairs', nargs='+', default=[f'{s}-{t}' for s, t in PAIRS])
    ap.add_argument('--probe', action='store_true', help='preprocess one section, build graphs, exit')
    ap.add_argument('--stats-only', action='store_true',
                    help='rebuild graph statistics and permutation tests only; skip encoder training')
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args()

    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    pairs = [tuple(p.split('-')) for p in args.pairs]

    # ---- probe mode: one section, both graph rules, stats only ----
    if args.probe:
        sid = pairs[0][0]
        d = load_slice(data_dir / f'dlpfc_{sid}.h5ad')
        for knn_mode, knn_fn in [('sklearn', lambda: knn_lists_sklearn(d['coords'], args.k)),
                                 ('stable_id', lambda: knn_lists_stable(d['coords'], d['barcodes'], args.k))]:
            nb, ds, _ = knn_fn()
            for rule in ('hist', 'union'):
                _, _, _, _, st = build_graph(nb, ds, d['coords'], d['X'], args.k, rule, knn_mode)
                print(json.dumps(st, indent=1), flush=True)
        pt = run_permutation_tests(d, args.k)
        print(json.dumps(pt, indent=1), flush=True)
        return

    graph_rows, lt_rows = [], []
    perm_out = {}
    versions = {'python': platform.python_version(), 'numpy': np.__version__}
    import torch
    versions['torch'] = torch.__version__

    for s, t in pairs:
        print(f'=== pair {s} -> {t} ===', flush=True)
        ds = load_slice(data_dir / f'dlpfc_{s}.h5ad')
        dt = load_slice(data_dir / f'dlpfc_{t}.h5ad')
        # graph statistics + permutation tests per section (sklearn kNN, archived rule)
        for sid, d in ((s, ds), (t, dt)):
            nb, ds_, _ = knn_lists_sklearn(d['coords'], args.k)
            for rule in ('hist', 'union'):
                _, _, _, _, st = build_graph(nb, ds_, d['coords'], d['X'], args.k, rule, 'sklearn')
                st['section'] = sid; st['pair'] = f'{s}->{t}'
                graph_rows.append(st)
            perm_out[sid] = run_permutation_tests(d, args.k)

        if not args.stats_only:
          for seed in args.seeds:
            for rule in ('hist', 'union'):
                embs = {}
                for sid, d in ((s, ds), (t, dt)):
                    nb, ds_, _ = knn_lists_sklearn(d['coords'], args.k)
                    A, An, deg, m, _ = build_graph(nb, ds_, d['coords'], d['X'], args.k, rule, 'sklearn')
                    H, _ = train_local_graphsage(d['pca'], A, An, deg, m,
                                                 seed=local_seed(seed, sid),
                                                 epochs=args.epochs, verbose=args.verbose)
                    embs[sid] = H
                scores = posthoc_evaluation(embs[s], embs[t], ds, dt, completion=args.completion)
                record = {'pair': f'{s}->{t}', 'source': s, 'target': t, 'seed': seed,
                          'rule': rule, 'completion': args.completion, 'versions': versions, 'scores': scores}
                (out / f'pair_{s}_{t}_seed{seed}_{rule}.json').write_text(
                    json.dumps(record, indent=2, ensure_ascii=False))
                for stage, val in scores.items():
                    if isinstance(val, dict) and 'metrics' in val and val['metrics'].get('LT') is not None:
                        lt_rows.append({'pair': f'{s}->{t}', 'seed': seed, 'rule': rule,
                                        'stage': stage, 'LT': val['metrics']['LT'],
                                        'balanced_accuracy': val['metrics']['balanced_accuracy']})
                    elif stage == 'baseline' and val.get('LT') is not None:
                        lt_rows.append({'pair': f'{s}->{t}', 'seed': seed, 'rule': rule,
                                        'stage': stage, 'LT': val['LT'],
                                        'balanced_accuracy': val['balanced_accuracy']})
                print(f'  seed {seed} rule {rule} done', flush=True)

    if args.stats_only:
        import csv
        keys = ['section', 'pair', 'rule', 'knn_mode', 'n_spots', 'k', 'sigma', 'directed_entries',
                'union_edges', 'edges', 'reciprocal_edges', 'nonrecip_pairs_total', 'nonrecip_retained',
                'nonrecip_retention', 'edges_dropped_vs_union', 'degree_mean', 'degree_median',
                'degree_min', 'degree_max', 'degree_std',
                'unweighted_degree_mean', 'unweighted_degree_median',
                'unweighted_degree_min', 'unweighted_degree_max',
                'n_components', 'largest_component', 'isolated_nodes', 'edge_weight_sum']
        with open(out / 'graph_stats.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
            w.writeheader()
            for r in graph_rows:
                w.writerow(r)
        (out / 'permutation_tests.json').write_text(json.dumps(perm_out, indent=2))
        print('STATS-COMPLETE', flush=True)
        return

    # write CSVs
    import csv
    with open(out / 'graph_stats.csv', 'w', newline='') as f:
        keys = ['section', 'pair', 'rule', 'knn_mode', 'n_spots', 'k', 'sigma', 'directed_entries',
                'union_edges', 'edges', 'reciprocal_edges', 'nonrecip_pairs_total', 'nonrecip_retained',
                'nonrecip_retention', 'edges_dropped_vs_union', 'degree_mean', 'degree_median',
                'degree_min', 'degree_max', 'degree_std',
                'unweighted_degree_mean', 'unweighted_degree_median',
                'unweighted_degree_min', 'unweighted_degree_max',
                'n_components', 'largest_component',
                'isolated_nodes', 'edge_weight_sum']
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        for r in graph_rows:
            w.writerow(r)
    with open(out / 'pair_lt.csv', 'w', newline='') as f:
        keys = ['pair', 'seed', 'rule', 'stage', 'LT', 'balanced_accuracy']
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(lt_rows)
    (out / 'permutation_tests.json').write_text(json.dumps(perm_out, indent=2))
    print('COMPLETE', flush=True)


if __name__ == '__main__':
    main()
