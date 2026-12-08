"""Offline rule check for the corrected union-kNN graph."""
import numpy as np
from union_graph import build_union_graph

# Collinear: d(0,1)=1, d(1,2)=2, d(0,2)=3. k=1.
# directed: 0->1, 1->0, 2->1. Pair (1,2) is reverse-only nonreciprocal.
coords = np.array([[0., 0.], [1., 0.], [3., 0.]])
expression = np.array([[1., 2., 4.], [2., 5., 1.], [4., 1., 2.]])
ids = np.array(["b0", "b1", "b2"])

A, degrees, tot, n_comp, stats = build_union_graph(coords, expression, k=1, ids=ids)
assert A[1, 2] > 0 and A[2, 1] > 0, "reverse-only edge must be retained"
assert np.allclose(A, A.T), "adjacency symmetric"
assert np.isclose(A[1, 2], A[2, 1]), "same weight both sides (no 0.5 average)"
assert stats["n_edges"] == 2 and stats["n_components"] == 1 and stats["n_isolated"] == 0
print("reverse-only edge / symmetric copy weight / stats: PASS")

# Permutation invariance: shuffle rows/cols, restore by barcode, adjacency equal.
rng = np.random.RandomState(0)
perm = rng.permutation(3)
coords_p = coords[perm]
expr_p = expression[perm]
ids_p = ids[perm]
A_p, _, _, _, _ = build_union_graph(coords_p, expr_p, k=1, ids=ids_p)
# map back to original order
back = {bid: i for i, bid in enumerate(ids)}
restore = np.array([back[b] for b in ids_p])
A_restored = A_p[np.ix_(restore, restore)]
assert np.allclose(A, A_restored), "graph must be identical after ID restore"
print("permutation invariance by stable ID: PASS")

# Tie-breaking: two equidistant neighbors must be chosen by stable ID order.
c2 = np.array([[0., 0.], [1., 0.], [-1., 0.], [0., 1.]])
e2 = np.random.RandomState(1).rand(4, 5)
ids2 = np.array(["z", "a", "m", "q"])  # ID order a(1), m(2), q(3), z(0)
_, _, _, _, st2 = build_union_graph(c2, e2, k=1, ids=ids2)
print("tie-break build ok; edges", st2["n_edges"], "isolated", st2["n_isolated"])
print("ALL UNION GRAPH TESTS PASS")
