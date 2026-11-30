"""Small independent checks for the union edge rule and fixed LT denominator."""
import ast
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import normalize

source = Path(__file__).with_name('dualarm_union_fixed.py').read_text()
tree = ast.parse(source)
names = {'build_spatial_weighted_graph', '_clean_labels', 'eval_population', 'compute_lt'}
subset = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names], type_ignores=[])
ns = {'np': np, 'spearmanr': spearmanr, 'kneighbors_graph': kneighbors_graph,
      'normalize': normalize, 'LAYER_MAP': {'Layer_1': 'L1', 'Layer_2': 'L2'}}
exec(compile(subset, '<isolated functions>', 'exec'), ns)

# Spot 2 has spot 1 as its nearest neighbor, but the directed 1->2 edge is absent.
coords = np.array([[0., 0.], [1., 0.], [3., 0.]])
expression = np.array([[1., 2., 4.], [2., 5., 1.], [4., 1., 2.]])
graph = ns['build_spatial_weighted_graph'](coords, expression, k=1)
assert graph[1, 2] > 0 and graph[2, 1] > 0
assert np.allclose(graph, graph.T)

# The target L2 spot is scored even when both target spots transfer L1.
hs = np.array([[1., 0.], [0., 1.]])
ht = np.array([[1., 0.], [1., 0.]])
pop = ns['eval_population'](['L1', 'L2'], ['L1', 'L2'])
assert pop['n_common_target'] == 2
assert ns['compute_lt'](hs, ht, ['L1', 'L2'], ['L1', 'L2'], pop) == 0.5
print('union reverse-only edge and fixed LT denominator: PASS')
