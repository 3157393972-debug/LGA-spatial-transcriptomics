#!/usr/bin/env python3
"""Offline functional and frozen-design checks; no torch/scanpy training."""
import importlib.util
import json
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BundleChecks(unittest.TestCase):
    def test_full_pair_matrix_and_hashes(self):
        p = load('paired', ROOT / 'code/paired_graph_rule_sensitivity.py')
        rows = json.loads((REPO_ROOT / 'data/paper1_input_manifest.json').read_text())['files']
        expected = {r['id']: r['sha256'] for r in rows if r['id'] in p.EXPECTED_H5AD}
        self.assertEqual(len(p.PAIRS), 9)
        self.assertEqual(len(p.EXPECTED_H5AD), 12)
        self.assertEqual(p.EXPECTED_H5AD, expected)
        self.assertEqual(p.EXPECTED_CONFIG['n_rotations'], 10)
        self.assertEqual(p.EXPECTED_CONFIG['n_epochs'], 500)

    def test_staged_union_module_matches_control_graph(self):
        import ast
        import tempfile
        from scipy.stats import spearmanr
        from sklearn.neighbors import kneighbors_graph
        patcher = load('patcher', ROOT / 'code/prepare_union_modules.py')
        core = load('core', ROOT / 'code/paired_graph_core.py')
        with tempfile.TemporaryDirectory() as temp:
            rows = patcher.generate(REPO_ROOT, Path(temp) / 'union')
            self.assertEqual(len(rows),4)
            module = Path(temp) / 'union/src/archive_original/run_rotation.py'
            tree = ast.parse(module.read_text())
            node = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='build_spatial_weighted_graph')
            scope={'np':np,'kneighbors_graph':kneighbors_graph,'spearmanr':spearmanr}
            exec(compile(ast.Module(body=[node],type_ignores=[]),str(module),'exec'),scope)
            coords = np.asarray([[0,0],[1,0],[-1,0],[0,1],[0,-1],[2,0]],float)
            expression = np.random.default_rng(29).normal(size=(6,15))
            observed=scope['build_spatial_weighted_graph'](coords,expression,k=2)
            expected=core.union_graph(coords,expression,k=2)
            np.testing.assert_allclose(observed,expected,atol=1e-12)

    def test_completion_is_canonical(self):
        x = load('new_independent', ROOT / 'code/independent_graph_rule_sensitivity.py')
        original = load('released_independent', REPO_ROOT / 'src/current/paper1_independent_jsonfixed.py')
        rng = np.random.default_rng(42)
        Cs, Ct = rng.normal(size=(7, 32)), rng.normal(size=(7, 32))
        a, ra = x.canonical_rotation(Cs, Ct)
        b, rb = original.canonical_rotation(Cs, Ct)
        self.assertEqual(ra, rb)
        np.testing.assert_allclose(a, b, atol=1e-12)
        np.testing.assert_allclose(a.T @ a, np.eye(32), atol=1e-12)

    def test_canonical_posthoc_matches_released_code(self):
        x = load('new_posthoc', ROOT / 'code/independent_graph_rule_sensitivity.py')
        original = load('released_posthoc', REPO_ROOT / 'src/current/paper1_independent_jsonfixed.py')
        rng = np.random.default_rng(101)
        source, target = rng.normal(size=(140,32)), rng.normal(size=(147,32))
        gs = np.arange(len(source)) % 7; gt = np.arange(len(target)) % 7
        for whitening in ('never','conditional'):
            a,b,_ = x.harmonize(source,target,gs,gt,whitening,completion='min_change')
            aa,bb,_ = original.harmonize(source,target,gs,gt,whitening,completion='min_change')
            np.testing.assert_allclose(a,aa,atol=1e-10)
            np.testing.assert_allclose(b,bb,atol=1e-10)

    def test_union_and_stable_id_are_order_invariant(self):
        x = load('new_graphs', ROOT / 'code/independent_graph_rule_sensitivity.py')
        coords = np.asarray([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1], [2, 0]], float)
        ids = np.asarray(['a','b','c','d','e','f'])
        features = np.random.default_rng(6).normal(size=(6, 12))
        order = np.asarray([4, 2, 0, 5, 1, 3])
        nb,ds,_ = x.knn_lists_stable(coords, ids, 2)
        n2,d2,_ = x.knn_lists_stable(coords[order], ids[order], 2)
        a,_,_,_,_ = x.build_graph(nb,ds,coords,features,2,'union','stable_id')
        b,_,_,_,_ = x.build_graph(n2,d2,coords[order],features[order],2,'union','stable_id')
        np.testing.assert_allclose(a.toarray(),b[np.argsort(order)][:,np.argsort(order)].toarray(),atol=1e-12)


if __name__ == '__main__':
    unittest.main()
