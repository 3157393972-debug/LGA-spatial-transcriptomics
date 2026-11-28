#!/usr/bin/env python3
"""Check the staged union rules against the matched graph-control definition."""
import ast
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata, spearmanr
from sklearn.neighbors import kneighbors_graph

from prepare_union_primary import prepare

ROOT = Path(__file__).resolve().parent


def function(path, name):
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    scope = {"np": np, "sp": sp, "rankdata": rankdata, "spearmanr": spearmanr,
             "connected_components": connected_components,
             "csr_matrix": sp.csr_matrix,
             "kneighbors_graph": kneighbors_graph}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope[name]


class StageDTests(unittest.TestCase):
    def test_union_graphs_and_stage_hashes(self):
        reference_path = ROOT / "paired_graph_core.py"
        spec = importlib.util.spec_from_file_location("reference", reference_path)
        ref = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref)
        coords = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1],
                           [2, 0], [3, 1], [-2, 0]], dtype=float)
        rng = np.random.default_rng(21)
        features = rng.normal(size=(len(coords), 17))
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp) / "union"
            report = prepare(ROOT / "sources", stage)
            self.assertEqual(len(report["files"]), 20)
            expected = ref.union_graph(coords, features, k=2)
            for rel in ("src/archive_original/run_rotation.py",
                        "src/historical/run_rotation_historical.py",
                        "src/historical/figure6/data.py"):
                graph = function(stage / rel, "build_spatial_weighted_graph")
                got = graph(coords, features, k=2)
                if isinstance(got, tuple):
                    got = got[0]
                np.testing.assert_allclose(got, expected, atol=1e-12, err_msg=rel)
            independent = function(stage / "src/current/paper1_independent_jsonfixed.py",
                                   "sparse_historical_spatial_graph")
            got = independent(coords, features, k=2)[0].toarray()
            np.testing.assert_allclose(got, expected, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
