import unittest

import numpy as np

import graph_rule_sensitivity_corrected as graph


class GraphRuleRegression(unittest.TestCase):
    def test_reverse_only_edge_has_one_directed_contribution(self):
        coords = np.array([[0., 0.], [1., 0.], [10., 0.]])
        features = np.array([[1., 2., 3.], [2., 3., 4.], [3., 4., 5.]])
        neighbors, distances, _ = graph.knn_lists_sklearn(coords, 1)
        adjacency, _, _, _, _ = graph.build_graph(
            neighbors, distances, coords, features, 1, 'union', 'sklearn')
        sigma = np.median(np.concatenate(distances))
        expected = .5 * np.exp(-9.0**2 / (2 * sigma**2))
        self.assertAlmostEqual(float(adjacency[1, 2]), float(expected), places=12)

    def test_permutation_isolates_index_rule_after_exact_tie_break(self):
        coords = np.array([[0., 0.], [1., 0.], [2., 0.], [5., 0.], [8., 0.]])
        desc = {'coords': coords, 'X': np.arange(15.).reshape(5, 3),
                'barcodes': np.array(list('edcba'))}
        result = graph.run_permutation_tests(desc, 1, rng_seed=3)
        self.assertEqual(result['P2_stable_id_knn']['neighbor_set_recovery_after_perm'], 1.0)
        self.assertEqual(result['P1_fixed_neighbor']['union']['edge_jaccard_in_spot_id_space'], 1.0)
        self.assertLess(result['P1_fixed_neighbor']['hist']['edge_jaccard_in_spot_id_space'], 1.0)
        self.assertEqual(result['P2_stable_id_knn']['graphs']['union']['edge_jaccard_in_spot_id_space'], 1.0)
        self.assertLess(result['P2_stable_id_knn']['graphs']['hist']['edge_jaccard_in_spot_id_space'], 1.0)


if __name__ == '__main__':
    unittest.main()
