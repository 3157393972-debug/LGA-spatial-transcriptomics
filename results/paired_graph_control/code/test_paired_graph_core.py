import unittest

import numpy as np

from paired_graph_core import directed_distance, fixed_population_lt, graph_statistics, union_graph


class PairedGraphControlChecks(unittest.TestCase):
    def test_reverse_only_union_edge_has_only_reverse_kernel(self):
        coords = np.array([[0., 0.], [1., 0.], [10., 0.]])
        expression = np.array([[1., 2., 3.], [2., 3., 4.], [3., 4., 5.]])
        distances = directed_distance(coords, 1)
        self.assertEqual(distances[1, 2], 0)
        self.assertGreater(distances[2, 1], 0)
        graph = union_graph(coords, expression, 1)
        sigma = np.median(distances[distances > 0])
        expected = 0.5 * np.exp(-9.0**2 / (2 * sigma**2))
        self.assertAlmostEqual(graph[1, 2], expected, places=12)
        self.assertEqual(graph_statistics(graph, coords, 1)["retained_edges"], 2)

    def test_scoring_mask_depends_on_true_labels_only(self):
        source = np.array([[1., 0.], [0., 1.]])
        target = np.array([[0., 1.], [1., 0.], [1., 0.]])
        ys = np.array(["L1", "L2"])
        yt = np.array(["L1", "L3", "L1"])
        score, n = fixed_population_lt(source, target, ys, yt)
        self.assertEqual(n, 2)  # target L3 is excluded; wrong L1 predictions remain scored
        self.assertEqual(score, 0.5)


if __name__ == "__main__":
    unittest.main()
