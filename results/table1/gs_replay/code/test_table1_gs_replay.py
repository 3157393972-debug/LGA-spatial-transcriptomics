import unittest
import numpy as np

from table1_graphsage_replay import lt_fixed, PAIRS, BASELINE_PAIRS, N_ROTATIONS


class ProtocolChecks(unittest.TestCase):
    def test_fixed_population_does_not_change_with_prediction(self):
        source = np.array([[1., 0.], [0., 1.]])
        target = np.array([[1., 0.], [0., 1.], [0.9, 0.1]])
        score, n = lt_fixed(source, target, np.array(["A", "B"]),
                            np.array(["A", "B", "C"]))
        self.assertEqual(n, 2)
        self.assertEqual(score, 1.0)

    def test_table1_pair_and_rotation_protocol(self):
        self.assertEqual(N_ROTATIONS, 3)
        self.assertEqual([len(PAIRS[x]) for x in ("D1", "D2", "D3")], [3, 1, 1])
        self.assertEqual([BASELINE_PAIRS[x] for x in ("D1", "D2", "D3")],
                         [("151507", "151508"), ("151669", "151670"),
                          ("151673", "151674")])


if __name__ == "__main__":
    unittest.main()
