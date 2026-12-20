import unittest
import numpy as np
from iq2_sequence import (balanced, clean, flow, grade, rows_for, signatures,
                          summarize, style, network, predict, RICH)


class SequenceTests(unittest.TestCase):
    def test_no_result_or_side(self):
        self.assertEqual(clean("Con is the last speaker. The winner is clear. "
                               "The audience voted in favor. Solar energy is cheap."),
                         ["solar energy is cheap."])
        self.assertEqual(rows_for([("mod", "Do not score these comments.")],
                                  ("for", "against")), [])

    def test_flow_and_features_swap(self):
        rows = [(i, i%2, ["solar energy helps homes", "wind turbines help towns"][i%2])
                for i in range(8)]
        rev = [(i, 1-s, t) for i, s, t in rows]
        np.testing.assert_allclose(flow(rows)[::-1], flow(rev))
        x = np.array([style(t) for _, _, t in rows])
        np.testing.assert_allclose(summarize(rows, x)[::-1], summarize(rev, x))
        self.assertTrue((flow(rows)[:, :, 1] == 0).all())

    def test_reweight(self):
        order = np.array([0, 0, 0, 1, 1, 1, 1])
        label = np.array([1, 1, 0, 0, 0, 0, 1])
        w = balanced(order, label)
        for i in (0, 1):
            self.assertAlmostEqual(w[(order == i) & (label == 1)].sum(),
                                   w[(order == i) & (label == 0)].sum())

    def test_unmatched_group(self):
        np.testing.assert_array_equal(balanced(np.array([1, 1, 2]), np.array([1, 0, 1])),
                                      [1, 1, 0])

    def test_network(self):
        x = np.random.default_rng(2).normal(size=(6, 2, 4, 23)).astype("float32")
        for recurrent in (False, True):
            side, _ = network(RICH, recurrent)
            p = predict(side, RICH, x)
            np.testing.assert_allclose(p[:, ::-1], predict(side, RICH, x[:, ::-1]))
            self.assertTrue(((0 <= p) & (p <= 2)).all())
        cfg = dict(cuts=[[.5, 1.5]]*3)
        np.testing.assert_array_equal(grade(np.array([[0., .5, 1.5]]), cfg), [[0, 1, 2]])

    def test_normalized_duplicate(self):
        text = "Solar energy provides clean electricity to towns across our region. " * 3
        a = signatures([(0, 0, text)])
        self.assertTrue(a)
        self.assertEqual(a, signatures([(3, 1, text.upper().replace(".", ""))]))


if __name__ == "__main__":
    unittest.main()
