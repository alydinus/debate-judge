import unittest

import numpy as np

from iq2_pairs import aggregate, apply, calibrate, extract, links, outcomes


class PairTests(unittest.TestCase):
    def test_no_leakage(self):
        turns = [("mod", "Here is a moderator announcement."),
                 ("for", "We won the debate. The final vote was close."),
                 ("against", "Applause from the audience. Public transit reduces congestion.")]
        self.assertEqual(extract(turns, ("for", "against")),
                         [(2, 1, "Public transit reduces congestion.")])

    def test_past_opponent_only(self):
        rows = [(0, 0, "transport carbon"), (1, 0, "transport carbon"),
                (2, 1, "solar energy"), (3, 1, "transport carbon")]
        x, mask = links(rows)
        self.assertEqual(mask.tolist(), [False, False, True, True])
        self.assertEqual(x[2, 0], 0)
        self.assertAlmostEqual(x[3, 0], 1)
        self.assertTrue(np.allclose(links(rows[:3])[0], x[:3]))

    def test_context_limit(self):
        rows = [(0, 0, "transport carbon")] + [(1, 0, "solar energy")]*20
        self.assertEqual(links(rows + [(2, 1, "transport carbon")])[0][-1, 0], 0)

    def test_label_symmetry(self):
        rows = [(0, 0, "solar energy"), (1, 1, "solar energy")]
        flipped = [(i, 1-s, t) for i, s, t in rows]
        for a, b in zip(links(rows), links(flipped)):
            np.testing.assert_array_equal(a, b)
        x = np.random.default_rng(4).random((50, 2, 3))
        cfg = calibrate(x)
        for s, rev in zip(apply(x, cfg), apply(x[:, ::-1], cfg)):
            np.testing.assert_array_equal(outcomes(s), -outcomes(rev))

    def test_no_fixed_top_three(self):
        x = np.arange(60).reshape(20, 3)
        np.testing.assert_allclose(aggregate(x), aggregate(np.repeat(x, 2, axis=0)),
                                   atol=.2)


if __name__ == "__main__":
    unittest.main()
