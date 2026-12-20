import unittest
import numpy as np

from iq2_pairwise_judge import distributed, pair_cv


class PairwiseTests(unittest.TestCase):
    def test_distributed(self):
        with self.assertRaises(ValueError):
            distributed(["short"])
        blocks = distributed([" ".join(["word"]*120)])
        self.assertEqual([len(b.split()) for b in blocks], [25]*4)

    def test_fold_swap(self):
        x = np.random.default_rng(3).normal(size=(5,2,3,2)).astype("float32")
        y = np.array([20,-10,5,-15,2], dtype="float32")
        p = pair_cv(x,y,.1)
        self.assertTrue(np.isfinite(p).all())
        self.assertEqual(p.shape,(5,))
        changed = y.copy()
        changed[0] = -999
        self.assertAlmostEqual(float(p[0]), float(pair_cv(x,changed,.1)[0]), places=5)


if __name__ == "__main__":
    unittest.main()
