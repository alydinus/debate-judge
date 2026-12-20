import unittest
import numpy as np

from iq2_order_judge import contrast_cv


class OrderJudgeTests(unittest.TestCase):
    def test_held_label_and_side_symmetry(self):
        x = np.random.default_rng(7).normal(size=(5,2,4,3,2)).astype("float32")
        y = np.array([10,-20,4,12,-3],dtype="float32")
        p = contrast_cv(x,y,"order")
        changed = y.copy()
        changed[0] = -1000
        self.assertAlmostEqual(float(p[0]),float(contrast_cv(x,changed,"order")[0]),places=5)
        np.testing.assert_allclose(p,-contrast_cv(x[:,::-1],-y,"order"),atol=1e-5)


if __name__ == "__main__":
    unittest.main()
