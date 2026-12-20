import unittest
import numpy as np
from iq2_short import centers, classify, truth_at, evaluate, intersects
from iq2_calibration import metrics


class ShortTests(unittest.TestCase):
    def test_boundaries(self):
        np.testing.assert_array_equal(truth_at(np.arange(5),2,[(1,1,4)]),
                                      [-1,1,1,-1,-1])
        with self.assertRaises(ValueError):
            truth_at(np.arange(5),2,[(1,0,4),(2,1,4)])

    def test_partial_reference_excluded(self):
        starts = np.array([0, 2, 4, 6, 8])
        np.testing.assert_array_equal(intersects(starts, 3, [(1, 3, 6)]),
                                      [False, True, True, False, False])
        with self.assertRaises(ValueError):
            intersects(starts, 3, [(1, 6, 3)])

    def test_reject_and_sides(self):
        c = centers(np.eye(5),np.arange(5))
        p = classify(np.vstack([c,(c[1]+c[3])/2]),c,.5,.12)
        np.testing.assert_array_equal(p,[0,1,2,3,4,-1])
        self.assertEqual(evaluate(np.array([0,2,1,4,3,1]),p)["correct_side"],4)

    def test_metrics_balanced(self):
        bal, mae = metrics(np.array([1,1,1,-1]),np.array([1,1,1,1]))
        self.assertEqual(bal,.5)
        self.assertEqual(mae,.5)


if __name__ == "__main__":
    unittest.main()
