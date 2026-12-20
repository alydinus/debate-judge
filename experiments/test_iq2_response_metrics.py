import unittest
from iq2_response import comparison_metrics


class ComparisonTests(unittest.TestCase):
    def test_pair_metrics(self):
        result = comparison_metrics([.8,.4,.2,.6],2)
        self.assertEqual(result["correct"],1)
        self.assertAlmostEqual(result["mean_margin"],.2)
        self.assertGreater(result["pair_loss"],0)


if __name__ == "__main__":
    unittest.main()
