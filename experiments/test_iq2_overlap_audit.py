import unittest

from iq2_overlap_audit import counts


class OverlapAuditTests(unittest.TestCase):
    def test_partial_reference_changes_scored_windows(self):
        spec = {"enroll": [(1, 3, 6)], "speeches": [(2, 0, 4)]}
        result = counts(spec, 2, 1)["speeches"]
        self.assertEqual(result["previously_scored"], 3)
        self.assertEqual(result["newly_excluded"], 1)


if __name__ == "__main__":
    unittest.main()
