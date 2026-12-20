import unittest

import numpy as np

from iq2_turns import decide, segment_decide, score, validate_turns, speaker_runs


class TurnTests(unittest.TestCase):
    def test_partial_reference_overlap_and_duplicate_turns(self):
        with self.assertRaises(ValueError):
            validate_turns([(1, 5, 10)], [(2, 3, 7, "discussion")])
        with self.assertRaises(ValueError):
            validate_turns([], [(1, 1, 5, "discussion"), (0, 4, 8, "host")])
        validate_turns([(1, 5, 10)], [(2, 1, 5, "discussion")])

    def test_same_turn_boundaries(self):
        t = np.arange(6)
        p = np.array([3, 1, 1, 1, 3, 3])
        self.assertEqual(decide(t, 2, p, 1, 4), 1)
        self.assertEqual(segment_decide(t, 2, p, 1, 4), 1)
        self.assertEqual(segment_decide(t, 2, p, 1, 2), -1)

    def test_sustained_change_abstains(self):
        t = np.arange(5)
        p = np.array([1, 1, -1, 0, 0])
        self.assertEqual(segment_decide(t, 2, p, 0, 6), -1)
        self.assertEqual(segment_decide(t, 2, np.array([1, 1, 1, 3, 1]), 0, 6), 1)
        self.assertEqual(speaker_runs(np.array([0, 1, 4, 5]), 2,
                                     np.array([1, 1, 1, 1])),
                         [(0., 3., 1), (4., 7., 1)])

    def test_rejections_count_in_denominator(self):
        self.assertEqual(segment_decide(np.arange(4), 2,
                         np.array([1, 1, -1, -1]), 0, 5), -1)
        self.assertEqual(segment_decide(np.array([0]), 2, np.array([0]), 0, 2), 0)

    def test_host_and_transition_are_not_correct_sides(self):
        result = score([1, 3, 0, -1, -1], [2, 1, 3, 1, -1])
        self.assertEqual(result["correct_side"], 1)
        self.assertEqual(result["host_false_accept"], 1)
        self.assertEqual(result["transition_accepted"], 1)
        self.assertEqual(result["transition_rejected"], 1)


if __name__ == "__main__":
    unittest.main()
