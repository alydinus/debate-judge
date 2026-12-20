import unittest
import numpy as np

from iq2_dialogue_candidates import before_results, link, window_decision
from iq2_dialogue_audit import overlap, audit


class DialogueCandidateTests(unittest.TestCase):
    def test_unknown_cluster_does_not_modify_mapping(self):
        base = [(0,10,2),(10,20,3),(30,40,2)]
        enroll = [(1,0,10),(3,10,20)]
        turns = [(1,30,40,"discussion")]
        self.assertEqual(audit(base,enroll,turns),
                         audit(base+[(0,10,-1)],enroll,turns))

    def test_window_change_abstains(self):
        self.assertEqual(window_decision([1,1,2]), -1)
        self.assertEqual(window_decision([1,1,-1]), 1)
        self.assertEqual(window_decision([-1,-1]), -1)

    def test_round_one_is_not_final(self):
        parts = [(0,5,"That concludes round one"),
                 (6,12,"A substantive argument"),
                 (13,18,"That concludes round three"),
                 (19,25,"Final tally")]
        self.assertEqual(len(before_results(parts)), 2)

    def test_unknown_speakers_do_not_link(self):
        parts = [(0,5,"local transport costs"),(6,12,"local transport costs")]
        self.assertEqual(link(parts, [0,-1]), [])

    def test_overlap_and_reference_isolation(self):
        self.assertEqual(overlap(0,3,3,5), 0)
        with self.assertRaises(ValueError):
            audit([(0,5,1)], [(1,2,4)], [(1,3,6,"discussion")])

    def test_anchor_mapping_uses_reference(self):
        segments = [(0,10,2),(10,20,3),(30,40,2)]
        result = audit(segments, [(1,0,10),(3,10,20)],
                       [(1,30,40,"discussion")])
        self.assertEqual(result["correct_side"], 1)


if __name__ == "__main__":
    unittest.main()
