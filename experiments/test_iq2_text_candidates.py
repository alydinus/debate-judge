import unittest

from iq2_text_candidates import propose


class TextCandidateTests(unittest.TestCase):
    def test_candidates_are_unverified_and_have_no_outcome(self):
        result = propose([[0, 2, "How does that policy work?"],
                          [2, 6, "The policy changes how people access public services."]])
        self.assertEqual(len(result), 1)
        self.assertEqual(set(result[0]), {"question", "response", "status"})
        self.assertEqual(result[0]["status"], "unverified")

    def test_rejects_outcomes_and_bad_boundaries(self):
        answer = "The policy changes how people access public services."
        self.assertFalse(propose([[0, 2, "Who won the vote?"], [2, 6, answer]]))
        self.assertFalse(propose([[0, 2, "How does it work?"], [1, 6, answer]]))
        self.assertFalse(propose([[0, 2, "How does it work?"],
                                  [2, 6, "The final results were announced to the audience today."]]))
