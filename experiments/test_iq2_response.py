import unittest

from iq2_response import redact, clip, validate_split, shingles


class ResponseTests(unittest.TestCase):
    def test_shingles_ignore_case_and_punctuation(self):
        self.assertEqual(shingles("One two three four five six seven eight."),
                         shingles("one two three four five six seven eight"))

    def test_split_checks_negative_as_well_as_positive(self):
        train = [("a", "question a", "answer a", "negative a")]
        with self.assertRaises(ValueError):
            validate_split(train, [("b", "question b", "answer b", "negative a")])
        with self.assertRaises(ValueError):
            validate_split(train, [("a", "question b", "answer b", "negative b")])
        with self.assertRaises(ValueError):
            validate_split([("a", "one two three four five six seven eight nine", "x", "y")],
                           [("b", "other", "two three four five six seven eight nine", "z")])
        validate_split(train, [("b", "question b", "answer b", "negative b")])

    def test_clip_rejects_missing_markers(self):
        self.assertEqual(clip("before start middle end after", ["start", "end"]),
                         "start middle ")
        with self.assertRaises(ValueError):
            clip("text", ["missing", ""])

    def test_redaction(self):
        self.assertEqual(redact("Ann Lee spoke. Ann replied.", ["Ann", "Ann Lee"]),
                         "  spoke.   replied.")
        self.assertEqual(redact("annual", ["Ann"]), "annual")
        with self.assertRaises(ValueError):
            redact("text", [])


if __name__ == "__main__":
    unittest.main()
