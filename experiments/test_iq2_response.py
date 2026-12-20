import unittest

from iq2_response import redact, clip


class ResponseTests(unittest.TestCase):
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
