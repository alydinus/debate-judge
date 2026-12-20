import json
import tempfile
import unittest
from pathlib import Path

from iq2_full_asr import transcribe, valid_file, valid_rows


class FullAsrTests(unittest.TestCase):
    def test_rejects_partial_or_invalid_transcripts(self):
        for rows in ([], [[0, 5, ""]], [[2, 1, "x"]],
                     [[0, 1, "x"], [0, float("nan"), "y"]],
                     [[2, 3, "x"], [1, 4, "y"]], [[0, 105, "x"]],
                     [[40, 100, "x"]], [[0, 60, "x"]]):
            self.assertFalse(valid_rows(rows, 100), rows)

    def test_valid_edges_and_overlapping_segments(self):
        self.assertTrue(valid_rows([[0, 52, "x"], [50, 99, "y"]], 100))

    def test_invalid_file_and_empty_batch(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"transcript.json"
            self.assertFalse(valid_file(path))
            path.write_text("{", encoding="utf-8")
            self.assertFalse(valid_file(path))
            path.write_text(json.dumps([[0, 100, "x"]]), encoding="utf-8")
            self.assertTrue(valid_file(path, 100))
            transcribe(Path(d), [])
