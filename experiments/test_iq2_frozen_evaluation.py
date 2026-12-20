import json
import tempfile
import unittest
from pathlib import Path

from iq2_frozen_evaluation import clean_first, overlap_counts, participant_texts


class FrozenEvaluationTests(unittest.TestCase):
    def test_first_words_in_order_and_fixed_blocks(self):
        words = ["word" + chr(97+i % 26) for i in range(120)]
        blocks = clean_first([" ".join(words)])
        self.assertEqual([len(b.split()) for b in blocks], [25]*4)
        self.assertEqual(" ".join(blocks).split(), words[:100])

    def test_result_and_short_input_fail_closed(self):
        with self.assertRaises(ValueError):
            clean_first(["The winner was announced."])
        with self.assertRaises(ValueError):
            clean_first(["A short statement."])

    def test_meta_sentences_are_skipped(self):
        blocks = clean_first(["I support the motion. " + "ordinary " * 110])
        self.assertNotIn("motion", " ".join(blocks))

    def test_only_participant_text_is_routed(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"utterances.jsonl"
            rows = [dict(root="r", meta=dict(speakertype=s), text=s)
                    for s in ("host", "against", "for", "mod")]
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            self.assertEqual(participant_texts(path),
                             {"r": {"against": ["against"], "for": ["for"]}})

    def test_overlap_detects_shared_sequence(self):
        phrase = "one two three four five six seven eight"
        self.assertEqual(overlap_counts([[[phrase], ["other"]]],
                                        {"r": {"for": [phrase]}}), {"r": True})
