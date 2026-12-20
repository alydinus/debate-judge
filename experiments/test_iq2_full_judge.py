import unittest
from unittest.mock import patch

import numpy as np

from iq2_full_judge import check_text_split, extract, held_predictions, text_groups


class FullJudgeTests(unittest.TestCase):
    def test_rejects_crossing_and_outcome_segments(self):
        with self.assertRaises(ValueError):
            extract([[0, 10, "a"]], [[2, 10]], ["Alice"])
        with self.assertRaises(ValueError):
            extract([[0, 10, "results " * 120]], [[0, 10]], ["Alice"])
        with self.assertRaises(ValueError):
            extract([], [[0, 10], [9, 20]], ["Alice"])

    def test_samples_clean_blocks_and_redacts_names(self):
        words = " ".join("word" + chr(97+i%26) for i in range(130))
        blocks = extract([[0, 10, "Alice " + words]], [[0, 10]], ["Alice"])
        self.assertEqual([len(b.split()) for b in blocks], [25]*4)
        self.assertNotIn("alice", " ".join(blocks))

    def test_rejects_shared_text(self):
        with self.assertRaises(ValueError):
            check_text_split([[["one two three four five six seven eight"]]],
                             [[["one two three four five six seven eight"]]])

    def test_shared_sequences_are_grouped(self):
        a = [["one two three four five six seven eight"], ["other"]]
        b = [["independent"], ["unrelated"]]
        groups = text_groups([a, b, a], [b, b, b])
        # The repeated short closing strings also become shared only if long enough.
        self.assertEqual(groups[0], groups[2])
        self.assertNotEqual(groups[0], groups[1])

    def test_held_target_cannot_affect_its_prediction(self):
        x = np.arange(12, dtype=float).reshape(3, 2, 2)

        def fake_fit(features, targets, alpha, penalty):
            return float(np.mean(targets))

        def fake_predict(features, config):
            return features + config

        with patch("iq2_full_judge.fit", side_effect=fake_fit), \
                patch("iq2_full_judge.predict", side_effect=fake_predict):
            first = held_predictions(x, x, np.array([1., 2., 3.]))
            second = held_predictions(x, x, np.array([100., 2., 3.]))
        for mode in first:
            self.assertEqual(first[mode][0], second[mode][0])
