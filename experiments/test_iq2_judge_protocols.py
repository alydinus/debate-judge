import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from iq2_judge_protocols import evaluate, grouped_predictions, linked_coverage


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.full = np.arange(24, dtype=float).reshape(4, 2, 3)
        self.closing = self.full * 3 + 100
        self.y = np.arange(4, dtype=float)
        self.groups = np.arange(4)

    @staticmethod
    def predict(x, cfg):
        return x

    def test_destination_and_training_inputs_are_distinct(self):
        calls = []
        def fit(x, y, alpha, penalty):
            calls.append((x.copy(), y.copy()))
            return {}
        with patch("iq2_judge_protocols.fit", side_effect=fit), \
                patch("iq2_judge_protocols.predict", side_effect=self.predict):
            p = evaluate(self.full, self.closing, self.y, [0, 1], [2, 3], self.groups)
        np.testing.assert_array_equal(calls[0][0], self.closing[:2])
        np.testing.assert_array_equal(calls[1][0], self.full[:2])
        np.testing.assert_array_equal(calls[2][1], [0, 1, 0, 1])
        np.testing.assert_array_equal(p["closing_to_full"],
                                      25*(self.full[2:, 0]-self.full[2:, 1]).sum(-1))
        np.testing.assert_array_equal(p["closing_to_closing"],
                                      25*(self.closing[2:, 0]-self.closing[2:, 1]).sum(-1))
        self.assertFalse(np.array_equal(p["closing_to_closing"], p["closing_to_full"]))

    def test_rejects_group_overlap(self):
        with self.assertRaises(ValueError):
            evaluate(self.full, self.closing, self.y, [0], [1], np.array([0, 0, 2, 3]))

    def test_held_target_isolation(self):
        def fit(x, y, alpha, penalty):
            return float(y.mean())
        def predict(x, cfg):
            return x * cfg
        with patch("iq2_judge_protocols.fit", side_effect=fit), \
                patch("iq2_judge_protocols.predict", side_effect=predict):
            a = grouped_predictions(self.full, self.closing, self.y, self.groups)
            changed = self.y.copy()
            changed[0] = 100
            b = grouped_predictions(self.full, self.closing, changed, self.groups)
        for mode in a:
            self.assertEqual(a[mode][0], b[mode][0])

    def test_linked_coverage_rejects_overlaps_and_unknown_sides(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"1.judge.json").write_text(json.dumps(
                dict(status="reviewed_text", sides=[[[0, 10]], [[20, 30]]])))
            pairs = [dict(question=[1, 5], answer=[21, 25]),
                     dict(question=[1, 22], answer=[21, 25]),
                     dict(question=[1, 5], answer=[12, 25])]
            (root/"1.response.json").write_text(json.dumps(
                dict(transcript="full", pairs=pairs)))
            self.assertEqual(linked_coverage(root, [1]),
                             dict(pairs=3, episodes=1, eligible=1))
