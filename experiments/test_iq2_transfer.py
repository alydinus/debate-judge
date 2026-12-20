import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from iq2_transfer import pool, read_sides, verdict


class TransferTests(unittest.TestCase):
    def test_independent_top_per_criterion(self):
        x = np.array([[1, 0, 1], [0, 2, 0], [2, 1, 0], [0, 0, 2]])
        np.testing.assert_allclose(pool(x, 3), [1, 1, 1])
        np.testing.assert_allclose(pool(x, 0), x.mean(0))
        np.testing.assert_allclose(pool(x[:1], 3), x[0])

    def test_symmetry_and_tie(self):
        a, b = [2, 1, 2], [2, 2, 2]
        self.assertEqual(verdict(a, b), "against")
        self.assertEqual(verdict(b, a), "for")
        self.assertEqual(verdict(a, [1, 2, 2]), "tie")

    def test_metadata_and_moderator_ignored(self):
        line = "This is a quoted sentence."
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample"
            path.write_text("\n".join(json.dumps(dict(root="x", text=line,
                meta=dict(speakertype=s, winner="against")))
                for s in ("mod", "against", "for")))
            self.assertEqual(read_sides(path), {"x": {"against": [line], "for": [line]}})


if __name__ == "__main__":
    unittest.main()
