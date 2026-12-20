import unittest
from unittest.mock import patch
import numpy as np

import iq2_audio


class FeatureFreshnessTests(unittest.TestCase):
    def test_changed_text_is_encoded_again(self):
        class Vectorizer:
            def transform(self, texts):
                return np.array([len(t) for t in texts], dtype="float32")[:,None]

        class Encoder:
            def __init__(self, _):
                self.vec = self.v = Vectorizer()
                self.role, self.q = "role", "quality"

        def infer(model, x):
            return np.repeat(x, 9 if model == "role" else 1, axis=1)

        a = [[["a"]*4, ["b"]*4]]
        b = [[["longer"]*4, ["b"]*4]]
        with patch.object(iq2_audio, "Encoder", Encoder), patch.object(iq2_audio, "infer", infer):
            first = iq2_audio.features(__import__("pathlib").Path("archive"), a)
            second = iq2_audio.features(__import__("pathlib").Path("archive"), b)
        self.assertFalse(np.array_equal(first, second))


if __name__ == "__main__":
    unittest.main()
