import unittest
from pathlib import Path
import tempfile
import numpy as np
from iq2_audio import gain, text_only, slice_pair, fit, predict, cross_validate, rss


class AudioTests(unittest.TestCase):
    def test_change_not_final_majority(self):
        self.assertGreater(gain(10, 32, 60, 58), 0)
        self.assertEqual(gain(30, 40, 40, 50), 0)
        self.assertRaises(ValueError, gain, 70, 55, 50, 40)

    def test_repeats(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"rss"
            p.write_text("<rss><item><title>#8 - original</title></item>"
                         "<item><title>#8 - repeat</title></item></rss>")
            self.assertEqual(len(rss(p)[8]), 2)

    def test_announcements_and_order(self):
        words = "public transit provides reliable services " * 25
        items = [[0, words], [1, "The vote was 55%."], [2, words.replace("public","local")],
                 [3, "The winner is announced."]]
        a = slice_pair(items, (0,1,2,3))
        self.assertEqual(a[0], text_only([words, items[1][1], items[-1][1]]))
        self.assertEqual(a[::-1], slice_pair(items, (2,3,0,1)))
        self.assertRaises(ValueError, slice_pair, items, (0,3,2,4))

    def test_held_out_fit_and_symmetry(self):
        x = np.random.default_rng(2).random((6,2,3,2))
        y = np.array([3,-22,7,6,8,-11], dtype="float32")
        p = cross_validate(x,y,.35,.1)
        cfg = fit(x[1:], y[1:], .35)
        g = predict(x,cfg)
        np.testing.assert_allclose(g[:,::-1], predict(x[:,::-1],cfg))
        self.assertAlmostEqual(p[0],25*(g[0,0]-g[0,1]).sum(),places=4)
        y[0] *= -10
        self.assertAlmostEqual(p[0],cross_validate(x,y,.35,.1)[0],places=5)


if __name__ == "__main__":
    unittest.main()
