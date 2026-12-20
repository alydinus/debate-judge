"""Tests for the offline attribution audit, no audio or participant data required."""
import unittest

import numpy as np

from iq2_voice import assess, assign, intervals, consistency


class AttributionTests(unittest.TestCase):
    def test_only_whole_windows(self):
        np.testing.assert_array_equal(intervals(4, [[1,1,18]]), [-1,1,1,-1])
        with self.assertRaises(ValueError):
            intervals(3, [[1,0,12],[2,6,18]])

    def test_reject_ambiguous_and_unknown(self):
        x = np.eye(6)
        v = np.vstack([x, (x[1]+x[3])/np.sqrt(2), x[2]])
        labels = np.array([0,1,2,3,4,-1,-1,-1])
        np.testing.assert_array_equal(assign(v,labels)[5:], [-1,-1,2])
        with self.assertRaises(ValueError):
            assign(v, np.zeros(len(v)))

    def test_switches_in_halves(self):
        ref = np.eye(5)
        v = np.vstack([ref, ref[[1,3,4]]])
        short = ref[[1,1,3,0,4,1]]
        spec = dict(enroll=[[i,i*6,(i+1)*6] for i in range(5)], middle=[30,48])
        self.assertEqual(consistency(v,short,spec),
                         dict(total=3, accepted=3, confirmed=1, opposing_side=1, host_in_half=1))
        spec["middle"] = [24,42]
        with self.assertRaises(ValueError):
            consistency(v,short,spec)

    def test_side_and_person_are_distinct(self):
        v = np.vstack([np.eye(5), np.eye(5)[[2,4,0,1]]])
        spec = dict(enroll=[[i,i*6,(i+1)*6] for i in range(5)],
                    speeches=[[1,30,36],[4,36,42]],host=[[0,42,48]],
                    audience=[[0,48,54]])
        r = assess(v,spec)
        self.assertEqual(r["speeches"]["correct_side"], 2)
        self.assertEqual(r["speeches"]["correct_person"], 1)
        self.assertEqual(r["host"]["accepted"], 0)
        self.assertEqual(r["audience"]["accepted"], 1)
        spec["host"] = [[0,30,36]]
        with self.assertRaises(ValueError):
            assess(v, spec)


if __name__ == "__main__":
    unittest.main()
