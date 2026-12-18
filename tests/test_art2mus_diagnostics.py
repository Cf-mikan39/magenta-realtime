"""Independent numerical/selection guards for the diagnostic experiment."""
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.art2mus_diagnostics import (cosine, cross_track_indices, select_pairs,
                                          token_metrics, window_statistics)


class DiagnosticsTest(unittest.TestCase):
    def test_pooling_variance_identity_and_direction(self):
        a=np.zeros(768,np.float32);a[0]=2
        b=np.zeros(768,np.float32);b[1]=2
        w=np.stack([a,b,a])
        r=window_statistics(w,w.mean(0))
        self.assertAlmostEqual(r['cosine_12'],0.)
        self.assertAlmostEqual(r['cosine_13'],1.)
        self.assertGreater(r['norm_shrink'],0)
        self.assertLess(r['variance_identity_error'],1e-6)
        self.assertAlmostEqual(float(cosine(a,2*a)),1.)

    def test_missing_third_window_is_not_zero_embedding(self):
        w=np.ones((2,768),np.float32)
        r=window_statistics(w,w.mean(0))
        self.assertIsNone(r['cosine_13'])
        self.assertIsNone(r['z3_mean_cosine'])
        self.assertAlmostEqual(r['norm_shrink'],0.)

    def test_cross_track_pairs_are_deterministic_no_self(self):
        a,b=cross_track_indices(73)
        self.assertTrue(np.all(a!=b))
        np.testing.assert_array_equal(np.sort(b),np.arange(73))
        np.testing.assert_array_equal(a,cross_track_indices(73)[0])

    def test_selection_excludes_test_and_duplicate_sources(self):
        pairs=[SimpleNamespace(pair_id=str(i),split='train' if i<9 else 'test') for i in range(10)]
        image=SimpleNamespace(pairs=pairs,manifest={'refs':{str(i):{'key':str(i//2)} for i in range(10)}})
        audio=SimpleNamespace(manifest={
            'refs':{str(i):{'key':str(i)} for i in range(10)},
            'entries':{str(i):{'windows_shape':[3,768], 'window_intervals':[
                {'start_seconds':10*j,'end_seconds':10*j+10} for j in range(3)]} for i in range(10)}},
            target_key=lambda k:k)
        selected=select_pairs(image,audio,count=4)
        self.assertTrue(all(p.split=='train' for p in selected))
        self.assertEqual(len({int(p.pair_id)//2 for p in selected}),4)
        self.assertEqual([p.pair_id for p in selected],[p.pair_id for p in select_pairs(image,audio,count=4)])

    def test_position_match_is_not_sequence_accuracy(self):
        a=np.zeros((2,12),np.int32);b=a.copy();b[:,0]=1
        r=token_metrics(a,b)
        self.assertAlmostEqual(r['match_rate_first_6'],5/6)
        self.assertEqual(r['whole_sequence_first_6'],0.)


if __name__=='__main__':
    unittest.main()
