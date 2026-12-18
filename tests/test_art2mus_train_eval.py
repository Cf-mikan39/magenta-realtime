"""Guards for centered metrics, common-gallery positives/ties, and no Test evaluation."""
from pathlib import Path
import unittest

import numpy as np

from scripts.art2mus_train_eval import centered_cosines, embedding_extra, evaluate, shared_retrieval


class TrainEvalTest(unittest.TestCase):
    def test_common_gallery_preserves_multi_positives_and_unique_images(self):
        gallery=np.array([[1.,0.],[0.,1.],[-1.,0.]])
        rows=[{'image_key':'same','audio_key':'a'}, {'image_key':'same','audio_key':'b'},
              {'image_key':'other','audio_key':'c'}]
        p=np.array([[0.,1.],[0.,1.],[-1.,0.]])
        m,detail=shared_retrieval(p,rows,gallery,['a','b','c'],chunk=1)
        self.assertEqual(m['unique_images'],2)
        self.assertEqual(m['recall_at_1'],1.)
        self.assertEqual(detail[0]['positive_count'],2)
        self.assertEqual(m,shared_retrieval(p,rows,gallery,['a','b','c'],chunk=1)[0])

    def test_gallery_ties_are_stable_and_chunk_invariant(self):
        gallery=np.array([[1.,0.],[1.,0.],[0.,1.]])
        rows=[{'image_key':'i','audio_key':'b'},{'image_key':'j','audio_key':'c'}]
        p=np.array([[1.,0.],[0.,1.]])
        m,a=shared_retrieval(p,rows,gallery,['a','b','c'],chunk=1)
        _,b=shared_retrieval(p,rows,gallery,['a','b','c'],chunk=2)
        self.assertEqual(a,b)
        self.assertEqual(a[0]['rank'],2)
        self.assertEqual(m['recall_at_1'],.5)

    def test_constant_baseline_has_image_specific_positives(self):
        rows=[{'image_key':str(i),'audio_key':str(i)} for i in range(6)]
        p=np.repeat(np.array([[1.,0.]]),6,axis=0)
        g=np.array([[1.,0.],[.8,.2],[.5,.5],[0.,1.],[-1.,1.],[-1.,0.]])
        m,_=shared_retrieval(p,rows,g,list(map(str,range(6))))
        self.assertAlmostEqual(m['recall_at_1'],1/6)
        self.assertAlmostEqual(m['recall_at_5'],5/6)

    def test_centering_excludes_small_norms_without_imputation(self):
        p=np.array([[2.,0.],[1.,0.],[1.+1e-10,0.]])
        t=np.array([[3.,0.],[2.,0.],[2.,0.]])
        values,m=centered_cosines(p,t,np.array([1.,0.]))
        self.assertAlmostEqual(values[0],1.)
        self.assertTrue(np.isnan(values[1:]).all())
        self.assertEqual(m['valid'],1)
        self.assertEqual(m['excluded'],2)

    def test_loss_matches_existing_torch_loss(self):
        import torch
        from projection.model import loss_terms
        rng=np.random.default_rng(42)
        p=rng.normal(size=(7,768)).astype(np.float32)
        t=rng.normal(size=(7,768)).astype(np.float32)
        weights={'mse_weight':1.,'cosine_weight':.1,'norm_weight':0.}
        result=embedding_extra(p,t,t.mean(0),weights)
        reference=float(loss_terms(torch.from_numpy(p),torch.from_numpy(t),weights)[0].mean())
        self.assertAlmostEqual(result['total_loss'],reference,places=6)

    def test_test_split_is_refused_before_model_or_cache_access(self):
        with self.assertRaises(ValueError):
            evaluate(Path('/not-read'),'P-A1','test')


if __name__=='__main__':
    unittest.main()
