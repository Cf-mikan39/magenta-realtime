import unittest
import numpy as np

from scripts.art2mus_postval import decode, scaled, scaling_constants, extract_codebooks


class PostvalMathTest(unittest.TestCase):
    def test_train_only_calibration_and_positive_scale_invariance(self):
        train_prediction=np.array([[3.,0.],[0.,4.]],np.float32)
        train_teacher=2*train_prediction
        calibration=scaling_constants(train_prediction,train_teacher)
        self.assertEqual(calibration['A1_scale'],2.)
        self.assertEqual(calibration['teacher_mean_norm'],7.)
        validation=np.array([[1.,2.],[2.,-1.]],np.float32)
        original=validation.copy()
        for method in ('A0','A1','A2'):
            result=scaled(validation,method,calibration)
            np.testing.assert_allclose(result/np.linalg.norm(result,axis=1)[:,None],
                                       original/np.linalg.norm(original,axis=1)[:,None],atol=1e-7)
            if method=='A2':np.testing.assert_allclose(np.linalg.norm(result,axis=1),7.,atol=1e-6)
        np.testing.assert_array_equal(validation,original)
        np.testing.assert_array_equal(scaled(validation,'A0',calibration),original)

    def test_zero_features_are_rejected_instead_of_infinite_scale(self):
        with self.assertRaises(ValueError):scaling_constants(np.zeros((2,3)),np.ones((2,3)))
        with self.assertRaises(ValueError):scaled(np.zeros((2,3)),'A2',{'teacher_mean_norm':7.})

    def test_decode_sums_real_codeword_vectors_for_selected_depth(self):
        books=np.arange(12*4*3,dtype=np.float32).reshape(12,4,3)
        tokens=np.stack([np.arange(12)%4,(np.arange(12)+1)%4]).astype(np.int32)
        for depth in (6,12):
            expected=np.stack([sum((books[i,t[i]] for i in range(depth)),np.zeros(3,np.float32)) for t in tokens])
            np.testing.assert_array_equal(decode(tokens,books,depth),expected)
        invalid=tokens.copy();invalid[0,0]=-1
        with self.assertRaises(ValueError):decode(invalid,books,6)
        with self.assertRaises(ValueError):decode(tokens,books,0)

    def test_graph_inspector_pairs_each_fc_with_following_gather_and_handles_last_level(self):
        class Quantizer:
            def __init__(self):
                self.values={};self.details=[];self.ops=[]
                zero=np.zeros((1024,768),np.float32)
                for level in range(12):
                    w,b,c=1+3*level,2+3*level,3+3*level
                    self.values.update({w:zero,b:np.zeros(1024,np.float32),c:zero})
                    for i in (w,b,c):self.details.append({'index':i,'name':str(i),'shape':np.array(self.values[i].shape)})
                    self.ops.append({'index':2*level,'op_name':'FULLY_CONNECTED','inputs':[0,w,b]})
                    if level<11:self.ops.append({'index':2*level+1,'op_name':'GATHER','inputs':[c,100+level]})
            def get_tensor_details(self):return self.details
            def _get_ops_details(self):return self.ops
            def get_tensor(self,i):return self.values[i]
        books,metadata=extract_codebooks(Quantizer())
        self.assertEqual(books.shape,(12,1024,768))
        self.assertEqual([m['gather_max_abs_error'] for m in metadata[:11]],[0.]*11)
        self.assertIsNone(metadata[11]['gather_max_abs_error'])


if __name__=='__main__':unittest.main()
