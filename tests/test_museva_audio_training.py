"""CPU-only artificial regression/cache integration; never start W&B."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from projection.direct_text_data import save,array,digest,identity,read
from projection.museva_audio_data import SCHEMA,SPACE,POLICY
from projection.museva_audio_training import train_audio,evaluate_audio,check_legacy
from projection.training import load_checkpoint,save_checkpoint
from projection.inference import ProjectionPredictor

ROOT=Path(__file__).resolve().parents[1]


class TrainingTests(unittest.TestCase):
    def test_train_best_audio_checkpoint_determinism_and_old_val_evaluation(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);cache=root/'cache';cache.mkdir()
            rows=[{'id':str(i),'split':'train' if i<6 else 'val','group_id':str(i),'image_key':str(i)} for i in range(10)]
            ds={'schema':SCHEMA,'fingerprint':'synthetic-fp','image_dataset_fingerprint':'original-10','rows':rows}
            rng=np.random.RandomState(1);y=rng.normal(2,1,(10,768)).astype(np.float32)
            windows=np.repeat(y[:,None],3,1);y=windows.mean(1)
            array(cache/'features.npy',y);array(cache/'windows.npy',windows)
            assets={k:'mock-sha-'+str(i) for i,k in enumerate(('audio_preprocessor.tflite','music_encoder.tflite','pretrained_vector_quantizer.tflite'))}
            ym={'schema':SCHEMA,'space':SPACE,'normalization':'raw','status':'complete','dataset_fingerprint':ds['fingerprint'],
                'teacher_policy':POLICY,'ids':[r['id'] for r in rows],'splits':[r['split'] for r in rows],
                'features_sha256':digest(cache/'features.npy'),'windows_sha256':digest(cache/'windows.npy'),
                'assets':assets,'audio_sha256':['sha'+str(i) for i in range(10)],'synthetic':True}
            ym['fingerprint']=identity(ym);save(cache/'manifest.json',ym)
            features={};configs={};image_contracts={}
            for kind,dim in (('clip',512),('imagebind',1024)):
                x=rng.normal(size=(10,dim)).astype(np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True)
                image_contracts[kind]={'name':kind,'dimension':dim,'synthetic':True}
                features[kind]=(x,{'fingerprint':kind+'-fp','contract':image_contracts[kind]})
                c=read(ROOT/'projection/configs/direct_audio/museva'/('museva_audio_'+kind+'.json'))
                c['projection']['hidden_dim']=16;c['training'].update(epochs=2,batch_size=3,num_threads=1)
                c['wandb']['enabled']=False
                configs[kind]=root/(kind+'.json');save(configs[kind],c)
            with patch('projection.museva_audio_training.image_features',side_effect=lambda ds,phase,kind:features[kind]):
                for kind in features:train_audio(ds,root,cache,root/kind,configs[kind],'cpu')
                train_audio(ds,root,cache,root/'repeat',configs['clip'],'cpu')
                cp=load_checkpoint(root/'clip/best.pt');repeat=load_checkpoint(root/'repeat/best.pt')
                self.assertEqual(cp['output_space'],SPACE);self.assertTrue(cp['synthetic']);self.assertEqual(cp['schema_version'],1)
                self.assertEqual(cp['dataset_fingerprint'],ds['fingerprint']);self.assertEqual(cp['teacher_policy'],POLICY)
                for k in cp['state_dict']:self.assertTrue(torch.equal(cp['state_dict'][k],repeat['state_dict'][k]))
                np.testing.assert_array_equal(cp['train_mean'].numpy(),y[:6].astype(np.float64).mean(0).astype(np.float32))
                self.assertEqual(read(root/'clip/summary.json')['last_epoch'],2)
                p=ProjectionPredictor(root/'clip/best.pt','cpu')
                self.assertEqual(p.predict_features(features['clip'][0],image_contracts['clip']).shape,(10,768))
                wrong={**cp,'output_space':'musiccoca_text_raw'};save_checkpoint(root/'wrong.pt',wrong)
                with self.assertRaises(ValueError):load_checkpoint(root/'wrong.pt')
                check_legacy(cp,image_contracts['clip'],assets)
                with self.assertRaises(ValueError):check_legacy(cp,image_contracts['clip'],{'changed':'sha'})
                legacy={kind:root/kind/'best.pt' for kind in features}
                m=evaluate_audio(ds,root,cache,root,legacy,'cpu')
                self.assertEqual(m['splits']['val']['old_clip']['embedding']['count'],4)
                self.assertNotIn('old_clip',m['splits']['train'])
                self.assertIn('clip_shuffled',m['splits']['val'])
                self.assertIsNone(m['splits']['val']['mean_audio']['embedding']['centered_cosine'])
                self.assertEqual(m['checkpoints']['clip']['sha256'],digest(root/'clip/best.pt'))


if __name__=='__main__':unittest.main()
