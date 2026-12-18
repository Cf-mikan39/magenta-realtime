"""Artificial WAVs/arrays only: no pretrained inference or Test media reads."""
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from test_museva_direct_text import Fixture, synthetic_cache
from projection import direct_text_data as d
from projection import museva_audio_data as a
from projection.museva_audio_metrics import retrieval,token_metrics,rvq_evaluate
from projection.direct_text_metrics import embedding_metrics
from scripts import museva_direct_audio as cli


class AudioFixture(Fixture):
    def setup_audio(self,short=False):
        for split in ('train','valid'):
            (self.dsroot/split/'audio').mkdir()
            for i,r in enumerate(self.rows[split]):
                rate=8000;seconds=20 if short and split=='train' and i==0 else 31
                t=np.arange(rate*seconds,dtype=np.float32)/rate
                samples=np.stack((.1*np.sin(t*(i+1)*300),.2*np.cos(t*(i+2)*100)),axis=1)
                p=self.dsroot/split/'audio'/(r['id']+'.wav');sf.write(p,samples,rate,subtype='FLOAT')
                r['audio']={'path':str(p.relative_to(self.dsroot)),'num_bytes':p.stat().st_size}
            self.write_rows(split)
        ds,_=self.audited();self.phase=self.root/'phase';(self.phase/'dataset_audit').mkdir(parents=True)
        d.save(self.phase/'dataset_audit/dataset.json',ds)
        return ds

    def audio_ds(self,**kwargs):
        return a.static_audit(self.phase,self.dsroot,expected=(6,4),**kwargs)


class DataTests(AudioFixture):
    def test_static_headers_only_and_no_test_audio(self):
        self.setup_audio()
        with patch.object(sf,'read',side_effect=AssertionError('waveform decoded during static audit')):
            ds,s=self.audio_ds()
        self.assertEqual(s['counts'],{'train':6,'val':4});self.assertEqual(s['under30_count'],0)
        self.assertEqual(s['test_files_read'],0)
        p=self.root/'audio.json';d.save(p,ds);self.assertEqual(a.load_audio_dataset(p),ds)
        ds['teacher_policy']={};ds['fingerprint']=d.identity({k:v for k,v in ds.items() if k!='fingerprint'})
        p.write_text(json.dumps(ds))
        with self.assertRaises(ValueError):a.load_audio_dataset(p)

    def test_short_requires_exact_user_approval_and_preserves_image_order(self):
        images=self.setup_audio(short=True);ds,s=self.audio_ds()
        self.assertEqual(s['active_under30_count'],1);self.assertEqual(len(ds['rows']),10)
        short=self.rows['train'][0]['id']
        with self.assertRaises(ValueError):self.audio_ds(approved_exclusions=['other'])
        ds,s=self.audio_ds(approved_exclusions=[short])
        self.assertEqual(s['counts'],{'train':5,'val':4});self.assertEqual(s['active_under30_count'],0)
        (self.phase/'caches').mkdir();original,m=synthetic_cache(self.phase/'caches',images,'clip',512)
        values,reused=a.image_features(ds,self.phase,'clip')
        np.testing.assert_array_equal(values,original[1:]);self.assertEqual(reused['fingerprint'],m['fingerprint'])
        ds['rows'].reverse()
        with self.assertRaises(ValueError):a.image_features(ds,self.phase,'clip')

    def test_metadata_size_and_id_mismatch_blocked(self):
        self.setup_audio();self.rows['train'][0]['audio']['num_bytes']+=1;self.write_rows('train')
        # First the Phase1 metadata SHA is invalid, never silently regenerated.
        with self.assertRaisesRegex(ValueError,'metadata changed'):self.audio_ds()
        row={'id':'bad','split':'val','audio':{'path':'../escape.wav'}}
        with self.assertRaises(ValueError):a.audio_path(self.dsroot,row)

    def test_full_decode_and_cross_split_pcm_leak_stops(self):
        self.setup_audio();ds,_=self.audio_ds()
        # WAVs with the same i across splits are intentionally identical.
        with self.assertRaisesRegex(ValueError,'audit blocked'):a.decode_audit(ds,self.root/'decode')
        result=d.read(self.root/'decode/full.json')
        self.assertGreater(result['pcm_duplicates']['cross_split_groups'],0)
        self.assertEqual(result['status'],'blocked')

    def test_actual_audio_preprocessing_three_windows_and_raw_mean(self):
        from magenta_rt import musiccoca,audio
        self.setup_audio();ds,_=self.audio_ds();ds['rows']=ds['rows'][:1]
        ds['fingerprint']=d.identity({k:v for k,v in ds.items() if k!='fingerprint'})
        decoded=a.decode_audit(ds,self.root/'decode')
        class Fake(musiccoca.MusicCoCaBase):
            def __init__(self):super().__init__(musiccoca.MusicCoCaConfiguration());self.seen=[]
            def _embed_batch_text(self,*args,**kwargs):raise AssertionError('Text/Mapper used')
            def _embed_batch_clips(self,clips):
                self.seen.append(clips.copy())
                return np.arange(1,769,dtype=np.float32)[None,:]+np.arange(len(clips),dtype=np.float32)[:,None]*10
            def tokenize(self,values):raise AssertionError('RVQ not needed for teacher')
        fake=Fake();values,m=a.build_audio_cache(ds,decoded,self.root,self.root/'cache',fake)
        original=audio.Waveform.from_file(ds['rows'][0]['audio_path'])
        expected=original[:240000].as_mono().resample(16000).samples[:,0].reshape(3,160000)
        np.testing.assert_array_equal(fake.seen[0],expected)
        np.testing.assert_array_equal(values[0],np.arange(1,769,dtype=np.float32)+10)
        self.assertTrue(m['synthetic']);self.assertGreater(m['norms'][0],1)
        np.testing.assert_array_equal(a.open_audio_cache(ds,self.root/'cache')[0],values)
        p=self.root/'cache/manifest.json';m['space']='musiccoca_text_raw'
        m['fingerprint']=d.identity({k:v for k,v in m.items() if k!='fingerprint'});p.write_text(json.dumps(m))
        with self.assertRaises(ValueError):a.open_audio_cache(ds,self.root/'cache')


class MetricsTests(unittest.TestCase):
    def test_pair_and_annotation_group_recall_are_separate(self):
        teachers=np.eye(3,768,dtype=np.float32)
        rows=[{'id':str(i),'group_id':str(i//2),'audio_key':str(i)} for i in range(3)]
        r=retrieval(teachers[[1,0,2]],teachers,rows)
        self.assertAlmostEqual(r['strict_pair']['recall']['1'],1/3)
        self.assertEqual(r['annotation_group']['recall']['1'],1)
        self.assertAlmostEqual(r['strict_pair']['random_expected_recall']['1'],1/3)
        self.assertGreater(r['strict_pair']['mean_rank'],1)

    def test_byte_duplicates_unique_gallery_and_mean_center(self):
        t=np.eye(3,768,dtype=np.float32);t[1]=t[0]
        rows=[{'id':str(i),'group_id':str(i),'audio_key':str(0 if i<2 else 2)} for i in range(3)]
        self.assertEqual(retrieval(t,t,rows)['gallery_size'],2)
        mean=t.astype(np.float64).mean(0).astype(np.float32)
        result=embedding_metrics(np.broadcast_to(mean,t.shape),t,mean)
        self.assertIsNone(result['centered_cosine']);self.assertEqual(result['centered_defined_count'],0)

    def test_rvq_counts_entropy_and_raw_input_unchanged(self):
        t=np.tile(np.arange(12,dtype=np.int32),(3,1));p=t.copy();p[1,0]=999
        scores=token_metrics(p,t)
        self.assertAlmostEqual(scores['rvq6_match'],17/18);self.assertEqual(scores['unique_rvq6'],2)
        self.assertGreater(scores['levels'][0]['entropy_bits'],0)
        with self.assertRaises(ValueError):token_metrics(p.astype(np.float32),t)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'evaluation/embedding').mkdir(parents=True);resources=root/'models';resources.mkdir()
            (resources/'pretrained_vector_quantizer.tflite').write_bytes(b'SYNTHETIC')
            raw=np.full((3,768),4.,np.float32);d.array(root/'evaluation/embedding/raw.npy',raw)
            item={'array':'raw.npy','array_sha256':d.digest(root/'evaluation/embedding/raw.npy'),'normalization':'raw','space':a.SPACE}
            d.save(root/'evaluation/embedding/metrics.json',{'splits':{'val':{'oracle':item,'clip':item}}})
            def tokenize(values):np.testing.assert_array_equal(values,raw);return t
            result=rvq_evaluate(root,resources,SimpleNamespace(tokenize=tokenize))
            self.assertEqual(result['splits']['val']['clip']['rvq12_exact'],1)


class OrchestrationTests(unittest.TestCase):
    def test_default_never_runs_real_workers_and_internal_requires_flag(self):
        config=cli.load_config(cli.DEFAULT)
        plan={'signature':'mock','static_audit':{},'environments':{'projection':{'training':{}}},'gpu_inventory':'mock'}
        with patch.object(cli,'preflight',return_value=({},plan)),patch.object(cli,'run_pipeline',side_effect=AssertionError('run')),patch('sys.stdout',io.StringIO()):
            self.assertEqual(cli.main([]),0)
        with patch('sys.stderr',io.StringIO()),self.assertRaises(SystemExit):cli.main(['--worker','audio_cache'])

    def test_config_collision_rejected(self):
        c=d.read(cli.DEFAULT);c['generation_output']=c['output']
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'c.json';d.save(p,c)
            with self.assertRaises(ValueError):cli.load_config(p)

    def test_worker_success_without_artifacts_is_failure(self):
        with tempfile.TemporaryDirectory() as t:
            c=d.read(cli.DEFAULT);c['output']=str(Path(t)/'run');c['report']=str(Path(t)/'report.md')
            with patch.object(cli.subprocess,'run',return_value=SimpleNamespace(returncode=0)),patch.object(cli,'verify_plan'),patch('sys.stdout',io.StringIO()):
                with self.assertRaisesRegex(RuntimeError,'without artifacts'):cli.run_pipeline(c,{}, {'signature':'mock','static_audit':{}})
            self.assertTrue((Path(c['output'])/'logs/failure.json').exists())
            self.assertFalse((Path(c['output'])/'summary.json').exists())

    def test_signature_and_source_changes_block_generation(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);source=root/'input';source.write_text('before')
            p={'sources':{str(source):d.digest(source)},'config':{},'gpu_inventory':'ignored'}
            p['signature']=d.identity({k:v for k,v in p.items() if k!='gpu_inventory'});d.save(root/'plan.json',p)
            self.assertEqual(cli.verify_plan(root),p)
            source.write_text('after')
            with self.assertRaises(ValueError):cli.verify_plan(root)


if __name__=='__main__':unittest.main()
