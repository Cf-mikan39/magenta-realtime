"""Synthetic/mock only. Never score H1 audio or load real quality models."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from evaluation.h1_quality import audio, pipeline, records, report, worker
from evaluation.h1_quality.common import config, digest, identity, METHODS


def muq_scores(a=2.,b=4.):
    return {'MI':(a+b)/2,'MI_window1':a,'MI_window2':b,
            'TA':-1.,'TA_window1':-2.,'TA_window2':0.,'MI_second_minus_first':b-a}


class AudioTests(unittest.TestCase):
    def test_two_exact_halves_no_gain_adaptation_or_clipping(self):
        c=config()
        wave=np.ones((480000,2),np.float32)*4
        wave[240000:]=2
        windows,audit=audio.from_array(wave,24000,c['audio'],'muq')
        np.testing.assert_array_equal(windows[0],np.full(240000,.5,np.float32))
        np.testing.assert_array_equal(windows[1],np.full(240000,.25,np.float32))
        self.assertEqual(audit['original']['peak'],4)
        self.assertEqual(audit['original']['abs_gt1_samples'],960000)
        self.assertEqual(audit['model_input']['peak'],.5)
        self.assertFalse(audit['padding'])
        self.assertFalse(audit['clip'])

    def test_exact_resampling_lengths_and_reproducible_hashes(self):
        c=config()
        wave,rate=audio.synthetic()
        for backend,samples in [('muq',[240000,240000]),('audiobox',[320000])]:
            first,a=audio.from_array(wave,rate,c['audio'],backend)
            second,b=audio.from_array(wave,rate,c['audio'],backend)
            self.assertEqual([len(v) for v in first],samples)
            self.assertEqual(a,b)
            for x,y in zip(first,second):
                np.testing.assert_array_equal(x,y)

    def test_short_nonfinite_out_of_range_are_errors(self):
        policy=config()['audio']
        wave=np.ones((480000,2),np.float32)
        with self.assertRaises(ValueError):
            audio.from_array(wave[:-1],24000,policy,'muq')
        wave[10,0]=np.nan
        with self.assertRaises(ValueError):
            audio.from_array(wave,24000,policy,'muq')
        wave[:]=16
        with self.assertRaises(ValueError):
            audio.from_array(wave,24000,policy,'muq')


class ResumeTests(unittest.TestCase):
    def test_worker_oom_resume_with_smaller_batch_keeps_failure_and_no_duplicates(self):
        c=config()
        class Model:
            def predict(self, batch):
                if len(batch)>1:
                    raise RuntimeError('CUDA out of memory (MOCK)')
                return [muq_scores()]
        class Cuda:
            @staticmethod
            def max_memory_allocated():return 0
            @staticmethod
            def max_memory_reserved():return 0
        fake_torch=type('FakeTorch',(),{'cuda':Cuda})()
        with tempfile.TemporaryDirectory() as folder:
            c={**c,'output':folder}
            path=Path(folder)/'synthetic';path.write_bytes(b'MOCK, no real WAV')
            rows=[{'sample_id':f'MOCK_{i}','path':str(path),'audio_sha':digest(path)} for i in range(3)]
            with patch('evaluation.h1_quality.worker.frozen',return_value=({'signature':'fixed'},{})), \
                 patch('evaluation.h1_quality.worker.selected_rows',return_value=rows), \
                 patch('evaluation.h1_quality.worker.prepare',return_value=([np.zeros(2),np.zeros(2)],{})), \
                 patch('evaluation.h1_quality.worker.setup',return_value=(Model(),fake_torch)):
                with self.assertRaisesRegex(RuntimeError,'out of memory'):
                    worker.evaluate(c,'muq','generated',2)
                worker.evaluate(c,'muq','generated',1)
                with patch('evaluation.h1_quality.worker.setup',side_effect=AssertionError('Completed rows must not infer')):
                    worker.evaluate(c,'muq','generated',1)
            results=list((Path(folder)/'scores/generated/muq').glob('*.json'))
            self.assertEqual(len(results),3)
            self.assertEqual(len(list((Path(folder)/'attempts').rglob('failed.json'))),1)
            self.assertTrue(all(json.loads(p.read_text())['operational']['batch_size']==1 for p in results))

    def test_raw_out_of_scale_predictions_retained_and_resume_verified(self):
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder)
            audio_path=folder/'audio';audio_path.write_bytes(b'unchanged synthetic bytes')
            row={'sample_id':'MOCK','path':str(audio_path),'audio_sha':digest(audio_path)}
            path=folder/'score.json'
            value=records.publish(path,'fixed_protocol','muq',row,muq_scores(7,9),{}, {'batch_size':2})
            self.assertEqual(value['scores']['MI'],8)
            self.assertEqual(value['scores']['TA'],-1)
            self.assertEqual(records.checked(path,'fixed_protocol','muq',row,check_audio=True),value)
            with self.assertRaises(ValueError):
                records.checked(path,'changed_gain_or_model','muq',row)
            with self.assertRaises(ValueError):
                records.publish(path,'fixed_protocol','muq',row,muq_scores(1,2),{}, {'batch_size':1})
            audio_path.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                records.checked(path,'fixed_protocol','muq',row,check_audio=True)

    def test_tampered_result_and_nonfinite_scores_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'result.json'
            row={'sample_id':'MOCK'}
            value=records.publish(path,'contract','muq',row,muq_scores(),{}, {})
            value['scores']['MI']=0
            path.write_text(json.dumps(value))
            with self.assertRaises(ValueError):
                records.checked(path,'contract','muq',row)
            scores=muq_scores();scores['MI_window1']=float('nan')
            with self.assertRaises(ValueError):
                records.score_values('muq',scores)


class ReportTests(unittest.TestCase):
    def test_cluster_bootstrap_retains_group_members(self):
        values=[0]*4+[10]*4
        result=report.summary(values,['a']*4+['b']*4)
        individual=report.summary(values,list(map(str,range(8))))
        self.assertEqual(result['mean'],5)
        self.assertEqual(result['annotation_groups'],2)
        self.assertEqual(result['mean_ci95'],[0,10])
        self.assertGreater(individual['mean_ci95'][0],0)
        self.assertLess(individual['mean_ci95'][1],10)

    def test_paired_differences_are_aligned_by_image(self):
        c=config();rows=[];scores=[]
        for index in range(8):
            for offset,method in enumerate(METHODS):
                row={'image_id':str(index),'annotation_group_id':str(index//2),'method':method}
                rows.append(row)
                scores.insert(0,{'input':row,'scores':{'MI':index+offset/2}})
        result,_=report.analyze(rows,scores,c['statistics'])
        self.assertEqual(result['paired_differences']['MI']['V1-V2']['mean'],-.5)
        self.assertEqual(result['paired_differences']['MI']['V1-V2']['mean_ci95'],[-.5,-.5])
        self.assertIn('PQ',result['missing_metrics'])
        self.assertNotIn('overall_score',result)
        with self.assertRaises(ValueError):
            report.analyze(rows,scores[:-1],c['statistics'])

    def test_mock_report_loads_saved_scores_without_models_or_real_audio(self):
        c=config()
        with tempfile.TemporaryDirectory() as folder:
            c={**c,'output':folder}
            with patch('evaluation.h1_quality.report.subprocess.run') as plot:
                with patch('evaluation.h1_quality.adapters.load_model',side_effect=AssertionError('No inference')):
                    result=report.mock(c)
            root=Path(result['output'])/'report'
            summary=json.loads((root/'summary.json').read_text())
            self.assertTrue(summary['measurement_scope'].startswith('MOCK'))
            self.assertEqual(result['model_inferences'],0)
            self.assertEqual(summary['methods']['MI']['V1']['bootstrap_repetitions'],2000)
            self.assertTrue((root/'paired_comparisons.csv').exists())
            self.assertEqual(plot.call_args.args[0][2],'evaluation.h1_quality.plots')


class ExecutionTests(unittest.TestCase):
    def test_execute_required_before_any_preflight_or_model(self):
        with patch('evaluation.h1_quality.pipeline.frozen',side_effect=AssertionError('No run')):
            with self.assertRaisesRegex(ValueError,'--execute'):
                pipeline.run({},'config',('muq',),'generated',execute=False)

    def test_synthetic_smoke_never_opens_h1_manifest(self):
        c=config()
        class Model:
            def predict(self, batch):
                return [muq_scores()]
        with tempfile.TemporaryDirectory() as folder:
            c={**c,'output':folder}
            with patch('evaluation.h1_quality.worker.assets'), patch('evaluation.h1_quality.worker.setup',return_value=(Model(),object())):
                with patch('evaluation.h1_quality.worker.prepare',side_effect=AssertionError('No H1 audio')):
                    result=worker.smoke(c,'muq','cpu')
            self.assertEqual(result['h1_audio_inferences'],0)
            self.assertFalse(result['quality_validity_evidence'])
            self.assertEqual(len(result['audio']['windows']),2)


if __name__=='__main__':
    unittest.main()
