"""Preparation-only guards. No epochs, optimizer, CUDA work or real-model evaluation."""
from copy import deepcopy
import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from scripts import art2mus_lr_ablation as lr
from scripts import art2mus_lr_evaluate as ev
from scripts.art2mus_postval import array,digest,read,save,table


class PreparationTest(unittest.TestCase):
    def test_three_configs_only_change_lr_and_tracking_identity(self):
        core=[];names=[]
        for _,(_,key,value) in lr.CONDITIONS.items():
            path=lr.REPO/f'projection/configs/lr_ablation/art2mus_{key}.json'
            config=lr.checked_config(path,value)
            core.append(lr.core_config(config));names.append(config['wandb']['name'])
            self.assertEqual(config['wandb']['resume'],'new')
            self.assertEqual(config['wandb']['mode'],read(lr.BASE_CONFIG)['wandb']['mode'])
        self.assertEqual(core[0],core[1]);self.assertEqual(core[1],core[2])
        self.assertEqual(len(set(names)),3)

    def test_changed_dropout_is_rejected(self):
        data=deepcopy(read(lr.BASE_CONFIG));data['projection']['dropout']=0.
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'changed.json';save(path,data)
            with self.assertRaisesRegex(ValueError,'Only learning rate'):
                lr.checked_config(path,1e-4)

    def test_dry_run_delegates_only_to_original_dry_train(self):
        with tempfile.TemporaryDirectory() as temp:
            dest=Path(temp)/'new'
            args=SimpleNamespace(dry_run=True,cache_root=Path(temp)/'cache',model='both',device='cuda:0')
            plan={'config':str(lr.BASE_CONFIG),'training_root':str(dest)}
            with mock.patch.object(lr.launcher,'run') as call:
                lr.launch(args,plan)
            forwarded=call.call_args.args[0]
            self.assertTrue(forwarded.dry_run)
            self.assertEqual(forwarded.stage,'train')
            self.assertIsNone(forwarded.resume)
            self.assertFalse(dest.exists())

    def test_unavailable_cuda_stops_before_launcher(self):
        args=SimpleNamespace(dry_run=False)
        with mock.patch.object(lr.launcher,'run') as call:
            with self.assertRaisesRegex(RuntimeError,'GPU preflight'):
                lr.launch(args,{'gpu':{'ready':False,'reason':'CUDA unavailable'}})
        call.assert_not_called()

    def test_gpu_probe_context_is_owned_by_a_short_lived_subprocess(self):
        with mock.patch.object(lr.subprocess,'run',return_value=SimpleNamespace(
                returncode=0,stdout='{"ready": true}',stderr='')) as probe:
            self.assertTrue(lr.gpu_status('cuda:0')['ready'])
        self.assertEqual(probe.call_args.args[0][-2:],['--gpu-probe','cuda:0'])

    def test_existing_and_original_output_paths_are_refused(self):
        with self.assertRaises(ValueError):lr.protected_output(lr.TRAIN/'lr1e3')
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):lr.protected_output(Path(temp))
            self.assertEqual(lr.protected_output(Path(temp)/'new'),Path(temp)/'new')

    def test_cli_exposes_no_all_test_or_resume_switch(self):
        for argv in (['3e-4','--stage','all'],['3e-4','--split','test'],['3e-4','--resume','old.pt']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                lr.main(argv)

    def test_evaluation_commands_use_both_splits_and_new_best_cpu_only(self):
        plan=ev.commands(Path('/new/train'),Path('/cache'),Path('/new/evaluation'))
        queries=[a for _,_,a in plan if '--split' in a]
        self.assertEqual(len(queries),4)
        self.assertEqual({a[a.index('--split')+1] for a in queries},{'train','val'})
        for a in queries:
            self.assertEqual(a[a.index('--device')+1],'cpu')
            self.assertIn(Path('/new/train'),a[a.index('--checkpoint')+1].parents)
        self.assertFalse(any('test' in list(map(str,a)) for _,_,a in plan))

    def test_evaluation_dry_run_before_training_creates_nothing(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);out=root/'eval'
            with mock.patch.object(ev.runner,'step') as step,contextlib.redirect_stdout(io.StringIO()):
                ev.run(root/'not-trained',root/'cache',out,dry_run=True)
            step.assert_not_called();self.assertFalse(out.exists())

    def test_missing_checkpoint_stops_evaluation_without_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with self.assertRaisesRegex(ValueError,'Complete both'):
                ev.run(root/'untrained',root/'cache',root/'eval')
            self.assertFalse((root/'eval').exists())

    def test_post_training_analysis_and_comparison_with_artificial_arrays_only(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);out=root/'synthetic';out.mkdir()
            loss={'mse_weight':1.,'cosine_weight':.1,'norm_weight':0.}
            save(out/'provenance.json',{'models':{m:{'epoch':3,'config':{'loss':loss,'training':{'learning_rate':.0003}}} for m in ev.MODELS}})
            teachers=np.stack([np.ones(768),np.full(768,2.)]).astype(np.float32)
            base=np.broadcast_to(teachers.mean(0),teachers.shape).copy()
            for model in ev.MODELS:
                for split in ('train','val'):
                    src=out/(model+'_'+split);src.mkdir()
                    data={'predictions.npy':teachers*.9,'teachers.npy':teachers,
                          'raw_teachers.npy':teachers,'baseline.npy':base}
                    for name,value in data.items():array(src/name,value)
                    save(src/'evaluation.json',{'array_sha256':{n:digest(src/n) for n in data}})
                    retrieval={'recall_at_1':.5,'recall_at_5':1.,'gallery_size':2}
                    save(src/'metrics.json',{'retrieval':retrieval,'baseline_retrieval':retrieval})
                    table(src/'samples.csv',[{'pair_id':split+str(i),'split':split,'image_key':split+str(i),'audio_key':split+str(i)} for i in range(2)])
                    q=out/(src.name+'_rvq');q.mkdir()
                    metrics={'match_rate_first_6':.5,'match_rate_12':.5,'per_level_match_rate':[.5]*12}
                    save(q/'metrics.json',{'predicted':metrics,'baseline':metrics})
                    for group in ('predicted','teacher','baseline'):
                        array(q/(group+'_tokens.npy'),np.zeros((2,12),np.int32))
            with mock.patch.object(ev,'SPLITS',{'train':2,'val':2}):ev.analyze(out)
            result=read(out/'analysis/summary.json')
            self.assertEqual(result['P-A1']['val']['baseline']['centered_cosine']['valid'],0)
            self.assertIn('entropy_first_6',ev.samples(out/'analysis/comparison.csv')[0])
            self.assertTrue((out/'metrics.md').is_file())
            baseline=root/'outputs/projection/art2mus_train_eval_01'
            shutil.copytree(out,baseline)
            runs=root/'runs'
            for key in ('lr3e4','lr1e3'):shutil.copytree(out,runs/key/'evaluation')
            with mock.patch.object(ev,'REPO',root):ev.compare(runs)
            self.assertEqual(len(ev.samples(runs/'comparison/comparison.csv')),12)


if __name__=='__main__':unittest.main()
