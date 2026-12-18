"""Preparation tests: no GPU work, real training, real evaluation or W&B runs.

Training is mocked. Tiny artificial arrays and byte placeholders in temporary
directories test completion sealing and postprocessing without model weights.
"""
from copy import deepcopy
import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from scripts import art2mus_loss_ablation as loss
from scripts import art2mus_loss_report as report
from scripts import art2mus_lr_evaluate as detail
from scripts.art2mus_postval import array,save,read,table,digest


def args(root,**overrides):
    value=dict(run_root=root,cache_root=Path('/unused-cache'),device='cuda:0',config=None,
               report=root.parent/'result.md',stage='all',dry_run=False)
    value.update(overrides)
    return SimpleNamespace(**value)


def training_fixture(root,weight):
    config=read(loss.REPO/'projection/configs/loss_ablation'/('art2mus_'+loss.CONDITIONS[weight][1]+'.json'))
    root.mkdir(parents=True,exist_ok=False)
    ids={e:{'image':'fake-'+e,'audio':'fake-audio'} for e in loss.lr.MODELS}
    plan={'settings':config,'cosine_weight':weight,'cache_ids':ids}
    for encoder,model in loss.lr.MODELS.items():
        folder=root/model;folder.mkdir()
        (folder/'best.pt').write_bytes(b'unit-test byte placeholder, not model weights')
        save(folder/'config.json',config)
        save(folder/'provenance.json',{'resume_from':None,'cache_ids':ids[encoder]})
        save(folder/'summary.json',{'status':'complete','best_epoch':1,'last_epoch':1})
        row={'epoch':1,'learning_rate':.0001,'seconds':.001}
        for split in ('train','val'):
            row.update({split+'_mse':.6,split+'_cosine_loss':.4,split+'_loss':.6+weight*.4})
        table(folder/'history.csv',[row])
    loss.write_training_completion(root,plan)
    return config,ids


def evaluation_fixture(out,config,ids):
    out.mkdir()
    save(out/'provenance.json',{'models':{model:{'epoch':1,'config':config,'cache_ids':ids[encoder]}
        for encoder,model in loss.lr.MODELS.items()}})
    target=np.stack([np.ones(768),np.full(768,2.)]).astype(np.float32)
    base=np.broadcast_to(target.mean(0),target.shape).copy()
    predicted=target*.9
    predicted[:,0]+=1.;predicted[:,-1]-=1.  # Nonzero direction error exercises cosine weighting.
    for model in detail.MODELS:
        for split in ('train','val'):
            src=out/(model+'_'+split);src.mkdir()
            data={'predictions.npy':predicted,'teachers.npy':target,'raw_teachers.npy':target,'baseline.npy':base}
            for file,v in data.items():array(src/file,v)
            encoder=detail.MODELS[model]
            save(src/'evaluation.json',{'array_sha256':{file:digest(src/file) for file in data},'cache_ids':ids[encoder]})
            retrieval={'recall_at_1':.5,'recall_at_5':1.,'gallery_size':2}
            save(src/'metrics.json',{'retrieval':retrieval,'baseline_retrieval':retrieval})
            table(src/'samples.csv',[{'pair_id':split+str(i),'split':split,'image_key':split+str(i),'audio_key':split+str(i)} for i in range(2)])
            rvq=out/(src.name+'_rvq');rvq.mkdir()
            metric={'match_rate_first_6':.5,'match_rate_12':.5,'per_level_match_rate':[.5]*12}
            save(rvq/'metrics.json',{'predicted':metric,'baseline':metric})
            for group in ('predicted','teacher','baseline'):array(rvq/(group+'_tokens.npy'),np.zeros((2,12),np.int32))
    with mock.patch.object(detail,'SPLITS',{'train':2,'val':2}):detail.analyze(out)
    save(out/'complete.json',{'status':'complete'})


class LossPreparationTest(unittest.TestCase):
    def test_configs_change_cosine_only_and_new_tracking_names(self):
        cores=[];names=[]
        for weight,(_,key) in loss.CONDITIONS.items():
            config=loss.checked_config(loss.REPO/f'projection/configs/loss_ablation/art2mus_{key}.json',weight)
            cores.append(loss.comparable_config(config));names.extend(config['wandb']['name']+'_'+m for m in loss.lr.MODELS.values())
            self.assertEqual(config['training']['learning_rate'],.0001)
            self.assertEqual(config['loss']['norm_weight'],0.)
        self.assertEqual(cores[0],cores[1]);self.assertEqual(cores[1],cores[2]);self.assertEqual(len(set(names)),6)

    def test_lr_dropout_norm_and_normalization_changes_rejected(self):
        base=read(loss.REPO/'projection/configs/loss_ablation/art2mus_cos05.json')
        for group,key,value in [('training','learning_rate',.001),('projection','dropout',0.),
                                ('loss','norm_weight',.01),(None,'target_normalization','l2')]:
            cfg=deepcopy(base)
            if group:cfg[group][key]=value
            else:cfg[key]=value
            with tempfile.TemporaryDirectory() as t:
                p=Path(t)/'wrong.json';save(p,cfg)
                with self.assertRaisesRegex(ValueError,'Only Cosine'):loss.checked_config(p,.5)

    def test_reference_loss_is_independent_of_training_weight(self):
        low=report.loss_values(.6,.5,.1);high=report.loss_values(.6,.5,1.)
        self.assertAlmostEqual(low['reference_loss'],.65)
        self.assertEqual(low['reference_loss'],high['reference_loss'])
        self.assertGreater(high['training_weighted_total_loss'],low['training_weighted_total_loss'])
        self.assertAlmostEqual(high['weighted_cosine_contribution'],.5)

    def test_planned_batch_preflights_all_then_trains_six_then_evaluates(self):
        plan=loss.planned_batch(args(Path('/new')))
        self.assertEqual([n for n,_ in plan],['preflight_cos01','preflight_cos05','preflight_cos10',
            'train_cos01','train_cos05','train_cos10','evaluate_cos01','evaluate_cos05','evaluate_cos10','compare'])
        self.assertTrue(all('--dry-run' in cmd for _,cmd in plan[:3]))
        self.assertTrue(all('--dry-run' not in cmd for _,cmd in plan[3:]))
        self.assertEqual([cmd[3] for _,cmd in plan[3:6]],['0.1','0.5','1.0'])

    def test_dry_batch_never_runs_training_evaluation_or_creates_root(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'new';a=args(root,dry_run=True)
            def checked(a,w,training=True):
                return {'config':str(loss.REPO/f'projection/configs/loss_ablation/art2mus_{loss.CONDITIONS[w][1]}.json'),
                        'training_root':str(root/loss.CONDITIONS[w][1])}
            with mock.patch.object(loss,'preflight',side_effect=checked),mock.patch.object(loss,'run_logged') as execute, \
                 mock.patch.object(loss.lr.launcher,'run') as train,mock.patch.object(loss.detail,'run') as evaluate, \
                 contextlib.redirect_stdout(io.StringIO()):loss.batch(a)
            execute.assert_not_called();self.assertEqual(train.call_count,3)
            self.assertTrue(all(c.args[0].dry_run and c.args[0].resume is None for c in train.call_args_list))
            self.assertTrue(all(c.args[-1] is True for c in evaluate.call_args_list))
            self.assertFalse(root.exists());self.assertFalse(a.report.exists())

    def test_first_failed_preflight_prevents_all_training(self):
        with tempfile.TemporaryDirectory() as t:
            a=args(Path(t)/'new')
            with mock.patch.object(loss,'run_logged',side_effect=RuntimeError('CUDA unavailable')) as execute:
                with self.assertRaises(RuntimeError):loss.batch(a)
            self.assertEqual([c.args[1] for c in execute.call_args_list],['preflight_cos01'])
            self.assertEqual(read(a.run_root/'pipeline_all_failed.json')['status'],'failed')

    def test_training_failure_stops_later_training_and_all_evaluation(self):
        with tempfile.TemporaryDirectory() as t:
            a=args(Path(t)/'new');seen=[]
            def execute(root,name,command):
                seen.append(name)
                if name=='train_cos05':raise RuntimeError('simulated failure')
            with mock.patch.object(loss,'run_logged',side_effect=execute),self.assertRaises(RuntimeError):loss.batch(a)
            self.assertEqual(seen,['preflight_cos01','preflight_cos05','preflight_cos10','train_cos01','train_cos05'])

    def test_completion_marker_and_changed_best_are_checked(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'new'
            with self.assertRaisesRegex(ValueError,'marker missing'):loss.validate_training(root,.5)
            training_fixture(root,.5)
            self.assertEqual(loss.validate_training(root,.5)['status'],'complete')
            (root/'P-A1/best.pt').write_bytes(b'changed placeholder')
            with self.assertRaisesRegex(ValueError,'artifact changed'):loss.validate_training(root,.5)

    def test_evaluation_refused_before_any_model_access_for_missing_marker(self):
        with tempfile.TemporaryDirectory() as t:
            a=args(Path(t)/'new',dry_run=False)
            with mock.patch.object(loss.detail,'run') as evaluate:
                with self.assertRaises(ValueError):loss.evaluate_one(a,.5,{'training_root':str(a.run_root/'cos05')})
            evaluate.assert_not_called()

    def test_dry_individual_training_delegates_only_original_dry_mode(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'new';a=args(root,dry_run=True)
            with mock.patch.object(loss.lr.launcher,'run') as call,mock.patch.object(loss,'write_training_completion') as seal:
                loss.train_one(a,{'training_root':str(root),'config':str(loss.lr.BASE_CONFIG)})
            self.assertTrue(call.call_args.args[0].dry_run);self.assertEqual(call.call_args.args[0].model,'both')
            seal.assert_not_called();self.assertFalse(root.exists())

    def test_logged_failure_records_return_code_and_times(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            with self.assertRaises(RuntimeError):loss.run_logged(root,'failed',[sys.executable,'-c','raise SystemExit(7)'])
            state=read(root/'pipeline_logs/failed.json')
            self.assertEqual(state['returncode'],7);self.assertEqual(state['status'],'failed')
            self.assertIn('started_utc',state);self.assertIn('ended_utc',state)

    def test_existing_lr_outputs_and_test_resume_interfaces_refused(self):
        with self.assertRaises(ValueError):loss.guard_output(loss.REPO/'outputs/projection/art2mus_lr_ablation_01/new')
        for argv in (['0.5','--split','test'],['0.5','--resume','old.pt']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):loss.main(argv)

    def test_artificial_metrics_augmentation_collection_and_report(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'runs';root.mkdir();baseline=Path(t)/'old'
            cfg,ids=training_fixture(Path(t)/'baseline_training',.1)
            evaluation_fixture(baseline,cfg,ids)
            for weight,(_,key) in loss.CONDITIONS.items():
                run=root/key;cfg,ids=training_fixture(run,weight)
                evaluation_fixture(run/'evaluation',cfg,ids)
                report.augment_evaluation(run/'evaluation',weight)
            rows,sources,reproduction=report.collect(root,baseline)
            self.assertEqual(len(rows),16)
            low=next(r for r in rows if r['model']=='P-A1' and r['split']=='val' and r['condition']=='L-A0')
            high=next(r for r in rows if r['model']=='P-A1' and r['split']=='val' and r['condition']=='L-A2')
            self.assertEqual(low['reference_loss'],high['reference_loss'])
            self.assertLess(low['training_weighted_total_loss'],high['training_weighted_total_loss'])
            comparison=root/'comparison';comparison.mkdir()
            save(comparison/'comparison.json',{'rows':rows,'sources':sources,'reproduction_cos01':reproduction})
            document=Path(t)/'result.md'
            with mock.patch.object(report,'render_plots') as plot:report.write_report(root,document)
            plot.assert_called_once();text=document.read_text()
            self.assertIn('事後的なBest再選択ではありません',text)
            self.assertIn('Weighted TotalはRun内の値',text)
            self.assertFalse(loss.DEFAULT_REPORT.exists())

    def test_plot_worker_and_final_markdown_on_artificial_results_only(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'runs';root.mkdir();baseline=Path(t)/'old'
            cfg,ids=training_fixture(Path(t)/'baseline_training',.1);evaluation_fixture(baseline,cfg,ids)
            for weight,(_,key) in loss.CONDITIONS.items():
                cfg,ids=training_fixture(root/key,weight)
                evaluation_fixture(root/key/'evaluation',cfg,ids)
                report.augment_evaluation(root/key/'evaluation',weight)
            data,sources,repro=report.collect(root,baseline)
            (root/'comparison').mkdir()
            save(root/'comparison/comparison.json',{'rows':data,'sources':sources,'reproduction_cos01':repro})
            cmd=[str(loss.REPO.parent/'.venv-diagnostics-plot/bin/python'),'-B',str(Path(report.__file__).resolve()),
                 '--run-root',str(root),'--report',str(Path(t)/'result.md')]
            result=subprocess.run(cmd,capture_output=True,text=True,
                env={**os.environ,'CUDA_VISIBLE_DEVICES':'','MPLCONFIGDIR':str(Path(t)/'mpl-cache')})
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertTrue((root/'comparison/plots/selected_best.png').is_file())
            self.assertTrue((root/'comparison/plots/learning_history.svg').is_file())
            self.assertIn('共通指標', (Path(t)/'result.md').read_text())


if __name__=='__main__':unittest.main()
