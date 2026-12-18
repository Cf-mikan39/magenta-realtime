"""Artificial tensors/temporary metadata only; no optimizer update or real model.

No calls to projection.training.train/evaluate, image encoders, real feature
arrays, GPU computation or W&B. The batch gradient capture never changes weights.
"""
from copy import deepcopy
import contextlib
import io
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch
from torch.nn import functional as F

from projection.config import resolve_config
from projection.contrastive import KnownPairs, multi_positive_loss, parameter_gradient_norms
from projection.model import ProjectionMLP, loss_terms
from projection.training import epoch_metrics
from scripts import art2mus_contrastive_ablation as launch
from scripts import art2mus_contrastive_report as report
from scripts.art2mus_postval import read, save, table, digest


def row(image, audio, split='train'):
    return {'image_key': image, 'audio_key': audio, 'split': split}


def arguments(root, **overrides):
    result = dict(run_root=root, cache_root=Path('/unused-cache'), device='cuda:0', config=None,
                  report=root.parent/'result.md', stage='all', dry_run=False)
    result.update(overrides)
    return SimpleNamespace(**result)


def training_fixture(root, weight):
    key = launch.CONDITIONS[weight][1]
    cfg = read(launch.REPO/f'projection/configs/contrastive_ablation/art2mus_{key}.json')
    root.mkdir(parents=True,exist_ok=False)
    ids = {e:{'image':'fake-'+e,'audio':'fake-audio'} for e in launch.base.lr.MODELS}
    for encoder, model in launch.base.lr.MODELS.items():
        folder=root/model;folder.mkdir()
        (folder/'best.pt').write_bytes(b'artificial byte placeholder, not model weights')
        save(folder/'config.json',cfg)
        save(folder/'provenance.json',{'resume_from':None,'cache_ids':ids[encoder]})
        save(folder/'summary.json',{'status':'complete','best_epoch':1,'last_epoch':1})
        save(folder/'contrastive_diagnostics.json',{'native_best_epoch':1,'reference_min_epoch_diagnostic_only':1})
        r={'epoch':1,'learning_rate':.0001,'seconds':.001}
        for split in ('train','val'):
            r.update({split+'_mse':.6,split+'_cosine_loss':.4,split+'_contrastive_loss':.2,
                      split+'_loss':.64+weight*.2,split+'_reference_loss':.64})
        r.update({'train_gradient_'+component+'_weighted':value for component,value in [('mse',1.),('cosine',.1),('contrastive',weight)]})
        table(folder/'history.csv',[r])
    launch.write_training_completion(root,{'settings':cfg,'contrastive_weight':weight,'cache_ids':ids})
    return cfg,ids


class PositiveLossTest(unittest.TestCase):
    def test_single_positive_is_cross_entropy(self):
        x = torch.eye(3, requires_grad=True)
        first, mask = KnownPairs([row(str(i), str(i)) for i in range(3)], 'train').batch([0,1,2])
        loss, _ = multi_positive_loss(x, torch.eye(3), first, mask)
        self.assertTrue(torch.equal(loss, F.cross_entropy(torch.eye(3)/.07, torch.arange(3), reduction='none')))

    def test_duplicate_audio_is_one_positive_gallery_member(self):
        graph = KnownPairs([row('a','x'),row('b','x'),row('c','y')], 'train')
        first, mask = graph.batch([0,1,2])
        self.assertEqual(first, [0,2]); self.assertEqual(mask, [[True,False],[True,False],[False,True]])
        loss, _ = multi_positive_loss(torch.eye(3), torch.tensor([[1.,0,0],[1.,0,0],[0.,0,1]]), first, mask)
        self.assertTrue(torch.isfinite(loss).all())

    def test_same_image_multiple_observed_audio_including_outside_batch(self):
        graph = KnownPairs([row('same','a'),row('same','b'),row('other','b'),row('negative','c')], 'train')
        first, mask = graph.batch([0,2,3])
        self.assertEqual(mask[0], [True,True,False])
        x = torch.eye(3); logits = x/.07
        loss, _ = multi_positive_loss(x, x, first, mask)
        expected = torch.logsumexp(logits[0],dim=0) - logits[0,:2].mean()
        torch.testing.assert_close(loss[0], expected)
        # Sharing an audio target does not make every target transitively positive.
        self.assertEqual(graph.positives['other'], {'b'})

    def test_batch_one_duplicates_and_all_positive_have_zero_loss(self):
        for rows in ([row('a','x')], [row('a','x')]*3, [row('a','x'),row('a','y')]):
            graph = KnownPairs(rows,'train'); first, mask = graph.batch(range(len(rows)))
            x = torch.ones((len(rows),4), requires_grad=True)
            loss, info = multi_positive_loss(x, x.detach(), first, mask)
            self.assertTrue(torch.equal(loss, torch.zeros_like(loss)))
            loss.mean().backward(); self.assertTrue(torch.isfinite(x.grad).all())
            self.assertEqual(info['no_negative_fraction'],1.)

    def test_no_negative_rows_do_not_change_other_query_weighting(self):
        x = torch.eye(2,requires_grad=True)
        loss,_ = multi_positive_loss(x,x.detach(),[0,1],[[True,True],[False,True]])
        self.assertEqual(loss[0],0.); self.assertGreater(loss[1],0.)
        self.assertTrue(torch.isfinite(loss.mean()))

    def test_temperature_and_direction_validation(self):
        for value in (0.,-.1,float('nan'),float('inf')):
            with self.assertRaises(ValueError):resolve_config(overrides={'contrastive':{'temperature':value}})
            with self.assertRaises(ValueError):multi_positive_loss(torch.eye(2),torch.eye(2),[0,1],[[True,False],[False,True]],value)
        for value in (-1.,float('nan')):
            with self.assertRaises(ValueError):resolve_config(overrides={'contrastive':{'weight':value}})
        with self.assertRaises(ValueError):resolve_config(overrides={'contrastive':{'direction':'bidirectional'}})

    def test_correct_direction_has_lower_loss_and_extreme_logits_are_finite(self):
        teacher = torch.eye(2)
        mask = [[True,False],[False,True]]
        good,_ = multi_positive_loss(teacher,teacher,[0,1],mask)
        bad,_ = multi_positive_loss(teacher.flip(0),teacher,[0,1],mask)
        self.assertLess(good.mean(),bad.mean())
        extreme,_ = multi_positive_loss(teacher.flip(0),teacher,[0,1],mask,1e-6)
        self.assertTrue(torch.isfinite(extreme).all())

    def test_gradients_reach_projection_but_never_teacher(self):
        torch.manual_seed(3)
        model = ProjectionMLP(4, hidden_dim=8, dropout=0.)
        teacher = torch.randn(7,768,requires_grad=True)
        predicted = model(torch.randn(7,4)); first = list(range(7)); mask = np.eye(7,dtype=bool)
        ctr,_ = multi_positive_loss(predicted,teacher,first,mask)
        base = loss_terms(predicted,teacher.detach(),{'mse_weight':1.,'cosine_weight':.1,'norm_weight':0.})
        weights = {'mse':1.,'cosine':.1,'contrastive':.05}
        rng = torch.get_rng_state().clone()
        norms = parameter_gradient_norms({'mse':base[1],'cosine':base[2],'contrastive':ctr}, model.parameters(),weights)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertAlmostEqual(norms['gradient_contrastive_weighted'],norms['gradient_contrastive_raw']*.05)
        self.assertAlmostEqual(sum(norms['gradient_'+k+'_relative'] for k in weights),1.)
        ctr.mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertGreater(sum(p.grad.norm().item() for p in model.parameters()),0.)
        self.assertIsNone(teacher.grad)

    def test_split_local_graph_ignores_all_other_split_edges(self):
        pairs = [SimpleNamespace(pair_id='t',split='train'),SimpleNamespace(pair_id='v',split='val'),SimpleNamespace(pair_id='z',split='test')]
        image = SimpleNamespace(pairs=pairs,manifest={'refs':{p.pair_id:{'key':'same-artificial-image'} for p in pairs}})
        audio = SimpleNamespace(target_key=lambda p:p+'-target')
        train = KnownPairs.from_caches(image,audio,'train')
        val = KnownPairs.from_caches(image,audio,'val')
        self.assertEqual(train.positives['same-artificial-image'],{'t-target'})
        self.assertEqual(val.positives['same-artificial-image'],{'v-target'})
        for rows,split in [([row('i','a','test')],'test'),([row('i','a'),row('i','b','val')],'train')]:
            with self.assertRaises(ValueError):KnownPairs(rows,split)

    def test_uneven_batches_and_numpy_diagnostics_match_torch(self):
        torch.manual_seed(4); p = torch.randn(7,8); t = torch.randn(7,8)
        rows = [row(str(i//2),str(i//3),'val') for i in range(7)]
        # A key denotes a single teacher; consolidate the synthetic duplicates.
        t[1:3] = t[0].clone(); t[4:6] = t[3].clone()
        graph = KnownPairs(rows,'val'); total = 0.
        for start in (0,3,6):
            stop = min(start+3,7); first,mask = graph.batch(range(start,stop))
            loss,_ = multi_positive_loss(p[start:stop],t[start:stop],first,mask)
            total += loss.sum().item()
        result = report.fixed_batch_loss(p.numpy(),t.numpy(),rows,.07,batch_size=3)
        self.assertAlmostEqual(result['contrastive_loss'],total/7,places=5)

    def test_zero_weight_uses_exact_legacy_loss_rng_and_gradient_without_update(self):
        # Capture a single artificial backward; step() deliberately does nothing.
        class Probe:
            def __init__(self,model):self.model=model
            def zero_grad(self,set_to_none=True):
                for p in self.model.parameters():p.grad=None
            def step(self):pass
        torch.manual_seed(6); model=ProjectionMLP(4,hidden_dim=8,dropout=.1)
        x,y=torch.randn(5,4),torch.randn(5,768)
        cfg=resolve_config(overrides={'contrastive':{'gradient_diagnostics':True}})
        before={k:v.clone() for k,v in model.state_dict().items()}
        model.train(); torch.manual_seed(7)
        predicted=model(x); expected=loss_terms(predicted,y,cfg['loss'])
        expected[0].mean().backward(); grads=[p.grad.clone() for p in model.parameters()]
        rng=torch.get_rng_state().clone()
        expected_values=[v.detach().sum().item()/5 for v in expected]
        torch.manual_seed(7)
        with mock.patch('projection.contrastive.multi_positive_loss',side_effect=AssertionError('C0 called contrastive')):
            got=epoch_metrics(model,[(x,y)],cfg,'cpu',Probe(model))
        self.assertEqual([got[k] for k in ('loss','mse','cosine_loss','norm_squared_error')],expected_values)
        self.assertTrue(all(torch.equal(a,p.grad) for a,p in zip(grads,model.parameters())))
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue(all(torch.equal(v,model.state_dict()[k]) for k,v in before.items()))
        self.assertEqual(got['contrastive_loss'],0.)

    def test_nonzero_weight_epoch_metrics_with_small_last_batch_and_fixed_validation(self):
        from torch.utils.data import TensorDataset,DataLoader
        torch.manual_seed(8)
        x,y=torch.randn(5,4),torch.randn(5,768)
        data=TensorDataset(x,y,torch.arange(5))
        data.positive_index=KnownPairs([row(str(i),str(i),'val') for i in range(5)],'val')
        model=ProjectionMLP(4,hidden_dim=8)
        cfg=resolve_config(overrides={'contrastive':{'weight':.05,'gradient_diagnostics':True}})
        loader=DataLoader(data,batch_size=2,shuffle=False,generator=torch.Generator().manual_seed(42))
        a=epoch_metrics(model,loader,cfg,'cpu');b=epoch_metrics(model,loader,cfg,'cpu')
        self.assertEqual(a,b)
        self.assertAlmostEqual(a['loss'],a['mse']+.1*a['cosine_loss']+.05*a['contrastive_loss'],places=6)
        self.assertAlmostEqual(a['no_negative_fraction'],1/5)
        self.assertTrue(all(p.grad is None for p in model.parameters()))


class PipelineTest(unittest.TestCase):
    def test_configs_control_all_conditions_and_names(self):
        cores=[]; names=[]
        for weight,(_,key) in launch.CONDITIONS.items():
            config=launch.checked_config(launch.REPO/f'projection/configs/contrastive_ablation/art2mus_{key}.json',weight)
            core=deepcopy(config);core.pop('wandb');core.pop('models');core['contrastive'].pop('weight')
            cores.append(core); names.extend(config['wandb']['name']+'_'+m for m in launch.base.lr.MODELS.values())
        self.assertTrue(all(v==cores[0] for v in cores));self.assertEqual(len(set(names)),8)

    def test_wrong_training_settings_or_temperature_are_refused(self):
        config=read(launch.REPO/'projection/configs/contrastive_ablation/art2mus_ctr001.json')
        for group,key,value in [('training','learning_rate',.001),('projection','dropout',0.),('loss','cosine_weight',.5),('contrastive','temperature',.1)]:
            changed=deepcopy(config);changed[group][key]=value
            with tempfile.TemporaryDirectory() as tmp:
                file=Path(tmp)/'bad.json';save(file,changed)
                with self.assertRaises(ValueError):launch.checked_config(file,.01)

    def test_pipeline_order_and_all_eight_fresh_trainings(self):
        stages=launch.planned_batch(arguments(Path('/new')))
        expected=[phase+'_'+key for phase in ('preflight','train','evaluate') for _,key in launch.CONDITIONS.values()]+['compare']
        self.assertEqual([name for name,_ in stages],expected)
        self.assertTrue(all('--dry-run' in cmd for _,cmd in stages[:4]))
        self.assertTrue(all('--dry-run' not in cmd for _,cmd in stages[4:]))

    def test_gpu_failure_is_fatal_before_training(self):
        # Substitute metadata-only cache objects, never access real features.
        p=SimpleNamespace(pair_id='t',split='train')
        image=SimpleNamespace(pairs=[p],manifest={'contract':{'dimension':512},'refs':{'t':{'key':'i'}}},image=lambda k:np.ones(512))
        audio=SimpleNamespace(manifest={'contract':{'normalization':'raw'},'refs':{'t':{'pooling':'mean'}}},target_key=lambda k:'a',audio=lambda k:np.ones(768))
        with tempfile.TemporaryDirectory() as tmp:
            a=arguments(Path(tmp)/'new');cfg=read(launch.REPO/'projection/configs/contrastive_ablation/art2mus_ctr0.json')
            def caches(*args):
                if 'imagebind' in str(args[0]):
                    image.manifest['contract']['dimension']=1024;image.image=lambda k:np.ones(1024)
                else:image.manifest['contract']['dimension']=512;image.image=lambda k:np.ones(512)
                return image,audio
            with mock.patch.object(launch,'checked_config',return_value=cfg),mock.patch('projection.cache.paired_caches',side_effect=caches), \
                 mock.patch.object(launch.base.lr.launcher,'cache_ids',return_value={e:{'x':1} for e in launch.base.lr.MODELS}), \
                 mock.patch.object(launch,'read',return_value={'cache_ids':{'x':1}}), \
                 mock.patch.object(launch.base.lr,'gpu_status',return_value={'ready':False,'reason':'no CUDA'}), \
                 mock.patch.object(launch.base.lr.launcher,'run') as train,contextlib.redirect_stdout(io.StringIO()):
                # Ensure a Val subset exists as required for the split graph.
                image.pairs=[p,SimpleNamespace(pair_id='t',split='val')]
                with self.assertRaisesRegex(RuntimeError,'CUDA preflight'):launch.preflight(a,0.)
                train.assert_not_called()

    def test_dry_run_never_creates_training_outputs_or_runs_subprocesses(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=arguments(Path(tmp)/'new',dry_run=True)
            def plan(a,w,training=True):return {'training_root':str(a.run_root/launch.CONDITIONS[w][1]),'config':str(launch.base.lr.BASE_CONFIG)}
            with mock.patch.object(launch,'preflight',side_effect=plan),mock.patch.object(launch.base,'run_logged') as execute, \
                 mock.patch.object(launch.base.lr.launcher,'run') as train,mock.patch.object(launch.base.detail,'run') as evaluate, \
                 contextlib.redirect_stdout(io.StringIO()):launch.batch(a)
            execute.assert_not_called();self.assertEqual(train.call_count,4);self.assertEqual(evaluate.call_count,4)
            self.assertTrue(all(c.args[0].dry_run and c.args[0].resume is None for c in train.call_args_list))
            self.assertTrue(all(c.args[-1] is True for c in evaluate.call_args_list))
            self.assertFalse(a.run_root.exists());self.assertFalse(a.report.exists())

    def test_failed_preflight_or_training_stops_all_following_stages(self):
        for failure in ('preflight_ctr001','train_ctr005'):
            with tempfile.TemporaryDirectory() as tmp:
                a=arguments(Path(tmp)/'new');seen=[]
                def run(root,name,command):
                    seen.append(name)
                    if name==failure:raise RuntimeError('simulated failure')
                with mock.patch.object(launch.base,'run_logged',side_effect=run),self.assertRaises(RuntimeError):launch.batch(a)
                self.assertFalse(any(n.startswith('evaluate') for n in seen));self.assertEqual(seen[-1],failure)

    def test_missing_completion_prevents_any_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=arguments(Path(tmp)/'new')
            with mock.patch.object(launch.base.detail,'run') as evaluate,self.assertRaises(ValueError):
                launch.evaluate_one(a,.01,{'training_root':str(a.run_root)})
            evaluate.assert_not_called()

    def test_old_outputs_and_test_resume_interfaces_refused(self):
        for name in ('art2mus_train_20261109_v1','art2mus_lr_ablation_01','art2mus_loss_ablation_01'):
            with self.assertRaises(ValueError):launch.guard_output(launch.REPO/'outputs/projection'/name/'new')
        for argv in (['0.01','--split','test'],['0.01','--resume','old.pt']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):launch.main(argv)

    def test_similarity_distributions_use_unique_queries_and_known_positives(self):
        rows=[row('i','a','val'),row('i','b','val'),row('j','b','val')]
        stats,hist=report.similarity_distributions(np.array([[1.,0.],[1.,0.],[0.,1.]]),rows,np.eye(2),['a','b'])
        self.assertEqual(stats['positive']['count'],3);self.assertEqual(stats['unobserved_candidate']['count'],1)
        self.assertEqual(sum(r['count'] for r in hist),4)

    def test_completion_hashes_and_changed_best_are_validated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'run';training_fixture(root,.05)
            self.assertEqual(launch.validate_training(root,.05)['status'],'complete')
            with self.assertRaises(ValueError):launch.validate_training(root,.01)
            (root/'P-A1/best.pt').write_bytes(b'changed artificial placeholder')
            with self.assertRaisesRegex(ValueError,'artifact changed'):launch.validate_training(root,.05)

    def test_artificial_evaluation_comparison_and_plot_worker(self):
        from test_art2mus_loss_ablation import evaluation_fixture
        import os
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'runs';root.mkdir();baseline=Path(tmp)/'baseline'
            cfg,ids=training_fixture(Path(tmp)/'old_training',0.)
            evaluation_fixture(baseline,cfg,ids)
            for weight,(_,key) in launch.CONDITIONS.items():
                cfg,ids=training_fixture(root/key,weight)
                evaluation_fixture(root/key/'evaluation',cfg,ids)
                with mock.patch.object(report,'SPLITS',{'train':2,'val':2}):report.augment_evaluation(root/key,weight)
            data=report.collect(root,baseline)
            self.assertEqual(len(data['rows']),20)
            self.assertTrue(all(v['equal'] for m in data['reproduction_C0'].values() for v in m.values()))
            low=next(r for r in data['rows'] if r['model']=='P-A1' and r['split']=='val' and r['condition']=='C0')
            high=next(r for r in data['rows'] if r['model']=='P-A1' and r['split']=='val' and r['condition']=='C3')
            self.assertEqual(low['reference_loss'],high['reference_loss'])
            self.assertGreater(high['fixed_batch_weighted_total_loss'],low['reference_loss'])
            document=Path(tmp)/'result.md'
            with mock.patch.object(report,'collect',return_value=data), \
                 mock.patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'','MPLCONFIGDIR':str(Path(tmp)/'mpl')}):
                report.compare(root,document)
            self.assertEqual(len(launch.samples(root/'comparison/comparison.csv')),20)
            self.assertEqual(read(root/'comparison/complete.json')['status'],'complete')
            self.assertTrue((root/'comparison/plots/selected_best.png').is_file())
            self.assertTrue((root/'comparison/plots/gradient_contributions.svg').is_file())
            text=document.read_text();self.assertIn('Q7',text);self.assertIn('Bestを再選択しません',text)


if __name__=='__main__':unittest.main()
