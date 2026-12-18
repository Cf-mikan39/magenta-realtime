"""Artificial data and mocked transports only. No API/model/Test execution."""
import asyncio
import copy
import hashlib
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from evaluation.h3.common import configuration,publish,checked,digest,atomic,read,identity,METHODS
from evaluation.h3.augmentations.adapter import conditions,transform,derived_seed,parameters,upstream
from evaluation.h3.metrics import changes
from evaluation.h3.requests import tags,Queue,retry_after
from evaluation.h3.data import selection


class Augmentations(unittest.TestCase):
    def fixture(self,root):
        pixels=np.random.default_rng(7).integers(0,256,(64,96,3),dtype=np.uint8)
        path=root/'input.png'; Image.fromarray(pixels).save(path)
        return path

    def test_all49_133_and_clean_are_byte_deterministic(self):
        c=configuration(); requested=conditions(c)
        self.assertEqual(len(requested),134); self.assertEqual(len({a for a,s in requested if a!='clean'}),49)
        with tempfile.TemporaryDirectory() as td:
            path=self.fixture(Path(td)); original=digest(path)
            for name,severity in requested:
                a,ma=transform(c,path,'mock',name,severity); b,mb=transform(c,path,'mock',name,severity)
                self.assertEqual(a,b,(name,severity)); self.assertEqual(ma,mb)
            self.assertEqual(original,digest(path))

    def test_parameters_paper_overrides_and_seeded_randomness(self):
        c=configuration()
        self.assertEqual(parameters(c,'upsample',5,7,(32,32))[0]['scale'],6)
        self.assertEqual(parameters(c,'elastic_transform',3,7,(32,32))[0]['alpha'],80)
        self.assertEqual(parameters(c,'color_jitter',3,7,(32,32))[0]['saturation'],.3)
        self.assertEqual(len(conditions(c,'primary')),22); self.assertEqual(len(conditions(c,'auxiliary')),52)
        self.assertEqual(len(conditions(c,'adopted')),73)
        with tempfile.TemporaryDirectory() as td:
            path=self.fixture(Path(td))
            for name in ['gaussian_noise','shot_noise','color_jitter','random_occlusion','text_overlay']:
                a,_=transform(c,path,'mock',name,3); b,_=transform(c|{'seed':1},path,'mock',name,3)
                self.assertNotEqual(a,b,name)

    def test_image_resume_rejects_tampered_bytes(self):
        from evaluation.h3.images import generate
        c=configuration()
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); path=self.fixture(root)
            row={'id':'artificial','image_path':str(path),'image_sha256':digest(path),'group_id':'g','split':'mock'}
            first=generate(c,[row],[('clean',0),('rotate',3)],root/'generated')
            self.assertEqual(first,generate(c,[row],[('clean',0),('rotate',3)],root/'generated'))
            Path(first[0]['path']).write_bytes(b'changed')
            with self.assertRaises(ValueError): generate(c,[row],[('clean',0)],root/'generated')


class Metrics(unittest.TestCase):
    def test_cosine_flip_reconstruction_and_tag_order(self):
        a=np.zeros(768); a[0]=1; b=np.zeros(768); b[1]=2
        clean={'embedding':a,'rvq6':[1]*6,'reconstruction6':a,'tags':['ambient','piano']}
        pert={'embedding':b,'rvq6':[2,1,1,1,1,2],'reconstruction6':b,'tags':['piano','ambient']}
        result=changes(clean,pert)
        self.assertAlmostEqual(result['embedding_jitter'],1); self.assertAlmostEqual(result['rvq_flip_rate'],2/6)
        self.assertEqual(result['any_flip'],1); self.assertEqual(result['tag_jaccard'],1)
        self.assertEqual(result['tag_order_only_changed'],1)
        self.assertEqual(changes(clean,clean)['rvq_flip_rate'],0)
        with self.assertRaises(ValueError): changes(clean,pert|{'embedding':np.zeros(768)})
        with self.assertRaises(ValueError): changes(clean,pert|{'rvq6':[1024]*6})
        with self.assertRaises(ValueError): changes(clean,pert|{'reconstruction6':np.full(768,np.nan)})

    def test_first5_before_dedup_and_original_preserved(self):
        raw='ambient, ambient, piano, calm, slow, guitar'
        result=tags({'raw':raw})
        self.assertEqual(result['raw'],raw); self.assertEqual(result['tags'],['ambient','piano','calm','slow'])
        self.assertTrue(result['first5_applied']); self.assertEqual(result['unique_tag_count'],4)
        self.assertEqual(tags({'raw':','.join(['ethereal']*5)})['tags'],['ethereal'])
        with self.assertRaises(ValueError): tags({'raw':'bad\noutput'})

    def test_cluster_bootstrap_does_not_count_repeats_as_independent_groups(self):
        from evaluation.h3.report import bootstrap
        rows=[{'group_id':'g1','score':1.}]*8+[{'group_id':'g2','score':2.}]*2
        result=bootstrap(rows,'score',100,7)
        self.assertEqual(result['groups'],2); self.assertEqual(result['images'],10)


class QueueTests(unittest.TestCase):
    def test_real_sdk_adapter_preserves_payload_and_retry_after_without_network(self):
        import httpx,json,os
        from evaluation.h3.requests import gemini_once
        from magenta_rt.vlm import INSTRUCTION
        settings={'prompt':INSTRUCTION,'timeout_seconds':5,'gemini_pricing':{'input_usd_per_million_tokens':None,'output_usd_per_million_tokens':None}}
        model={'key':'gemini','model':'gemini-3.5-flash-lite'}
        bodies=[]
        async def reply(transport,request):
            bodies.append(json.loads(request.content))
            return httpx.Response(429,headers={'Retry-After':'31'},json={'error':{'code':429,'message':'mock quota','status':'RESOURCE_EXHAUSTED'}},request=request)
        with tempfile.TemporaryDirectory() as td,patch.dict(os.environ,{'GEMINI_API_KEY':'fake-test-key'}), \
             patch.object(httpx.AsyncHTTPTransport,'handle_async_request',reply):
            path=Path(td)/'attempt.json'
            with self.assertRaises(RuntimeError): asyncio.run(gemini_once(model,b'fake-jpeg',settings,path))
            journal=read(path); self.assertEqual(journal['retry_after_seconds'],31)
            self.assertEqual(journal['attempts'][0]['http_status'],429)
            self.assertEqual(len(bodies),1)
            cfg=bodies[0]['generationConfig']; self.assertEqual(cfg['seed'],42); self.assertEqual(cfg['maxOutputTokens'],256)
            self.assertEqual(cfg['temperature'],0); self.assertEqual(bodies[0]['contents'][0]['parts'][0]['text'],INSTRUCTION)
            self.assertNotIn('fake-test-key',path.read_text())

    def make(self,root,infer,cap=10):
        clock=[100.]; waits=[]
        def sleep(n): waits.append(n); clock[0]+=n
        q=Queue(root,{'min_interval_seconds':10,'max_backoff_seconds':60,'retry_budget_seconds_per_item':300},cap,
                wall=lambda:clock[0],sleep=sleep,infer=infer)
        return q,clock,waits

    def test_retry_after_pacing_and_completed_response_resume(self):
        calls=[]
        async def infer(model,jpeg,settings,path):
            calls.append(path)
            if len(calls)==1:
                atomic(path,{'attempts':[{'status':'failed','retryable_transport':True,'http_status':429}], 'retry_after_seconds':25})
                raise RuntimeError('sanitized')
            result={'raw':'ambient, calm, piano','response':{'raw':'ambient, calm, piano'},'attempts':[{'status':'complete'}]}
            atomic(path,result); return result
        with tempfile.TemporaryDirectory() as td:
            q,clock,waits=self.make(Path(td),infer)
            value=q.request({'model':'mock'},b'x',{'timeout_seconds':5},'key')
            self.assertEqual(sum(waits),25); self.assertEqual(len(calls),2)
            self.assertEqual(value,q.request({'model':'mock'},b'x',{'timeout_seconds':5},'key'))
            self.assertEqual(len(calls),2)
            self.assertEqual(read(Path(td)/'state.json')['physical_requests'],2)
        self.assertEqual(retry_after('15',100),15)
        self.assertEqual(retry_after('invalid',100),0)

    def test_request_cap_survives_restart(self):
        async def infer(model,jpeg,settings,path):
            atomic(path,{'attempts':[{'status':'failed','retryable_transport':True,'http_status':503}]})
            raise RuntimeError('sanitized')
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); q,_,_=self.make(root,infer,cap=1)
            with self.assertRaisesRegex(RuntimeError,'cap'): q.request({'model':'mock'},b'x',{'timeout_seconds':5},'key')
            q,_,_=self.make(root,infer,cap=1)
            with self.assertRaisesRegex(RuntimeError,'cap'): q.request({'model':'mock'},b'x',{'timeout_seconds':5},'key')

    def test_recover_journal_success_without_new_paid_call(self):
        async def never(*args): raise AssertionError('No new request')
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); p=root/'attempts/key/000001.json'
            atomic(p,{'attempts':[{'status':'complete'}],'response':{'raw':'calm, piano, ambient'}})
            q,_,_=self.make(root,never)
            self.assertEqual(q.request({'model':'mock'},b'x',{'timeout_seconds':5},'key')['raw'],'calm, piano, ambient')

    def test_unknown_interrupted_request_is_not_automatically_repeated(self):
        async def never(*args): raise AssertionError('No new request')
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); atomic(root/'state.json',{'physical_requests':1,'not_before':100,'in_flight_key':'key','in_flight_journal':str(root/'missing.json')})
            q,_,_=self.make(root,never)
            with self.assertRaisesRegex(RuntimeError,'unknown completion'): q.request({'model':'mock'},b'x',{'timeout_seconds':5},'key')


class SelectionAndGuards(unittest.TestCase):
    def test_extension_requires_frozen_uncertainty_criterion(self):
        import evaluation.h3.pipeline as pipeline
        c=configuration()
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); statistics=[{'group':'primary','metrics':{
                'embedding_jitter':{'groups':60,'ci95':[0,.01]},'rvq_flip_rate':{'groups':60,'ci95':[.1,.14]}}}]
            atomic(root/'results.json',{'statistics':statistics})
            with patch.object(pipeline,'verify_run',return_value={'analysis':str(root)}):
                with self.assertRaisesRegex(ValueError,'does not permit'): pipeline.extension_allowed(c,root)
                statistics[0]['metrics']['embedding_jitter']['ci95']=[0,.05]
                atomic(root/'results.json',{'statistics':statistics})
                self.assertTrue(any('embedding_jitter' in v for v in pipeline.extension_allowed(c,root)))
                statistics[0]['metrics']['embedding_jitter']['ci95']=[0,.01]
                statistics[0]['metrics']['embedding_jitter']['groups']=49
                atomic(root/'results.json',{'statistics':statistics})
                self.assertTrue(any('group count' in v for v in pipeline.extension_allowed(c,root)))

    def test_swapped_raw_record_is_rejected_before_model_use(self):
        from evaluation.h3.adapters import validate_raw
        job={'key':'a','repeat':1,'image':{'image_id':'fake'}}
        record={'status':'complete','method':'V2','job':job,'input_key':'0'*64}
        self.assertEqual(validate_raw(record,'V2',job),record)
        with self.assertRaises(ValueError): validate_raw(record,'V3',job)
        with self.assertRaises(ValueError): validate_raw(record,'V2',job|{'repeat':0})

    def test_image_only_dry_run_does_not_create_outputs(self):
        import subprocess
        from evaluation.h3.common import ROOT,python_path
        with tempfile.TemporaryDirectory(dir=ROOT/'outputs/evaluation',prefix='h3_dry_test_') as td:
            path=Path(td)/'h3_never_written'
            proc=subprocess.run([python_path('../.venv/bin/python'),'-B',str(ROOT/'scripts/h3_stability_benchmark.py'),
                '--generate-images','--group','all','--dry-run','--output',str(path)],capture_output=True,text=True,cwd=ROOT)
            self.assertEqual(proc.returncode,0,proc.stderr); self.assertFalse(path.exists())
            self.assertIn('134',proc.stdout)

    def test_environment_interpreter_spelling_is_canonical(self):
        from evaluation.h3.common import versions,sys
        with patch.object(sys,'executable','/tmp/env/../env/bin/python'):
            self.assertEqual(versions()['executable'],'/tmp/env/bin/python')

    def test_canonical_sealed_tuple_is_exactly_reusable(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'tuple.json'
            publish(path,{'parameters':{'fill_color':(1,2,3)}})
            publish(path,{'parameters':{'fill_color':(1,2,3)}})

    def test_test_prefix_selection_without_decoding_any_test_image(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); parent=root/'reg.json'; atomic(parent,{'mock':True})
            c=configuration()|{'output':str(root/'h3_mock'),'h1_registration':str(parent)}
            rows=[{'id':str(i).zfill(4),'split':'test','image_path':'not-read','genre':'mock','valence':5.,'arousal':5.,'group_id':str(i//2)} for i in range(625)]
            r={'dataset':{'sets':{'main':rows},'fingerprint':'mock'}}
            first=selection(c,r); self.assertEqual(first,selection(c,r))
            a=checked(root/'h3_mock/selection/test100.json'); b=checked(root/'h3_mock/selection/test150.json')
            self.assertEqual(a['rows'],b['rows'][:100]); self.assertEqual(len(first),625)

    def test_guards_precede_real_adapters(self):
        from evaluation.h3.pipeline import run
        c=configuration()
        with self.assertRaisesRegex(ValueError,'execute'): run(c,'unused','pilot',['V2'])
        with self.assertRaisesRegex(ValueError,'allow-test'): run(c,'unused','test',list(METHODS),execute=True)
        with self.assertRaisesRegex(ValueError,'Gemini requires'): run(c,'unused','pilot',['V1'],execute=True)


class MockSevenWay(unittest.TestCase):
    def test_seven_methods_saved_styles_metrics_and_figures(self):
        from evaluation.h3.report import aggregate
        from evaluation.h3.images import inference_jobs
        c=configuration(); c['statistics']['bootstrap_repeats']=20
        images=[{'image_id':'artificial','group_id':'g','augmentation':'clean','severity':0}]
        images += [{'image_id':'artificial','group_id':'g','augmentation':a,'severity':s} for a in c['primary'] for s in [1,3,5]]
        jobs=inference_jobs(images,2)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            publish(root/'plan.json',{'contract':{'config':c,'fingerprint':'mock'},'methods':list(METHODS),'jobs':jobs,'mode':'mock'})
            for method in METHODS:
                for job in jobs:
                    raw=root/'raw'/method/(job['key']+'.json'); publish(raw,{'source':'artificial mock'})
                    z=np.zeros(768,np.float32); z[0]=1; z[1]=job['image']['severity']*.01
                    publish(root/'styles'/method/(job['key']+'.json'),{'job':job,'method':method,'embedding':z.tolist(),
                            'reconstruction6':z.tolist(),'rvq6':[0]*6,'raw_sha256':digest(raw),'tags':['mock'] if method.startswith('V') else None,'raw_tag_audit':{}})
            # Plotting uses the pre-existing metrics environment; never install
            # into or mutate the original MRT2 Python environment.
            import subprocess
            from evaluation.h3.common import ROOT,python_path
            proc=subprocess.run([python_path(c['python_report']),'-B','-c',
                'from evaluation.h3.report import aggregate; import sys; aggregate(sys.argv[1])',str(root)],
                cwd=ROOT,capture_output=True,text=True)
            self.assertEqual(proc.returncode,0,proc.stderr)
            out=root/'analysis_001'; r=read(out/'results.json')
            self.assertEqual(len(r['records']),7*(21+2)); self.assertEqual(len(r['statistics']),7*(21+1))
            self.assertEqual(len(r['paired_differences']),21*21)
            self.assertTrue((out/'embedding_jitter.svg').exists())
            self.assertTrue(all(x['rvq_flip_rate']==0 for x in r['records']))


if __name__=='__main__': unittest.main()
