"""Artificial images/audio, saved arrays and Mock backends only. No NN/API."""
import asyncio
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import soundfile as sf

from evaluation.h1.common import read,save,digest,identity,array
from evaluation.h1.conditions import cache_value,request_identity,style_condition,infer_vlm,ollama_server_digests,vlm_texts
from evaluation.h1.analysis import paired_summary,feature_metrics,aggregate
from evaluation.h1.diagnostic import between
from evaluation.h1.data import select,museva_manifest
from evaluation.h1.pipeline import config_parts,registration,run
from evaluation.h1.runtime import generate
from scripts import h1_multimodal_benchmark as cli
from test_museva_phase2_pilot import original_api_mock


class Music:
    def embed_batch_text(self,texts,use_mapper):
        assert use_mapper is False
        a=np.zeros((len(texts),768),np.float32)
        for i in range(len(texts)):a[i,i]=2
        return a
    def map_text_embeddings(self,v,seed,normalize):
        assert seed==0 and normalize is True
        return v/np.linalg.norm(v)
    def tokenize(self,v):return np.arange(12,dtype=np.int32)


class ContractTests(unittest.TestCase):
    def ollama_fixture(self,root,origin=True,provider='gemma'):
        media='application/vnd.docker.distribution.manifest.v2+json'
        local={'schemaVersion':2,'mediaType':media,'config':{'digest':'sha256:'+'1'*64,'size':1},
               'layers':[{'mediaType':'application/vnd.ollama.image.model','digest':'sha256:'+'2'*64,'size':2}],
               'runner':'llamacpp','format':'gguf'}
        blob=root/'origin.json';save(blob,local);sha=digest(blob)
        (root/'blobs').mkdir();(root/'blobs'/('sha256-'+sha)).write_bytes(blob.read_bytes())
        if origin:
            local['layers'] += [{'mediaType':'application/vnd.ollama.manifest.list.v2+json','digest':'sha256:'+'3'*64,'size':3},
                                {'mediaType':media,'digest':'sha256:'+sha,'size':blob.stat().st_size}]
        manifest=root/'manifest.json';save(manifest,local)
        model={'provider':'ollama','key':provider,'model':'gemma4:e4b' if provider=='gemma' else 'qwen3.5:4b',
               'manifest':str(manifest),'manifest_sha256':digest(manifest)}
        return model,sha

    def test_ollama_plain_and_augmented_manifest_digests(self):
        for origin in (False,True):
            with self.subTest(origin=origin),tempfile.TemporaryDirectory() as td:
                root=Path(td);model,sha=self.ollama_fixture(root,origin)
                self.assertEqual(ollama_server_digests(model,root),[model['manifest_sha256']]+([sha] if origin else []))

    def test_ollama_manifest_corruption_and_different_payload_rejected(self):
        for mutation in ('local_sha','blob_sha','blob_size','config','layer','runner','ambiguous','path_digest'):
            with self.subTest(mutation=mutation),tempfile.TemporaryDirectory() as td:
                root=Path(td);model,sha=self.ollama_fixture(root);path=Path(model['manifest']);local=read(path)
                if mutation=='blob_sha':
                    blob=root/'blobs'/('sha256-'+sha);b=blob.read_bytes();blob.write_bytes(b.replace(b'gguf',b'fake'))
                elif mutation=='local_sha':path.write_text('{}')
                else:
                    if mutation=='blob_size':local['layers'][-1]['size']+=1
                    if mutation=='config':local['config']['digest']='sha256:'+'4'*64
                    if mutation=='layer':local['layers'][0]['digest']='sha256:'+'4'*64
                    if mutation=='runner':local['runner']='other'
                    if mutation=='ambiguous':local['layers'].append(local['layers'][-1])
                    if mutation=='path_digest':local['layers'][-1]['digest']='sha256:../../other'
                    path.write_text(json.dumps(local));model['manifest_sha256']=digest(path)
                with self.assertRaises(ValueError):ollama_server_digests(model,root)

    def test_ollama_worker_checks_origin_digest_before_image_inference(self):
        for provider in ('gemma','qwen'):
            with self.subTest(provider=provider),tempfile.TemporaryDirectory() as td:
                root=Path(td);model,sha=self.ollama_fixture(root,provider=provider)
                image=root/'image.png';Image.new('RGB',(4,4)).save(image)
                plan={'config':{'cache':str(root/'cache'),'vlm':{'ollama_host':'http://mock.invalid','timeout_seconds':1,
                      'prompt':'mock','allow_extra_tags':False,'aggregation':'per_tag_mapper_mean'}},
                      'models':{'ollama_root':str(root),'methods':{'V2':model}},'preprocess':{},
                      'selected':[{'id':'synthetic','image_path':str(image),'image_sha256':digest(image)}]}
                def get(url,**kwargs):
                    value={'models':[{'name':model['model'],'digest':'sha256:'+sha}]} if url.endswith('/api/tags') else {'version':'mock'}
                    return SimpleNamespace(raise_for_status=lambda:None,json=lambda:value)
                async def infer(*args):return {'raw':'calm, piano, slow tempo'}
                with patch('httpx.get',side_effect=get),patch('httpx.post',return_value=SimpleNamespace(raise_for_status=lambda:None)),patch('evaluation.h1.conditions.infer_vlm',side_effect=infer):
                    vlm_texts(plan,'V2',root/'output')
                result=read(root/'output/conditions/V2/synthetic.json')
                self.assertEqual(result['server_identity']['model']['digest'],'sha256:'+sha)
                self.assertEqual(result['server_identity']['registered_manifest_sha256'],model['manifest_sha256'])
                with patch('httpx.get',return_value=SimpleNamespace(raise_for_status=lambda:None,json=lambda:{'models':[{'name':model['model'],'digest':'0'*64}]})),\
                     patch('httpx.post',side_effect=AssertionError('No unload/request on unverified model')),\
                     patch('evaluation.h1.conditions.infer_vlm',side_effect=AssertionError('No image inference')):
                    with self.assertRaisesRegex(ValueError,'differs'):vlm_texts(plan,'V2',root/'mismatch')

    def test_validation_preflight_never_opens_test_sources(self):
        from evaluation.h1.pipeline import preflight
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);metadata=root/'valid/metadata.jsonl';metadata.parent.mkdir();metadata.write_text('mock')
            media=root/'val.bin';media.write_bytes(b'mock');s=media.stat()
            val={'image_path':str(media),'audio_path':str(media),'image_stat':[s.st_size,s.st_mtime_ns], 'audio_stat':[s.st_size,s.st_mtime_ns]}
            forbidden=root/'test/NEVER_OPEN'
            ds={'source':{'metadata':{str(metadata):digest(metadata),str(forbidden):'not-read'}},
                'sets':{'pilot':[val],'main':[{'image_path':str(forbidden),'audio_path':str(forbidden)}]},
                'main_count':625,'main_split':'test','pilot_split':'val'}
            ds['fingerprint']=identity(ds);save(root/'dataset.json',ds)
            c={'dataset_audit':str(root),'models':{},'python':{'mrt2':'unused','projection':'unused'},
               'vlm':{'external_api_approved':False,'max_transport_attempts':1},'audio_analysis':{'clap':{'enabled':False}}}
            with patch('evaluation.h1.pipeline.model_sources',return_value={}),patch('evaluation.h1.pipeline.subprocess.run',return_value=SimpleNamespace(returncode=0,stdout='{}')):
                plan=preflight(c,validation_only=True)
            self.assertEqual(plan['static_scope'],'validation_only')
            with self.assertRaisesRegex(ValueError,'Preparation-only'):registration(c,plan)

    def test_practical_vlm_mean_is_not_renormalized(self):
        value,meta=style_condition(Music(),'V1',{'texts':['calm','piano']})
        self.assertAlmostEqual(float(np.linalg.norm(value)),np.sqrt(.5),places=6)
        np.testing.assert_array_equal(value[:2],[.5,.5]);self.assertEqual(meta['mapper_input_count'],2)

    def test_audio_raw_and_text_unit_are_distinct(self):
        v=np.full(768,2.,np.float32)
        a,am=style_condition(Music(),'D1',{'value':v.tolist(),'space':'musiccoca_audio'})
        t,tm=style_condition(Music(),'D3',{'value':v.tolist(),'space':'musiccoca_text_raw'})
        np.testing.assert_array_equal(a,v);self.assertAlmostEqual(np.linalg.norm(t),1.,places=5)
        self.assertNotEqual(am['space'],tm['space'])
        with self.assertRaises(ValueError):style_condition(Music(),'D3',{'value':v,'space':'unknown'})

    def test_cache_identity_and_completed_calls_only(self):
        with tempfile.TemporaryDirectory() as t:
            calls=[]
            def produce():calls.append(1);return {'raw':'calm, piano'}
            a=cache_value(t,'key',produce);b=cache_value(t,'key',lambda:self.fail('API called twice'))
            self.assertEqual(a,b);self.assertEqual(len(calls),1)
            key=request_identity({'model':'a'},'image','prompt',{'seed':42},{'size':1024})
            changed=request_identity({'model':'a'},'image','prompt',{'seed':43},{'size':1024})
            self.assertNotEqual(key,changed)
            with self.assertRaises(RuntimeError):cache_value(t,'failed',lambda:(_ for _ in ()).throw(RuntimeError('transport')))
            self.assertFalse((Path(t)/'failed.json').exists())

    def test_inference_records_request_without_gold_metadata(self):
        from magenta_rt.vlm import INSTRUCTION
        sent=[]
        class Client:
            async def post(self,url,**kw):
                sent.append(kw['json']);return SimpleNamespace(status_code=200,json=lambda:{'message':{'content':'calm, piano, slow'},'model':'gemma4:e4b','done_reason':'stop'},raise_for_status=lambda:None)
            async def aclose(self):pass
        class Backend:
            def __init__(self,*args,**kwargs):self.client=Client()
            async def infer(self,jpeg):
                response=await self.client.post('/api/chat',json={'messages':[{'role':'user','content':INSTRUCTION,'images':['artificial-image-only']} ]})
                return response.json()['message']['content']
            async def close(self):await self.client.aclose()
        with tempfile.TemporaryDirectory() as t,patch('magenta_rt.vlm.VlmBackend',Backend):
            settings={'prompt':INSTRUCTION,'ollama_host':'http://127.0.0.1:1','timeout_seconds':1,'max_transport_attempts':2,'retry_delay_seconds':0}
            r=asyncio.run(infer_vlm({'key':'gemma','model':'gemma4:e4b','provider':'ollama'},b'ARTIFICIAL',settings,Path(t)/'attempt.json'))
            self.assertEqual(r['raw'],'calm, piano, slow');self.assertEqual(len(sent),1)
            self.assertEqual(set(sent[0]),{'messages'});self.assertEqual(set(sent[0]['messages'][0]),{'role','content','images'})
            self.assertEqual(sent[0]['messages'][0]['content'],INSTRUCTION)

    def test_transport_retry_is_sanitized_and_content_is_not_retried(self):
        from magenta_rt.vlm import INSTRUCTION
        class Backend:
            calls=0
            def __init__(self,*a,**k):self.client=SimpleNamespace(post=None,aclose=self.close)
            async def infer(self,jpeg):
                Backend.calls+=1
                if Backend.calls==1:raise asyncio.TimeoutError('SECRET_NOT_TO_LOG')
                return 'calm, piano'
            async def close(self):pass
        settings={'prompt':INSTRUCTION,'ollama_host':'local','timeout_seconds':1,'max_transport_attempts':2,'retry_delay_seconds':0}
        with tempfile.TemporaryDirectory() as t,patch('magenta_rt.vlm.VlmBackend',Backend):
            path=Path(t)/'attempt.json';asyncio.run(infer_vlm({'key':'gemma','model':'gemma4:e4b','provider':'ollama'},b'x',settings,path))
            self.assertEqual(Backend.calls,2);self.assertNotIn('SECRET',path.read_text())
            Backend.calls=0
            async def bad(*args):Backend.calls+=1;raise ValueError('SECRET_CONTENT')
            with patch.object(Backend,'infer',bad):
                with self.assertRaises(RuntimeError):asyncio.run(infer_vlm({'key':'gemma','model':'gemma4:e4b','provider':'ollama'},b'x',settings,path))
                self.assertEqual(Backend.calls,1);self.assertNotIn('SECRET',path.read_text())


class MetricsTests(unittest.TestCase):
    def test_image_bootstrap_does_not_count_seeds_as_images(self):
        rows=[{'image_id':str(i),'method':m,'value':v,'seed':s} for i in range(3) for s in (0,1) for m,v in (('V1',3.),('D1',1.))]
        r=paired_summary(rows,'value',repeats=50);d=r['paired']['D1-V1']
        self.assertEqual(d['images'],3);self.assertEqual(d['mean_difference'],-2);self.assertEqual(d['ci95'],[-2.,-2.])

    def test_independent_pair_and_group_retrieval(self):
        x=np.eye(3,dtype=np.float32);rows=[{'group_id':str(i//2)} for i in range(3)]
        r=feature_metrics(x[[1,0,2]],x,rows)
        self.assertEqual(r['group_recall']['1'],1);self.assertAlmostEqual(r['strict_recall']['1'],1/3)

    def test_mapper_diagnostic_between_images_is_exact(self):
        v=np.array([[1.,0],[0,1],[-1,0]],np.float32)
        rows=[{'group_id':str(i),'image_key':str(i)} for i in range(3)]
        r=between(v,rows);self.assertEqual(r['all_pairs'],3);self.assertAlmostEqual(r['cosine']['mean'],-1/3)
        self.assertAlmostEqual(r['l2']['mean'],(2*np.sqrt(2)+2)/3)

    def test_generic_external_selection_is_deterministic_and_disjoint(self):
        rows=[{'id':str(i),'genre':str(i%3)} for i in range(80)]
        a=select(rows,10,50,42);b=select(rows,10,50,42)
        self.assertEqual(a,b);self.assertFalse({r['id'] for r in a['pilot']}&{r['id'] for r in a['main']})
        with self.assertRaises(ValueError):select(rows,50,50,42)

    def test_test_group_leakage_is_rejected_before_media_access(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);(root/'test').mkdir();row={'id':'train-group__x'}
            (root/'test/metadata.jsonl').write_text('\n'.join(json.dumps(row) for _ in range(625)))
            c={'dataset_root':str(root)};index={'ids':{'train-group__used'},'images':set(),'pixels':set(),'audio':set()}
            with self.assertRaisesRegex(ValueError,'overlap'):museva_manifest(c,index)


class RuntimeTests(unittest.TestCase):
    def make_run(self,base):
        c=config_parts(cli.DEFAULT);c['cache']=str(base/'cache');c['audio_analysis']['bootstrap_repeats']=30
        c['reports']={'pilot':str(base/'pilot.md'),'main':str(base/'main.md')}
        root=base/'run';root.mkdir()
        for f in ('conditions','embeddings','rvq','audio','audio_analysis','metrics','listening','reports','logs'):(root/f).mkdir()
        selected=[]
        for i in range(2):
            im=base/f'{i}.png';Image.new('RGB',(4,4),(i*100,50,10)).save(im)
            selected.append({'id':'sample'+str(i),'image_path':str(im),'image_sha256':digest(im),'split':'test','genre':'test-genre','emotion':'test-emotion'})
        plan={'signature':'SYNTHETIC_ONLY','config':c,'models':c['models'],'selected':selected,'methods':list(c['models']['methods']),
              'frames':2,'seconds':.08,'mode':'pilot'}
        for method in plan['methods']:
            folder=root/('conditions' if method.startswith('V') else 'embeddings')/method;folder.mkdir()
            for row in selected:
                item={'id':row['id'],'image_sha256':row['image_sha256'],'key':method+row['id'],'status':'complete'}
                if method.startswith('V'):item['texts']=['calm','piano']
                else:item.update(value=np.full(768,2.,np.float32).tolist(),space=c['models']['methods'][method]['space'])
                save(folder/(row['id']+'.json'),item)
        save(root/'plan.json',plan)
        return root,plan

    def test_seven_method_generation_analysis_blind_and_reaggregation(self):
        with tempfile.TemporaryDirectory() as t:
            base=Path(t);root,plan=self.make_run(base);music=Music();mrt=original_api_mock()
            mrt._style_model.tokenize=music.tokenize;mrt.tokenize_style=music.tokenize
            generate(plan,root,factory=lambda _: (music,mrt,6,{'synthetic':True}))
            self.assertEqual(mrt.total_inits,14)
            a=aggregate(root);self.assertEqual(a['perceptual_scores'],'unrated');self.assertEqual(a['image_music_fit']['status'],'not_evaluated')
            original={str(p):digest(p) for p in root.rglob('*') if p.is_file()}
            aggregate(root)
            for p,sha in original.items():self.assertEqual(digest(p),sha)
            public=root/'listening/analysis_001/blind'
            text=(public/'index.html').read_text();self.assertNotIn('sample0',text);self.assertNotIn('ImageBind',text);self.assertNotIn('Direct-Audio',text)
            key=read(root/'metrics/analysis_001_private_key.json');self.assertEqual(len(key['clips']),14)
            self.assertEqual({c['gain'] for c in key['clips'].values()},{key['gain']})
            manifest=next((root/'audio').glob('*D1*.json'));m=read(manifest)
            self.assertEqual(m['actual_conditioning']['style_before_offset'][6:],[-1]*6)

    def test_partial_results_are_not_success(self):
        with tempfile.TemporaryDirectory() as t:
            root,plan=self.make_run(Path(t))
            with self.assertRaises(ValueError):aggregate(root)
            self.assertFalse((root/'reports/completion.json').exists())

    def test_default_cli_never_runs_inference(self):
        plan={'pending':['unavailable independent model'],'counts':{},'dataset':{'main_split':'test'},'signature':'test','evaluation_status':{}}
        with patch('evaluation.h1.pipeline.preflight',return_value=plan),patch('evaluation.h1.pipeline.run',side_effect=AssertionError('real inference')),patch('sys.stdout',io.StringIO()):self.assertEqual(cli.main([]),0)
        with patch('sys.stderr',io.StringIO()),self.assertRaises(SystemExit):cli.main(['--worker','generate'])

    def test_main_requires_complete_pilot_before_any_worker(self):
        with tempfile.TemporaryDirectory() as t:
            c=config_parts(cli.DEFAULT);c['output']=str(Path(t)/'benchmark');c['vlm']['external_api_approved']=True
            with patch('evaluation.h1.pipeline.registration',return_value={'signature':'frozen'}),patch.dict(os.environ,{'GEMINI_API_KEY':'FAKE_FOR_MOCK_ONLY'}),patch('evaluation.h1.pipeline.subprocess.run',side_effect=AssertionError('worker started')):
                with self.assertRaises(FileNotFoundError):run(c,'main')

    def test_config_and_nonzero_seed_changes_fail_closed(self):
        with tempfile.TemporaryDirectory() as t:
            original=read(cli.DEFAULT);original['seeds']=[3];p=Path(t)/'config.json';save(p,original)
            with self.assertRaisesRegex(ValueError,'Seed0'):config_parts(p)


if __name__=='__main__':unittest.main()
