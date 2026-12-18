"""Explicit subprocess workers. Projection/Torch and MusicCoCa remain isolated."""
import asyncio
import hashlib
import time
from pathlib import Path
import numpy as np
from .common import *
from .requests import tags


def raw_path(root, method, job):
    return Path(root)/'raw'/method/(job['key']+'.json')


def validate_raw(record,method,job):
    if record.get('status')!='complete' or record.get('method')!=method or record.get('job')!=job:
        raise ValueError('Raw artifact belongs to a different input/method/repeat')
    if not isinstance(record.get('input_key'),str) or len(record['input_key'])!=64:
        raise ValueError('Raw artifact missing request identity')
    return record


def raw_record(root, method, job, value, key):
    path = raw_path(root, method, job)
    publish(path, {'status': 'complete', 'method': method, 'job': job, 'input_key': key, 'item': value})


def direct_worker(run, kind):
    from .protocol import validate_contract
    plan = checked(Path(run)/'plan.json'); p = plan['contract']; validate_contract(p)
    if versions()!=p['environments']['projection']: raise ValueError('Projection worker environment differs')
    from projection.encoders import create_encoder, encoder_identity
    from projection.inference import ProjectionPredictor
    from projection.direct_text_training import TextPredictor
    r = h1(p['config']); models = r['models']
    methods = [m for m in plan['methods'] if m.startswith('D') and models['methods'][m]['encoder'] == kind]
    for method in methods:
        for job in plan['jobs']:
            if raw_path(run,method,job).exists(): validate_raw(checked(raw_path(run,method,job)),method,job)
    pending = [(m,j) for m in methods for j in plan['jobs'] if not raw_path(run,m,j).exists()]
    if not pending: return
    encoder = create_encoder(kind, absolute(models['image_weights'][kind]), r['config']['device'])
    predictors = {}
    for method in methods:
        m = models['methods'][method]
        if digest(absolute(m['checkpoint'])) != m['sha256']: raise ValueError('Projection checkpoint changed')
        pred = ProjectionPredictor(absolute(m['checkpoint']), r['config']['device']) if m['space']=='musiccoca_audio' else TextPredictor(absolute(m['checkpoint']),r['config']['device'])
        cp = pred.checkpoint if hasattr(pred,'checkpoint') else pred.cp
        if cp['epoch'] != m['epoch'] or cp.get('synthetic') or encoder_identity(encoder.metadata) != encoder_identity(cp['image_contract']):
            raise ValueError('H1 checkpoint/image encoder contract mismatch')
        predictors[method] = pred
    for index, job in enumerate(plan['jobs']):
        todo = [m for m in methods if not raw_path(run,m,job).exists()]
        if not todo: continue
        im = job['image']
        if digest(im['path']) != im['image_sha256']: raise ValueError('Shared augmented image changed')
        start = time.perf_counter(); features = encoder.encode([im['path']])
        for method in todo:
            m = models['methods'][method]; pred = predictors[method]
            z = pred.predict_features(features,encoder.metadata)[0] if m['space']=='musiccoca_audio' else pred.predict(features)[0]
            key = identity([p['fingerprint'],method,job['key'],im['image_sha256'],encoder_identity(encoder.metadata)])
            raw_record(run, method, job, {'value':z.tolist(),'space':m['space'], 'checkpoint_sha':m['sha256'],
                       'encoder':encoder.metadata,'seconds_shared_encoder_plus_projection':time.perf_counter()-start,
                       'fresh_model_inference':True}, key)
        if index%5==0 or index+1==len(plan['jobs']): print('Direct',kind,index+1,'/',len(plan['jobs']),flush=True)


def local_identity(r, method):
    import httpx
    from evaluation.h1.conditions import ollama_server_digests
    m = r['models']['methods'][method]; s = r['config']['vlm']
    allowed = ollama_server_digests(m,r['models']['ollama_root'])
    response=httpx.get(s['ollama_host']+'/api/tags',timeout=s['timeout_seconds']); response.raise_for_status()
    matches=[v for v in response.json().get('models',[]) if v.get('name')==m['model']]
    if len(matches)!=1 or matches[0].get('digest','').removeprefix('sha256:') not in allowed:
        raise ValueError('Ollama registered model digest mismatch')
    version=httpx.get(s['ollama_host']+'/api/version',timeout=s['timeout_seconds']); version.raise_for_status()
    return {'model':matches[0],'version':version.json(),'verified_digests':allowed}


def vlm_worker(run, method, queue=None):
    from magenta_rt.vlm import prepare_image
    from evaluation.h1.conditions import infer_vlm
    from .protocol import validate_contract
    plan=checked(Path(run)/'plan.json'); p=plan['contract']; validate_contract(p)
    if versions()!=p['environments']['mrt2']: raise ValueError('VLM worker environment differs')
    r=h1(p['config']); m=r['models']['methods'][method]; settings=r['config']['vlm']
    pending=[j for j in plan['jobs'] if not raw_path(run,method,j).exists()]
    if not pending: return
    server=local_identity(r,method) if m['provider']=='ollama' else None
    try:
        for index,job in enumerate(plan['jobs']):
            path=raw_path(run,method,job)
            if path.exists(): validate_raw(checked(path),method,job); continue
            im=job['image']
            if digest(im['path'])!=im['image_sha256']: raise ValueError('Shared augmented image changed')
            jpeg=prepare_image(Path(im['path']).read_bytes()); jpeg_sha=hashlib.sha256(jpeg).hexdigest()
            # Repeat namespace forces new Clean inference; resume reuses the
            # corresponding completed diagnostic instead of relabelling a hit.
            key=identity([p['fingerprint'],method,jpeg_sha,job['key'],job['repeat']])
            cache=absolute(p['config']['output'])/'response_cache'/method/(key+'.json')
            if cache.exists(): response=checked(cache)['response']
            else:
                attempt=Path(run)/'attempts'/method/(job['key']+'.json')
                if m['provider']=='gemini':
                    if queue is None: raise ValueError('Explicit Gemini queue required')
                    response=queue.request(m,jpeg,settings,key)
                elif attempt.exists() and read(attempt).get('attempts',[{}])[-1].get('status')=='complete':
                    journal=read(attempt)
                    response={'raw':journal['response']['raw'],'response':journal['response'],
                              'attempts':journal['attempts'],'provider':'ollama','model':m['model']}
                else:
                    response=asyncio.run(infer_vlm(m,jpeg,settings,attempt))
                publish(cache,{'key':key,'response':response,'jpeg_sha256':jpeg_sha,'job_key':job['key'],
                               'repeat_namespace':job['repeat'],'server_identity':server})
            # Store original response before first5/parser: invalid output
            # remains auditable and is never content-retried.
            adopted=tags(response)
            raw_record(run,method,job,{**adopted,'provider_response':response,'response_cache':str(cache),
                       'response_cache_sha':digest(cache),'jpeg_sha256':jpeg_sha,'server_identity':server,
                       'fresh_inference_when_acquired':True,'repeat_namespace':job['repeat']},key)
            if index%5==0 or index+1==len(plan['jobs']): print(method,index+1,'/',len(plan['jobs']),flush=True)
    finally:
        if server is not None:
            import httpx
            response=httpx.post(settings['ollama_host']+'/api/generate',json={'model':m['model'],'keep_alive':0},timeout=settings['timeout_seconds'])
            response.raise_for_status()


class RVQ6:
    """Extract the six codebooks from actual ordered TFLite GATHER operators."""
    def __init__(self,music):
        q=music._quantizer
        gathers=[op for op in q._get_ops_details() if op['op_name']=='GATHER'][:6]
        if len(gathers)!=6: raise ValueError('Unknown RVQ graph; no guessed codebook order')
        details={d['index']:d for d in q.get_tensor_details()}
        self.books=[]; self.metadata=[]
        for op in gathers:
            index=int(op['inputs'][0]); book=q.get_tensor(index).copy()
            if book.shape!=(1024,768) or book.dtype!=np.float32 or not np.isfinite(book).all():
                raise ValueError('Unexpected actual RVQ codebook')
            self.books.append(book)
            self.metadata.append({'tensor':index,'name':details[index]['name'],
                'sha256':hashlib.sha256(book.tobytes()).hexdigest()})

    def reconstruct(self,z,tokens):
        residual=np.asarray(z,np.float32).copy(); reconstructed=np.zeros(768,np.float32)
        for book,token in zip(self.books,tokens[:6]):
            # Independently check each nearest-residual decision against the
            # actual tokenizer. Tiny rounding ties are rejected, not hidden.
            distances=np.sum((book.astype(np.float64)-residual.astype(np.float64))**2,axis=1)
            if int(np.argmin(distances))!=int(token):
                # TFLite evaluates squared norms by a matmul expression. Only
                # tolerate numerically tied minima, with the actual ID retained.
                if distances[int(token)]-distances.min()>1e-5*max(1.,distances.min()):
                    raise ValueError('Codebook order/tokenizer disagreement')
            reconstructed+=book[int(token)]; residual-=book[int(token)]
        return reconstructed


def style_worker(run):
    from magenta_rt.musiccoca import MusicCoCa
    from evaluation.h1.conditions import style_condition
    from .protocol import validate_contract
    from .metrics import vector
    plan=checked(Path(run)/'plan.json'); p=plan['contract']; validate_contract(p)
    if versions()!=p['environments']['mrt2']: raise ValueError('Style worker environment differs')
    models=p['h1_model_config']; resources=absolute(models['musiccoca'])
    for name,sha in models['musiccoca_assets'].items():
        if digest(resources/name)!=sha: raise ValueError('MusicCoCa asset differs from H1')
    music=MusicCoCa(resource_dir=resources,lazy=True); rvq=RVQ6(music)
    publish(Path(run)/'rvq_codebooks.json',{'scope':'sum of actual first6 codebook vectors, no L2; no MRT2 decoding',
                                         'quantizer_sha':models['musiccoca_assets']['pretrained_vector_quantizer.tflite'],
                                         'books':rvq.metadata})
    for method in plan['methods']:
        for index,job in enumerate(plan['jobs']):
            path=Path(run)/'styles'/method/(job['key']+'.json')
            raw=raw_path(run,method,job); record=validate_raw(checked(raw),method,job)
            if path.exists():
                old=checked(path)
                if old['raw_sha256']!=digest(raw): raise ValueError('Style parent changed')
                continue
            z,meta=style_condition(music,method,record['item']); vector(z)
            tokens=np.asarray(music.tokenize(z))
            if tokens.shape!=(12,) or tokens.dtype.kind not in 'iu' or (tokens<0).any() or (tokens>=1024).any():
                raise ValueError('Invalid RVQ12')
            reconstruction=rvq.reconstruct(z,tokens); vector(reconstruction)
            publish(path,{'status':'complete','method':method,'job':job,'raw_sha256':digest(raw),
                    'embedding':z.tolist(),'embedding_norm':float(np.linalg.norm(z.astype(np.float64))),
                    'embedding_location':'exact H1 style_condition return value, before MusicCoCa.tokenize',
                    'space':meta['space'],'normalization':meta['normalization'],
                    'rvq12':tokens.tolist(),'rvq6':tokens[:6].tolist(),'reconstruction6':reconstruction.tolist(),
                    'tags':record['item'].get('tags'),'raw':record['item'].get('raw'),
                    'raw_tag_audit':{k:record['item'][k] for k in ['raw_field_count','unique_tag_count','first5_applied','repeated_tag_fields'] if k in record['item']}})
            if index%20==0 or index+1==len(plan['jobs']): print('Style',method,index+1,'/',len(plan['jobs']),flush=True)
