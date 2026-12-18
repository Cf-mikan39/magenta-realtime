"""Frozen adapters around current VLM and Direct routes; no import-time NN."""
import asyncio
import fcntl
import os
import time
from types import SimpleNamespace
from .common import *

def cache_value(root,key,produce):
    """Process lock avoids duplicate billed calls. Failed attempts are retained."""
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    with (root/(key+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=root/(key+'.json')
        if path.exists():
            value=read(path)
            if (value.get('key')!=key or value.get('status')!='complete' or
                value.get('fingerprint')!=identity({k:v for k,v in value.items() if k!='fingerprint'})):
                raise ValueError('Cache identity/status/content mismatch')
            return value
        value=produce();value.update(key=key,status='complete');value['fingerprint']=identity(value);atomic(path,value);return value

def request_identity(model,image_sha,prompt_sha,settings,preprocess):
    return identity({'model':model,'image':image_sha,'prompt':prompt_sha,'settings':settings,'preprocess':preprocess})

def ollama_server_digests(model,ollama_root):
    """Accept a pinned local manifest or its content-verified origin manifest.

    Ollama's local manifest may append provenance blobs to the original
    distribution manifest. /api/tags then reports the original blob's digest,
    not the SHA of that augmented local file. Never trust a digest descriptor
    alone: verify its blob bytes and identical config/ordered payload layers.
    """
    import re
    manifest=absolute(model['manifest'])
    if digest(manifest)!=model['manifest_sha256']:
        raise ValueError('Registered Ollama local manifest changed')
    local=read(manifest)
    media='application/vnd.docker.distribution.manifest.v2+json'
    origins=[layer for layer in local['layers'] if layer['mediaType']==media]
    accepted=[model['manifest_sha256']]
    if not origins:return accepted
    if len(origins)!=1:raise ValueError('Ambiguous Ollama origin manifests')
    origin=origins[0]
    if not re.fullmatch(r'sha256:[0-9a-f]{64}',origin['digest']):
        raise ValueError('Invalid Ollama origin digest')
    blob=absolute(ollama_root)/'blobs'/origin['digest'].replace(':','-')
    sha=origin['digest'].split(':')[1]
    if blob.stat().st_size!=origin['size'] or digest(blob)!=sha:
        raise ValueError('Ollama origin blob SHA/size mismatch')
    provenance={media,'application/vnd.ollama.manifest.list.v2+json'}
    payload={**local,'layers':[layer for layer in local['layers'] if layer['mediaType'] not in provenance]}
    if read(blob)!=payload:
        raise ValueError('Ollama origin config/layers differ from registered local model')
    return accepted+[sha]

async def infer_vlm(model,jpeg,c,attempt_path):
    from magenta_rt.vlm import VlmBackend,MODELS,INSTRUCTION
    if MODELS[model['key']][1]!=model['model'] or INSTRUCTION!=c['prompt']:raise ValueError('Live VLM model/prompt changed since freeze')
    backend=VlmBackend(model['key'],host=c['ollama_host'],timeout=c['timeout_seconds']);original=backend.client
    captured={};attempts=[]
    if model['provider']=='ollama':
        async def post(url,**kwargs):
            response=await original.post(url,**kwargs)
            if response.status_code<400:
                d=response.json();captured.update(raw=d.get('message',{}).get('content',''),model_version=d.get('model'),
                    usage={k:d.get(k) for k in ('prompt_eval_count','eval_count','total_duration')})
            return response
        backend.client=SimpleNamespace(post=post,aclose=original.aclose)
    else:
        async def content(**kwargs):
            r=await original.models.generate_content(**kwargs);u=getattr(r,'usage_metadata',None)
            captured.update(raw=r.text or '',model_version=getattr(r,'model_version',None),
                            usage=u.model_dump(mode='json') if u is not None else None)
            return r
        backend.client=SimpleNamespace(models=SimpleNamespace(generate_content=content),aclose=original.aclose)
    try:
        for attempt in range(c['max_transport_attempts']):
            started=time.perf_counter()
            try:
                raw=await asyncio.wait_for(backend.infer(jpeg),timeout=c['timeout_seconds'])
                if model['provider']=='gemini':
                    usage=captured.get('usage') or {};rates=c['gemini_pricing']
                    ip=rates['input_usd_per_million_tokens'];op=rates['output_usd_per_million_tokens']
                    captured['estimated_success_response_usd']=((usage.get('prompt_token_count',0)*ip+usage.get('candidates_token_count',0)*op)/1e6
                        if ip is not None and op is not None else None)
                attempts.append({'attempt':attempt+1,'status':'complete','seconds':time.perf_counter()-started})
                atomic(attempt_path,{'attempts':attempts,'response':captured})
                return {'raw':raw,'response':captured,'attempts':attempts,'provider':model['provider'],'model':model['model']}
            except Exception as exc:
                import httpx
                code=getattr(getattr(exc,'response',None),'status_code',getattr(exc,'code',None))
                transient=isinstance(exc,(httpx.TransportError,asyncio.TimeoutError)) or code in (429,500,502,503,504)
                attempts.append({'attempt':attempt+1,'status':'failed','exception_type':type(exc).__name__,'http_status':code if isinstance(code,int) else None,
                                 'retryable_transport':transient,'seconds':time.perf_counter()-started})
                atomic(attempt_path,{'attempts':attempts,'response':captured})
                if not transient or attempt+1==c['max_transport_attempts']:raise RuntimeError('VLM request failed; inspect sanitized attempt journal') from None
                await asyncio.sleep(c['retry_delay_seconds'])
    finally:await backend.close()

def vlm_texts(plan,method,output):
    """Only image bytes are passed to the backend; gold labels stay private."""
    from magenta_rt.vlm import prepare_image,parse_music_tags
    c=plan['config'];models=plan['models'];settings=c['vlm'];model=models['methods'][method]
    folder=Path(output)/'conditions'/method;folder.mkdir(parents=True,exist_ok=True)
    cache=absolute(c['cache'])/'vlm_text'
    server_identity=None
    try:
        if model['provider']=='ollama':
            # Check server identity before any image is sent; a local tag may
            # have been replaced since the registered manifest was read.
            import httpx
            expected=ollama_server_digests(model,models['ollama_root'])
            tags=httpx.get(settings['ollama_host']+'/api/tags',timeout=settings['timeout_seconds']);tags.raise_for_status()
            found=[x for x in tags.json().get('models',[]) if x.get('name')==model['model']]
            if len(found)!=1:
                raise ValueError('Registered Ollama model tag missing or ambiguous: '+model['model'])
            if found[0].get('digest','').removeprefix('sha256:') not in expected:
                raise ValueError('Ollama server model digest differs from verified registered manifests: '+model['model'])
            version=httpx.get(settings['ollama_host']+'/api/version',timeout=settings['timeout_seconds']);version.raise_for_status()
            server_identity={'model':found[0],'server_version':version.json(),
                             'registered_manifest_sha256':model['manifest_sha256'],'verified_manifest_digests':expected}
        for row in plan['selected']:
            if digest(row['image_path'])!=row['image_sha256']:raise ValueError('Image changed')
            jpeg=prepare_image(Path(row['image_path']).read_bytes())
            key=request_identity(model,row['image_sha256'],identity(settings['prompt']),settings,plan['preprocess'])
            started=time.perf_counter()
            result=cache_value(cache,key,lambda:asyncio.run(infer_vlm(model,jpeg,settings,folder/(row['id']+'_attempts.json'))))
            # Malformed musical content is not a transport retry; preserve it.
            tags=parse_music_tags(result['raw'],allow_extra_tags=settings['allow_extra_tags'])
            atomic(folder/(row['id']+'.json'),{**result,'id':row['id'],'image_sha256':row['image_sha256'],
                'jpeg_sha256':__import__('hashlib').sha256(jpeg).hexdigest(),'tags':list(tags),
                'texts':list(tags) if settings['aggregation']=='per_tag_mapper_mean' else [', '.join(tags)],
                'aggregation':settings['aggregation'],'seconds_including_cache':time.perf_counter()-started})
            # Retain the actual local server quantization/version without keys.
            if server_identity is not None:
                job=read(folder/(row['id']+'.json'));job['server_identity']=server_identity;atomic(folder/(row['id']+'.json'),job)
    finally:
        if model['provider']=='ollama' and server_identity is not None:
            import httpx
            # Local VLM and MRT2 are sequential. Failure to unload stops the run.
            r=httpx.post(settings['ollama_host']+'/api/generate',json={'model':model['model'],'keep_alive':0},timeout=settings['timeout_seconds'])
            r.raise_for_status()

def project(plan,method,output):
    from projection.encoders import create_encoder,encoder_identity
    from projection.inference import ProjectionPredictor
    from projection.direct_text_training import TextPredictor
    from .pipeline import verify_model_sources
    verify_model_sources(plan)
    c=plan['config'];m=plan['models']['methods'][method];kind=m['encoder']
    pred=ProjectionPredictor(absolute(m['checkpoint']),c['device']) if m['space']=='musiccoca_audio' else TextPredictor(absolute(m['checkpoint']),c['device'])
    cp=pred.checkpoint if hasattr(pred,'checkpoint') else pred.cp
    if cp['epoch']!=m['epoch'] or cp.get('synthetic'):
        raise ValueError('Checkpoint epoch/dataset contract mismatch')
    encoder=create_encoder(kind,absolute(plan['models']['image_weights'][kind]),c['device'])
    if encoder_identity(encoder.metadata)!=encoder_identity(cp['image_contract']):raise ValueError('Online encoder differs from training contract')
    folder=Path(output)/'embeddings'/method;folder.mkdir(parents=True,exist_ok=True)
    for row in plan['selected']:
        if digest(row['image_path'])!=row['image_sha256']:raise ValueError('Image changed')
        key=identity({'image_sha':row['image_sha256'],'model':m,'encoder':encoder_identity(encoder.metadata),'device':c['device']})
        def produce():
            start=time.perf_counter();x=encoder.encode([row['image_path']])
            v=pred.predict_features(x,encoder.metadata)[0] if m['space']=='musiccoca_audio' else pred.predict(x)[0]
            return {'value':v.tolist(),'space':m['space'],'seconds':time.perf_counter()-start,'checkpoint_sha256':m['sha256'],'encoder':encoder.metadata}
        value=cache_value(absolute(c['cache'])/'direct',key,produce)
        atomic(folder/(row['id']+'.json'),{**value,'id':row['id'],'image_sha256':row['image_sha256']})

def style_condition(music,method,item):
    """Main VLM path exactly matches VisualSession + VisualConditioning."""
    if method.startswith('V'):
        raw=np.asarray(music.embed_batch_text(item['texts'],use_mapper=False),np.float32)
        mapped=np.stack([music.map_text_embeddings(v,seed=0,normalize=True) for v in raw])
        value=np.mean(mapped,axis=0,dtype=np.float32)
        return value,{'space':'musiccoca_audio_mapper_unit_mean','normalization':'per-tag L2 then arithmetic mean; NO final L2',
            'raw_text':raw,'mapped_unit':mapped,'texts':item['texts'],'mapper_seed':0,'mapper_input_count':len(raw)}
    raw=np.asarray(item['value'],np.float32)
    if raw.shape!=(768,) or not np.isfinite(raw).all():raise ValueError('Invalid Direct Raw768')
    if item['space']=='musiccoca_audio':
        return raw.copy(),{'space':'musiccoca_audio','normalization':'raw; no Mapper or L2','raw_audio':raw,'mapper_input_count':0}
    if item['space']!='musiccoca_text_raw':raise ValueError('Wrong Direct space')
    mapped=music.map_text_embeddings(raw,seed=0,normalize=True)
    return mapped,{'space':'musiccoca_audio_mapper_unit','normalization':'Mapper then per-vector L2','raw_text':raw,
                   'mapped_unit':mapped,'mapper_seed':0,'mapper_input_count':1}
