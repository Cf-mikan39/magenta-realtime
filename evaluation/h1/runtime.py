"""Explicit-only MRT2 generation. Injectable factory for synthetic tests."""
import time
from .common import *
from .conditions import style_condition,cache_value
from projection.pilot_runtime import generate_independent,audio_diagnostics

def generate(plan,root,factory=None):
    import soundfile as sf
    if factory is None:
        from projection.pilot_runtime import real_models
        factory=real_models
    c=plan['config'];models=plan['models']
    music,mrt,reserved,env=factory({'config':{'musiccoca':models['musiccoca'],'mrt2_checkpoint':models['mrt2_checkpoint']}})
    atomic(root/'logs/generation_environment.json',env)
    for row in plan['selected']:
        for method in plan['methods']:
            if method.startswith('V'):item=read(root/'conditions'/method/(row['id']+'.json'))
            else:item=read(root/'embeddings'/method/(row['id']+'.json'))
            if item['id']!=row['id'] or item['image_sha256']!=row['image_sha256']:raise ValueError('Condition input row mismatch')
            key=identity({'image':row['image_sha256'],'input_key':item['key'],'texts':item.get('texts'),
                'model':models['methods'][method],
                'assets':models['musiccoca_assets'],'config':{'aggregation':c['vlm']['aggregation'],'mapper_seed':0}})
            def produce():
                value,meta=style_condition(music,method,item)
                codes=np.asarray(music.tokenize(value))
                if codes.shape!=(12,) or codes.dtype.kind not in 'iu' or (codes<0).any() or (codes>1023).any():raise ValueError('Invalid RVQ12')
                serial={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in meta.items()}
                return {'value':value.tolist(),'rvq12':codes.tolist(),'contract':serial,'image_sha256':row['image_sha256']}
            condition=cache_value(absolute(c['cache'])/'condition',key,produce)
            value=np.asarray(condition['value'],np.float32);codes=np.asarray(condition['rvq12'],np.int32)
            if not np.array_equal(mrt.tokenize_style(value),codes):raise ValueError('MRT2 RVQ differs from cached style condition')
            stem=row['id']+'_'+method+'_seed0';array(root/'embeddings'/(stem+'__style.npy'),value);array(root/'rvq'/(stem+'__rvq12.npy'),codes)
            atomic(root/'conditions'/(stem+'.json'),condition)
            started=time.perf_counter();wave,actual=generate_independent(mrt,value,codes,plan['frames'],reserved);elapsed=time.perf_counter()-started
            samples=np.asarray(wave.samples);stats=audio_diagnostics(samples,wave.sample_rate,plan['frames'])
            stats.update(abs_gt_1_samples=int(np.count_nonzero(abs(samples)>1)),fraction_abs_gt_1=float(np.mean(abs(samples)>1)))
            atomic(root/'logs'/(stem+'_diagnostics.json'),stats)
            if stats['nonfinite_samples']:raise ValueError('Nonfinite generated audio; no replacement sampling')
            wav='audio/'+stem+'.wav'
            with (root/wav).open('xb') as f:sf.write(f,samples,48000,format='WAV',subtype='FLOAT')
            decoded,rate=sf.read(root/wav,dtype='float32',always_2d=True)
            if rate!=48000 or not np.array_equal(decoded,samples):raise ValueError('Original FLOAT WAV roundtrip mismatch')
            atomic(root/'audio'/(stem+'.json'),{'status':'complete','registration':plan['signature'],'image_id':row['id'],
                'method':method,'generation_seed':0,'parameter_seed':42,'generation':c['generation'],
                'checkpoint':models['methods'][method],'mrt2_checkpoint_sha256':models['mrt2_sha256'],
                'space_contract':condition['contract'],'rvq12':codes.tolist(),'actual_conditioning':actual,'seconds':elapsed,
                'audio':stats,'wav':wav,'wav_sha256':digest(root/wav),'gain':1.,'original':True})
            print('GENERATED',method,row['id'],flush=True)
