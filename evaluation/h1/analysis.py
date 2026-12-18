"""Shared technical, paired and independent-feature analysis; no MusicCoCa."""
from collections import defaultdict
import itertools
import random
import shutil
import html
import json
from .common import *

def paired_summary(records,metric,bootstrap_seed=20261127,repeats=2000):
    """Average seeds WITHIN image first; bootstrap images, never clips."""
    by=defaultdict(list)
    for r in records:
        if r.get(metric) is not None:by[(r['image_id'],r['method'])].append(r[metric])
    by={k:float(np.mean(v)) for k,v in by.items()};methods=sorted({k[1] for k in by});rng=np.random.RandomState(bootstrap_seed)
    out={'methods':{},'paired':{}}
    for m in methods:out['methods'][m]=stats([v for (i,mm),v in by.items() if mm==m])
    for a,b in itertools.combinations(methods,2):
        images=sorted({i for i,m in by if m==a}&{i for i,m in by if m==b});d=np.array([by[(i,a)]-by[(i,b)] for i in images])
        if not len(d):continue
        boot=np.mean(d[rng.randint(0,len(d),size=(repeats,len(d)))],axis=1)
        out['paired'][a+'-'+b]={'images':len(images),'mean_difference':float(d.mean()),'ci95':np.percentile(boot,[2.5,97.5]).tolist()}
    return out

def feature_metrics(query,reference,rows):
    """Independent audio reference similarity + pair/group retrieval, not image-fit truth."""
    q=unit(query);r=unit(reference)
    if q.shape!=r.shape or len(rows)!=len(q):raise ValueError('Independent feature alignment mismatch')
    scores=q@r.T;order=np.argsort(-scores,axis=1,kind='stable');rank=np.array([int(np.flatnonzero(order[i]==i)[0])+1 for i in range(len(q))])
    group_rank=np.array([int(next(j for j,k in enumerate(order[i]) if rows[k]['group_id']==rows[i]['group_id']))+1 for i in range(len(q))])
    return {'paired_reference_cosine':np.diag(scores).tolist(),'strict_pair_rank':rank.tolist(),'group_rank':group_rank.tolist(),
        'gallery':len(r),'strict_recall':{str(k):float(np.mean(rank<=k)) for k in (1,5,10)},
        'group_recall':{str(k):float(np.mean(group_rank<=k)) for k in (1,5,10)},
        'random_strict_recall':{str(k):min(k,len(r))/len(r) for k in (1,5,10)},
        'meaning':'Similarity to reference audio in a fixed independent encoder; multiple valid image interpretations may score lower.'}

def load_clips(plan,root):
    clips=[read(p) for p in sorted((root/'audio').glob('*.json'))]
    expected={(r['id'],m) for r in plan['selected'] for m in plan['methods']}
    if len(clips)!=len(expected) or {(r['image_id'],r['method']) for r in clips}!=expected:raise ValueError('Not all seven-method image pairs completed')
    for m in clips:
        if m['status']!='complete' or m['registration']!=plan['signature'] or digest(root/m['wav'])!=m['wav_sha256']:raise ValueError('Clip checksum/status/registration mismatch')
    return clips

def listening(plan,root,clips,folder):
    """One physical set of anonymous FLOAT copies, named view references it."""
    import soundfile as sf
    from PIL import Image
    public=folder;public.mkdir();(public/'blind/assets').mkdir(parents=True);(public/'named').mkdir()
    gain=min(1.,plan['config']['listening']['peak_target']/max(m['audio']['peak'] for m in clips))
    rng=random.Random(plan['config']['listening']['seed']);view={'package_id':identity([(c['wav_sha256'],gain) for c in clips]),'images':[]}
    private={'package_id':view['package_id'],'clips':{},'images':{},'gain':gain,'rule':'one shared scalar across all generated clips; no per-clip normalization'}
    ordered=list(plan['selected']);rng.shuffle(ordered);cards=[]
    for i,row in enumerate(ordered,1):
        iid=f'I{i:04d}';name='assets/'+f'{rng.getrandbits(128):032x}.png'
        with Image.open(row['image_path']) as im:
            image=im.convert('RGB');image.info.clear();image.save(public/'blind'/name)
        private['images'][iid]=row['id'];items=[m for m in clips if m['image_id']==row['id']];rng.shuffle(items)
        record={'image_id':iid,'image':name,'clips':[]};named=[]
        for j,m in enumerate(items,1):
            cid=iid+f'-C{j}';file='assets/'+f'{rng.getrandbits(128):032x}.wav'
            a,sr=sf.read(root/m['wav'],dtype='float32',always_2d=True);b=a*np.float32(gain)
            if not np.isfinite(b).all() or np.max(abs(b))>plan['config']['listening']['peak_target']+1e-6:raise ValueError('Listening clipping/nonfinite')
            with (public/'blind'/file).open('xb') as f:sf.write(f,b,sr,format='WAV',subtype='FLOAT')
            d,ds=sf.read(public/'blind'/file,dtype='float32',always_2d=True)
            if ds!=sr or not np.array_equal(d,b):raise ValueError('Listening WAV mismatch')
            record['clips'].append({'blind_clip_id':cid,'audio':file})
            private['clips'][cid]={'image_id':iid,'source_image_id':row['id'],'method':m['method'],'original_sha256':m['wav_sha256'],
                'file':file,'sha256':digest(public/'blind'/file),'original_peak':m['audio']['peak'],'original_rms':m['audio']['rms'],
                'listening_peak':float(np.max(abs(b))),'listening_rms':float(np.sqrt(np.mean(b.astype(np.float64)**2))),'gain':gain}
            label=plan['models']['methods'][m['method']]['label']
            named.append('<article><h3>'+html.escape(label)+'</h3><audio controls preload="none" src="../blind/'+file+'"></audio></article>')
        view['images'].append(record)
        cards.append('<section><h2>'+iid+'</h2><img loading="lazy" src="../blind/'+name+'"><div class="clips">'+''.join(named)+'</div></section>')
    template=(ROOT/'examples/pilot_listening/index.html').read_text()
    template=template.replace('音声には自動の音量調整を加えていません。','全音声に同一の減衰率を適用した再生コピーです。')
    (public/'blind/index.html').write_text(template.replace('__PILOT_DATA__',json.dumps(view).replace('<','\\u003c')))
    shutil.copyfile(ROOT/'examples/pilot_listening/app.js',public/'blind/app.js')
    css='<style>body{font:16px system-ui;max-width:1300px;margin:auto;padding:24px}img{max-width:100%;max-height:300px}.clips{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}article{padding:14px;border:1px solid #bbb}audio{width:100%}section{margin:2em 0}</style>'
    (public/'named/index.html').write_text('<!doctype html><meta charset="utf-8"><title>H1方式比較</title>'+css+'<h1>H1方式比較</h1><p>全方式共通gain='+str(gain)+'</p>'+''.join(cards))
    (public/'index.html').write_text('<!doctype html><meta charset="utf-8"><h1>H1聴取モード</h1><p><a href="named/index.html">方式名を表示</a></p><p><a href="blind/index.html">ブラインド評価</a></p><p>独立評価者へはblindフォルダのみを配信してください。</p>')
    save(root/'metrics'/(folder.name+'_private_key.json'),private)
    return private

def aggregate(root):
    """Saved WAV/feature processing only; never starts a VLM or MRT2."""
    root=Path(root);plan=read(root/'plan.json');clips=load_clips(plan,root)
    # Reaggregation writes a fresh numbered analysis; no sealed output overwrite.
    n=1
    while (root/'audio_analysis'/f'analysis_{n:03d}').exists():n+=1
    out=root/'audio_analysis'/f'analysis_{n:03d}';out.mkdir()
    records=[]
    import soundfile as sf
    for c in clips:
        a,sr=sf.read(root/c['wav'],dtype='float32',always_2d=True)
        if not np.isfinite(a).all():raise ValueError('Nonfinite saved audio')
        records.append({'image_id':c['image_id'],'method':c['method'],'seed':c['generation_seed'],
            'peak':float(np.max(abs(a))),'rms':float(np.sqrt(np.mean(a.astype(np.float64)**2))),
            'abs_gt1_fraction':float(np.mean(abs(a)>1)),'silent':bool(np.sqrt(np.mean(a.astype(np.float64)**2))<1e-6),
            'nonfinite':0,'seconds':len(a)/sr,'sample_rate':sr,'channels':a.shape[1],'generation_seconds':c['seconds']})
    table(out/'clip_metrics.csv',records)
    result={metric:paired_summary(records,metric,repeats=plan['config']['audio_analysis']['bootstrap_repeats']) for metric in ('peak','rms','abs_gt1_fraction','generation_seconds')}
    # All group contrasts use paired image means, not a pooled set of clips.
    grouped=[]
    groups={'VLM':['V1','V2','V3'],'Direct':['D1','D2','D3','D4'],'Direct-Audio':['D1','D2'],'Direct-Text':['D3','D4'],'CLIP':['D1','D3'],'ImageBind':['D2','D4']}
    for row in plan['selected']:
        for group,methods in groups.items():
            selected=[r for r in records if r['image_id']==row['id'] and r['method'] in methods]
            if len(selected)==len(methods):grouped.append({'image_id':row['id'],'method':group,**{k:float(np.mean([r[k] for r in selected])) for k in ('peak','rms','abs_gt1_fraction')}})
    result['groups']={k:paired_summary(grouped,k,repeats=plan['config']['audio_analysis']['bootstrap_repeats']) for k in ('peak','rms','abs_gt1_fraction')}
    labels={r['id']:r for r in plan['selected']};strata={}
    for name in ('genre','emotion'):
        strata[name]={}
        for label in sorted({str(r.get(name,'unknown')) for r in plan['selected']}):
            subset=[r for r in records if str(labels[r['image_id']].get(name,'unknown'))==label]
            strata[name][label]={k:paired_summary(subset,k,repeats=plan['config']['audio_analysis']['bootstrap_repeats']) for k in ('rms','abs_gt1_fraction')}
    result['strata']=strata
    independent=root/'metrics/independent.json'
    result['independent']=read(independent) if independent.exists() else {'status':'not_evaluated','reason':'No pinned independent audio model; no fabricated fit/genre/mood scores'}
    result['image_music_fit']={'status':'not_evaluated','reason':'No independent image-audio evaluator configured; reference similarity is not an image-fit judgement'}
    result['perceptual_scores']='unrated'
    save(out/'metrics.json',result)
    listen=root/'listening'/f'analysis_{n:03d}'
    listening(plan,root,clips,listen)
    lines=['# H1 '+plan['mode']+' 結果','',f"{len(plan['selected'])}画像、{len(clips)}クリップ。Split={plan['selected'][0]['split']}。モデル・Prompt・Main画像リストは実推論前のregistrationで固定。",'',
        '| Method | Peak平均 | RMS平均 | ±1超過割合平均 | 無音本数 |','|---|---:|---:|---:|---:|']
    for m in plan['methods']:
        rs=[r for r in records if r['method']==m]
        lines.append(f"| {m} | {np.mean([x['peak'] for x in rs]):.5f} | {np.mean([x['rms'] for x in rs]):.5f} | {np.mean([x['abs_gt1_fraction'] for x in rs]):.6f} | {sum(x['silent'] for x in rs)} |")
    lines+=['','対応差・画像単位bootstrap95% CI・方式群比較・ジャンル／感情別集計は `'+str(out/'metrics.json')+'`。複数Seedを独立画像として数えない。','',
        '独立音響評価: '+result['independent'].get('status','available')+'。参照音源に似ていることと画像への適合は同じではない。','',
        '画像音楽適合性・主観音質: 未評価。Peak/RMSの診断から自然さや音楽品質の優位を結論しない。未入力スコアは補完しない。','',
        'VLMはタグごとのMapper Unit平均（最終L2なし）、Direct-Textは全体Raw Text→Mapper Unit、Direct-AudioはRaw Audio直接RVQ。','',
        'MUSE-VA Testは学習／モデル選択用Train/Valと分離されるが合成データの同分布Testであり、自然画像・MeLBenchへの外部汎化を示さない。','',
        'Q1–Q5の品質・適合性結論は独立評価／聴取の実施範囲に限定する。Q6の方式選択はH3/H4の安定性・負荷評価と合わせる。','',
        '比較ページ: `'+str(listen/'index.html')+'`。ブラインド配信はblindフォルダだけとし、private keyやnamedページを含めない。','']
    report=root/'reports'/f'results_{n:03d}.md'
    with report.open('x') as f:f.write('\n'.join(lines))
    if n==1 and plan['mode'] in ('pilot','main'):
        target=absolute(plan['config']['reports'][plan['mode']])
        if target.exists():raise FileExistsError('Primary H1 report already exists; choose a new report path before inference')
        with target.open('x') as f:f.write('\n'.join(lines))
    completion={'status':'complete','analysis':str(out),'report':str(report),'listening':str(listen),'quality':'unassessed unless independent scores exist'}
    save(root/'reports'/f'completion_{n:03d}.json',completion)
    if not (root/'reports/completion.json').exists():save(root/'reports/completion.json',completion)
    return result
