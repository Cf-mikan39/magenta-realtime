"""Explicit cleaned MeLBench manifest; never infer Indirect labels or splits."""
from collections import Counter,defaultdict
import csv
import json
import random
import sqlite3
from .common import *

def inventory(root,reflectra):
    root=Path(root);r={'melbench':{'root':str(root)},'reflectra':{}}
    source=root/'sample_metadata.csv'
    if source.exists():
        rows=list(csv.DictReader(source.open(encoding='utf-8-sig')))
        r['melbench'].update(metadata_rows=len(rows),parts=dict(Counter(x['part'] for x in rows)),genres=dict(Counter(x['genre'] for x in rows)),
            images_found=sum(1 for ext in ('*.png','*.jpg','*.jpeg','*.webp') for _ in root.rglob(ext)),metadata_sha256=digest(source),
            indirect_labels='not present in sample_metadata.csv; part1/part2 are not assumed to mean Direct/Indirect',
            original_split='not recorded',paired_intervals=sum(bool(x['youtube_id'] and x['start_seconds'] and x['end_seconds']) for x in rows))
    db=root/'audio_output/state.sqlite3'
    if db.exists():
        con=sqlite3.connect('file:'+str(db)+'?mode=ro',uri=True)
        try:
            r['melbench']['download_states']=dict(con.execute('SELECT status,count(*) FROM results GROUP BY status'))
            success=con.execute("SELECT youtube_id,file_path,file_size FROM results WHERE status='success'").fetchall()
            r['melbench']['success_files_present']=sum((root/'audio_output'/p).is_file() for _,p,_ in success)
        finally:con.close()
    ref=Path(reflectra)
    try:
        def lines(p):return [json.loads(l) for l in (ref/p/'metadata.jsonl').read_text().splitlines() if l.strip()]
        images=lines('image_table');audios=lines('audio_table');scores=lines('image_audio_scores')
        il={x['image_id'] for x in images};al={x['audio_id'] for x in audios}
        valid=all(s['image_id'] in il and len(s['audio_ids'])==len(s['scores'])==6 and set(s['audio_ids'])<=al and all(type(v) is int and 0<=v<=10 for v in s['scores']) for s in scores)
        r['reflectra']={'images':len(images),'audios':len(audios),'queries':len(scores),'pairs':sum(len(s['scores']) for s in scores),
            'six_candidate_alignment_valid':valid,'image_files_present':sum((ref/x['image']['path']).is_file() for x in images),
            'audio_files_present':sum((ref/x['audio']['path']).is_file() for x in audios),
            'labels':'LLM-graded relevance0..10; not human music-quality scores','use':'auxiliary ranking only; not a replacement for MeLBench',
            'metric_candidates':['graded nDCG@6','Spearman with tie-aware ranks','MRR with preregistered relevance threshold'],
            'sources':{str(ref/n/'metadata.jsonl'):digest(ref/n/'metadata.jsonl') for n in ('image_table','audio_table','image_audio_scores')}}
    except FileNotFoundError:r['reflectra']={'status':'missing'}
    return r

def training_index(config):
    """Read existing cached SHAs, no audio re-encoding or training Test access."""
    images=set();pixels=set();audio=set();ids=set();origins=set();sources={}
    p=absolute(config['text_run'])/'dataset_audit/dataset.json';d=read(p);sources[str(p)]=digest(p)
    for r in d['rows']:
        if r['split'] not in ('train','val'):raise ValueError('Unexpected training index split')
        images.add(r['image_sha256']);pixels.add(r['image_key']);ids.add(r['id'])
    p=absolute(config['audio_run'])/'caches/audio/manifest.json';d=read(p);sources[str(p)]=digest(p)
    audio.update(d['audio_sha256']);ids.update(d['ids'])
    for name in config['art2mus_cache_manifests']:
        p=absolute(name);d=read(p);sources[str(p)]=digest(p)
        for row in d['pairs']:
            if row['split'] not in ('train','val'):continue
            # Pair IDs are stable hashes defined by the existing Pair class.
            from projection.dataset import Pair
            pair=Pair(**row);e=d['entries'][d['refs'][pair.pair_id]['key']]
            (images if d['kind']=='image' else audio).add(e['source_sha256'])
            ids.update(str(row[k]) for k in ('image_id','audio_id'))
            if row.get('audio_source_id'):origins.add(row['audio_source_id'])
    return {'images':images,'pixels':pixels,'audio':audio,'ids':ids,'origins':origins,'sources':sources}

def cleaned_manifest(path,config,index):
    """User-supplied curation is mandatory. Never silently drop invalid rows."""
    from PIL import Image,ImageOps
    import hashlib
    import subprocess
    d=read(path)
    if d.get('schema')!='h1_melbench_v1' or d.get('source',{}).get('name')!='MeLBench':raise ValueError('Explicit cleaned MeLBench manifest required')
    source=d['source']
    for k in ('version','url','license','cleaning_protocol','cleaning_protocol_sha256'):
        if not source.get(k):raise ValueError('Dataset provenance/curation missing: '+k)
    if source['license'] in ('unknown','unconfirmed'):raise ValueError('Dataset usage conditions must be reviewed')
    protocol=Path(source['cleaning_protocol']).expanduser().resolve()
    if digest(protocol)!=source['cleaning_protocol_sha256']:raise ValueError('Cleaning protocol changed')
    root=Path(d['root']).expanduser().resolve();prepared=[];seen=set();seen_image=set();seen_audio=set()
    for row in d['records']:
        if row.get('indirect') is not True or not row.get('selection_reason'):raise ValueError('Unverified Indirect row')
        rid=row['id']
        if not isinstance(rid,str) or not rid or any(x in rid for x in ('/','\\','..')) or rid in seen:raise ValueError('Unsafe/duplicate sample ID')
        seen.add(rid)
        paths={}
        for name in ('image','audio'):
            f=(root/row[name+'_path']).resolve()
            if root not in f.parents or not f.is_file():raise ValueError('Missing/unsafe '+name)
            sha=digest(f)
            if sha!=row[name+'_sha256']:raise ValueError('Dataset SHA mismatch')
            paths[name+'_path']=str(f)
            if sha in index['images' if name=='image' else 'audio']:raise ValueError('Train/model-selection overlap: '+rid)
        if rid in index['ids'] or row.get('youtube_id') in index['origins']:raise ValueError('Training identity/source overlap')
        with Image.open(paths['image_path']) as im:
            rgb=ImageOps.exif_transpose(im).convert('RGB');pixels=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
        if pixels in index['pixels'] or pixels in seen_image:raise ValueError('Training or evaluation image content duplicate')
        seen_image.add(pixels)
        start=float(row['start_seconds']);end=float(row['end_seconds'])
        if not np.isfinite([start,end]).all() or start<0 or end<=start:raise ValueError('Invalid reference interval')
        info=subprocess.run(['ffprobe','-v','error','-show_entries','format=duration:stream=sample_rate,channels','-of','json',paths['audio_path']],capture_output=True,text=True,check=True)
        header=json.loads(info.stdout)
        if float(header['format']['duration'])+0.05<end:raise ValueError('Reference interval exceeds source audio')
        audio_key=(row['audio_sha256'],start,end)
        if audio_key in seen_audio:raise ValueError('Duplicate evaluation reference interval')
        seen_audio.add(audio_key)
        prepared.append({**row,**paths,'image_key':pixels,'reference_header':header})
    if not prepared:raise ValueError('No cleaned Indirect rows')
    return {'schema':d['schema'],'source':source,'records':prepared,'manifest_sha256':digest(path),
        'leakage':{'training_index_sources':index['sources'],'exact_byte_pixel_id_overlap':0,
        'scope':'MUSE and Art2Mus Train/Val cached SHAs/IDs; no pretrained-model corpus guarantee; approximate duplicates not certified'}}

def select(records,pilot_count,main_count,seed,exclude=True):
    """Round-robin observed genre/mood/category strata; no model scores."""
    rng=random.Random(seed);buckets=defaultdict(list)
    for r in sorted(records,key=lambda x:x['id']):
        buckets[tuple(str(r.get(k,'unknown')) for k in ('genre','mood','category'))].append(r)
    keys=sorted(buckets);rng.shuffle(keys)
    for b in buckets.values():rng.shuffle(b)
    ordered=[]
    while any(buckets.values()):
        for k in keys:
            if buckets[k]:ordered.append(buckets[k].pop())
    needed=pilot_count+main_count if exclude else max(pilot_count,main_count)
    if len(ordered)<needed:raise ValueError(f'Need {needed} valid independent images; got {len(ordered)}')
    return {'pilot':ordered[:pilot_count],'main':ordered[pilot_count:pilot_count+main_count] if exclude else ordered[:main_count]}

def museva_manifest(config,index):
    """New user policy: untouched Test625 is Main; existing Val10 is Pilot.

    Reference audio is NEVER encoded with MusicCoCa, used to form a teacher,
    or passed to any conditioning adapter. This function only hashes/headers.
    """
    import hashlib
    import soundfile as sf
    from PIL import Image
    root=absolute(config['dataset_root']);test=root/'test/metadata.jsonl';val=root/'valid/metadata.jsonl'
    rows=[json.loads(x) for x in test.read_text().splitlines() if x.strip()]
    if len(rows)!=625:raise ValueError('Expected published MUSE-VA Test625; no silent filtering')
    train_groups={s.split('__')[0] for s in index['ids'] if '__' in s}
    selected=[];seen_id=set();seen_im=set();seen_audio=set();seen_pixel=set()
    for i,r in enumerate(rows):
        rid=r['id'];group=rid.split('__')[0]
        if rid in seen_id or rid in index['ids'] or group in train_groups:raise ValueError('Test identity/group overlap')
        seen_id.add(rid);paths={};hashes={}
        for kind in ('image','audio'):
            p=(root/r[kind]['path']).resolve()
            if p.parent!=root/'test'/kind or p.stem!=rid or p.stat().st_size!=r[kind]['num_bytes']:raise ValueError('Test media ID/size/path mismatch')
            paths[kind+'_path']=str(p);hashes[kind+'_sha256']=digest(p)
        if hashes['image_sha256'] in index['images']|seen_im or hashes['audio_sha256'] in index['audio']|seen_audio:
            raise ValueError('Exact Test/train or Test duplicate media')
        seen_im.add(hashes['image_sha256']);seen_audio.add(hashes['audio_sha256'])
        with Image.open(paths['image_path']) as im:
            rgb=im.convert('RGB');pixel=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
        if pixel in index['pixels']|seen_pixel:raise ValueError('Test/train pixel duplicate')
        seen_pixel.add(pixel);info=sf.info(paths['audio_path'])
        selected.append({**r,**paths,**hashes,'group_id':group,'image_key':pixel,'split':'test',
                         'start_seconds':0.,'end_seconds':min(config['reference_seconds'],info.duration),
                         'reference_header':{'sample_rate':info.samplerate,'channels':info.channels,'seconds':info.duration}})
        if (i+1)%100==0:print('Static Test media',i+1,'/625',flush=True)
    pilot_plan=read(absolute(config['pilot_source'])/'config/plan.json')
    valid=[json.loads(x) for x in val.read_text().splitlines() if x.strip()];lookup={r['id']:r for r in valid};pilot=[]
    for row in pilot_plan['selected'][:config['pilot_count']]:
        r=lookup[row['id']];p=root/r['image']['path'];a=root/r['audio']['path'];info=sf.info(a)
        if digest(p)!=row['image_sha256']:raise ValueError('Existing Pilot image changed')
        pilot.append({**r,'split':'val','image_path':str(p),'audio_path':str(a),'image_sha256':row['image_sha256'],
            'audio_sha256':digest(a),'group_id':r['id'].split('__')[0],'image_key':row['image_key'],
            'start_seconds':0.,'end_seconds':min(config['reference_seconds'],info.duration)})
    if len(pilot)!=config['pilot_count'] or set(r['id'] for r in pilot)&seen_id:raise ValueError('Pilot/Main split mismatch')
    main=sorted(selected,key=lambda r:r['id'])
    return {'source':{'name':'MUSE-VA','url':'https://huggingface.co/datasets/jiahaomei/MUSE-VA','license':'cc-by-nc-4.0',
        'metadata':{str(test):digest(test),str(val):digest(val)},'version':'local published Test metadata SHA'},
        'sets':{'pilot':pilot,'main':main},'main_split':'test','main_count':625,'pilot_split':'val',
        'leakage':{'exact_id_group_byte_pixel_overlap':0,'training_index_sources':index['sources'],
            'limitations':'Exact IDs, groups, cached media SHA and pixels checked. Approximate duplicates/pretraining overlap unverified.'},
        'prohibition':'Test labels/audio are reference evaluation only; no conditioning input, teacher creation, fitting, prompt tuning or checkpoint selection.'}
