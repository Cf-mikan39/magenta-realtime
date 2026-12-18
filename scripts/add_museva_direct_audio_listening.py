#!/usr/bin/env python3
"""Add the two completed MUSE-VA Audio models to the existing named demo.

No inference. Originals and sealed experiments are read-only. All displayed
audio receives the same scalar in separate FLOAT playback copies.
"""
import argparse
from datetime import datetime, timezone
from html import escape
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import uuid

import numpy as np
import soundfile as sf

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from projection.direct_text_data import read,save,digest
from scripts.museva_direct_text_phase2_pilot import verify_complete_run
from scripts.add_museva_reference_audio import atomic_text


def verify_generation(root):
    summary=read(root/'summary.json');plan=read(root/'config/plan.json')
    if summary['status']!='complete' or summary['signature']!=plan['signature'] or plan['mode']!='main':
        raise ValueError('Complete main Audio generation is required')
    for name,sha in summary['files'].items():
        path=(root/name).resolve()
        if root not in path.parents or digest(path)!=sha:raise ValueError('Audio Run checksum/path mismatch: '+name)
    if digest(summary['report'])!=summary['report_sha256']:raise ValueError('Audio report checksum mismatch')
    clips=[read(f) for f in sorted((root/'audio').glob('*.json'))]
    if len(clips)!=60 or summary['clip_count']!=60:raise ValueError('Expected sixty completed Audio clips')
    return plan,clips


def extend(text_root,audio_root,page):
    text_plan,text_clips,text_key=verify_complete_run(text_root)
    audio_plan,audio_clips=verify_generation(audio_root)
    if page!=text_root/'listening_named':raise ValueError('Only the separate named demo may be updated')
    original_manifest=read(page/'manifest.json')
    if (original_manifest['source_signature']!=text_plan['signature'] or
        original_manifest['source_package_id']!=text_key['package_id'] or
        digest(page/'index.html')!=original_manifest['index_sha256']):raise ValueError('Named page identity/checksum mismatch')
    for name,sha in original_manifest['assets'].items():
        path=(page/name).resolve()
        if page not in path.parents or digest(path)!=sha:raise ValueError('Named asset changed: '+name)
    if original_manifest.get('direct_audio_extension'):
        if original_manifest['direct_audio_extension']['source_signature']!=audio_plan['signature']:
            raise ValueError('A different Audio Run is already added')
        print('Already present and verified:',page/'index.html');return
    if {r['id'] for r in text_plan['selected']}!={r['id'] for r in audio_plan['selected']}:
        raise ValueError('Audio and Text must use exactly the same ten Validation images')
    if (audio_plan['frames']!=text_plan['frames'] or audio_plan['generation']!=text_plan['config']['generation'] or
        audio_plan['mrt2_seed']!=text_plan['config']['generation_seed']):raise ValueError('Audio/Text generation conditions differ')
    if original_manifest.get('reference_audio_count')!=10:raise ValueError('The existing ten reference recordings are required')
    lookup={(c['image_id'],c['method']):c for c in audio_clips}
    text_lookup={(c['image_id'],c['method']):c for c in text_clips}
    if len(lookup)!=60 or len(text_lookup)!=60:raise ValueError('Duplicate clip identities')
    refs={r['image_id']:r for r in original_manifest['reference_audio']}
    gain_info=read(audio_root/'evaluation/playback_gain.json');gain=float(gain_info['gain'])
    if not 0<gain<=1 or gain_info['per_clip_normalization'] is not False:raise ValueError('Invalid common playback gain')
    html=(page/'index.html').read_text(encoding='utf-8');jobs=[];cards={}
    for image_id,sample_id in text_key['images'].items():
        if refs[image_id]['sample_id']!=sample_id:raise ValueError('Reference recording ID mismatch')
        for method in text_plan['methods']:
            old=f'audio/{image_id}_{method}.wav';clip=text_lookup[(sample_id,method)]
            if original_manifest['assets'][old]!=clip['files'][clip['wav']]:raise ValueError('Named Text clip differs from original')
            relative=f'comparison_audio/{image_id}_text_{method}.wav'
            if html.count('src="'+old+'"')!=1:raise ValueError('Unexpected Text audio HTML')
            html=html.replace('src="'+old+'"','src="'+relative+'"')
            jobs.append({'file':relative,'source':str(page/old),'source_sha256':original_manifest['assets'][old],
                         'sample_id':sample_id,'family':'text','method':method})
        ref=refs[image_id];relative=f'comparison_audio/{image_id}_museva_reference.wav'
        if html.count('src="'+ref['file']+'"')!=1:raise ValueError('Unexpected reference audio HTML')
        html=html.replace('src="'+ref['file']+'"','src="'+relative+'"')
        jobs.append({'file':relative,'source':str(page/ref['file']),'source_sha256':ref['source_sha256'],
                     'sample_id':sample_id,'family':'reference','method':'museva_original'})
        cards[image_id]=[]
        for kind,label in (('clip','CLIP Direct-Audio'),('imagebind','ImageBind Direct-Audio')):
            clip=lookup[(sample_id,kind)];checkpoint=audio_plan['checkpoints'][kind]
            if clip['space']!='musiccoca_audio' or clip['normalization']!='raw' or clip['mapper'] is not False:
                raise ValueError('Raw Audio only')
            if clip['checkpoint']['sha256']!=checkpoint['sha256']:raise ValueError('Projection checkpoint mismatch')
            relative=f'comparison_audio/{image_id}_audio_{kind}.wav';pid=f'{image_id}_direct_audio_{kind}'
            jobs.append({'file':relative,'source':str(audio_root/clip['wav']),'source_sha256':clip['files'][clip['wav']],
                         'sample_id':sample_id,'family':'audio','method':kind,'checkpoint':checkpoint})
            route=('CLIP ViT-B/32' if kind=='clip' else 'ImageBind Huge')+' → MUSE-VA Audio Projection → Raw Audio → RVQ（Mapperなし）'
            cards[image_id].append('\n'.join([
                f'<article data-method="direct_audio_{kind}"><h3>{label}</h3>',
                '<p class="route">'+escape(route)+'</p>',
                f'<div class="info">MUSE-VA学習 ／ Best Epoch {checkpoint["epoch"]} ／ MRT2 Small・20秒</div>',
                f'<audio id="{pid}" controls preload="none" src="{relative}"></audio>',
                f'<button data-restart="{pid}" aria-label="{image_id} {label}を先頭から再生">先頭から再生</button></article>']))
    for image_id,items in cards.items():
        anchor=f'<section id="{image_id}">';start=html.index(anchor);end=html.index('</section>',start)
        closing=html.index('</div><details>',start)
        if closing>=end:raise ValueError('Missing method grid')
        html=html[:closing]+'\n'+'\n'.join(items)+'\n'+html[closing:]
    html=html.replace('同じ画像の6方式を並べています。','同じ画像のText 6方式と今回のDirect-Audio 2方式を並べています。')
    html=html.replace('生成60音声（各20秒）','生成80音声（各20秒）')
    html=html.replace('<h3>CLIP Projection</h3>','<h3>CLIP Direct-Text</h3>').replace('<h3>ImageBind Projection</h3>','<h3>ImageBind Direct-Text</h3>')
    old_note='生成音声とMUSE-VAの元音源を、音量変換・切り出しをせずに再生します。評価スコアの入力は不要です。'
    if old_note not in html:raise ValueError('Unexpected named page header')
    html=html.replace(old_note,
        f'全80生成音声と参考10音源は、同じ減衰率 {gain:.6f} を適用した再生用コピーです。音源別の音量正規化は行っていません。元ファイルは保持しています。評価スコアの入力は不要です。')
    html=html.replace('</header>', '<p>TextはText Encoder→Mapper Unit→RVQ、Direct-Audioは音声教師に学習したRaw Audio→RVQです。元音源（参考）はMRT2による生成ではありません。</p></header>',1)
    html=html.replace('</style>','article[data-method^=direct_audio_]{border-top-color:#b06b32}\n</style>',1)
    if html.count('<audio ')!=90:raise ValueError('Expected ninety audio players')
    target=page/'comparison_audio'
    if target.exists():raise FileExistsError('Unrecorded comparison assets exist; preserve them and inspect before retry')
    tag=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:6]
    staging=Path(tempfile.mkdtemp(prefix='named_audio_'+tag+'_',dir=text_root))
    assets={};provenance=[]
    try:
        for job in jobs:
            source=Path(job['source'])
            if digest(source)!=job['source_sha256']:raise ValueError('Source WAV changed')
            samples,rate=sf.read(source,dtype='float32',always_2d=True)
            if not np.isfinite(samples).all() or samples.shape[1]!=2:raise ValueError('Invalid source waveform')
            scaled=samples*np.float32(gain)
            if np.max(abs(scaled))>.950001:raise ValueError('Common gain does not prevent clipping')
            staged=staging/Path(job['file']).name
            with staged.open('xb') as f:sf.write(f,scaled,rate,format='WAV',subtype='FLOAT')
            decoded,rr=sf.read(staged,dtype='float32',always_2d=True)
            if rr!=rate or not np.array_equal(scaled,decoded):raise ValueError('Playback copy mismatch')
            assets[job['file']]=digest(staged)
            provenance.append({**job,'sample_rate':rate,'samples':len(samples),'gain':gain,'sha256':assets[job['file']]})
        if digest(page/'index.html')!=original_manifest['index_sha256']:raise ValueError('Named page changed during preparation')
        backup=text_root/'listening_named_history'/tag;backup.mkdir(parents=True,exist_ok=False)
        shutil.copyfile(page/'index.html',backup/'index.html');shutil.copyfile(page/'manifest.json',backup/'manifest.json')
        os.rename(staging,target)
        updated={**original_manifest,'assets':{**original_manifest['assets'],**assets},
            'updated':datetime.now(timezone.utc).isoformat(),'previous_view_backup':str(backup),
            'audio_count':90,'generated_audio_count':80,'sample_processing':'same scalar gain on all 90 FLOAT playback copies; original assets unchanged',
            'method_labels':{**original_manifest['method_labels'],'direct_audio_clip':['CLIP Direct-Audio','MUSE-VA Raw Audio Projection'],
                'direct_audio_imagebind':['ImageBind Direct-Audio','MUSE-VA Raw Audio Projection']},
            'direct_audio_extension':{'source_run':str(audio_root),'source_signature':audio_plan['signature'],
                'added_audio_count':20,'common_gain':gain,'gain_basis':gain_info,'playback_files':provenance,'model_inference':False}}
        atomic_text(page/'index.html',html)
        updated['index_sha256']=digest(page/'index.html')
        atomic_text(page/'manifest.json',json.dumps(updated,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    except BaseException:
        # Partial files remain available for diagnosis; never claim completion.
        print('Update failed; preserve staging/assets and inspect:',staging,file=sys.stderr)
        raise
    print('Updated:',page/'index.html');print('Previous page preserved:',backup)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--text-run',default='outputs/generation/museva_direct_text_phase2_01')
    p.add_argument('--audio-run',default='outputs/generation/museva_direct_audio_pilot_01')
    args=p.parse_args();text=(ROOT/args.text_run).resolve();audio=(ROOT/args.audio_run).resolve()
    extend(text,audio,text/'listening_named')


if __name__=='__main__':main()
