#!/usr/bin/env python3
"""Saved Validation Pilot review and named listening copies; no neural inference."""
import argparse
from collections import Counter
import html
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import soundfile as sf
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.h1.common import read, digest, atomic, identity, verify_files, METHODS
from evaluation.h1.metrics.pipeline import verify_complete
from evaluation.h1.metrics.common_input import conditioning
from evaluation.h1.metrics.reports import load_arrays


def build(generation, evaluation, output):
    plan = read(generation / 'plan.json')
    summary = read(generation / 'summary.json')
    complete = read(evaluation / 'complete.json')
    verify_files(generation, summary['files'])
    verify_complete(evaluation, complete)
    if plan['mode'] != 'pilot' or complete['mode'] != 'pilot_seven' or len(plan['selected']) != 10:
        raise ValueError('Validation common7 Pilot only')
    if any(r['split'] != 'val' for r in plan['selected']):
        raise ValueError('Do not review Test')
    if set(plan['methods']) != set(METHODS) or summary['clip_count'] != 70:
        raise ValueError('Complete seven methods required')
    result = read(evaluation / 'aggregate/analysis_001/metrics.json')
    if result['counts'] != {'references': 10, 'generated': 70, 'valid': 80, 'failed': 0,
                            'meaning': 'Complete registered feature sets only; failures abort, never zero-imputed'}:
        raise ValueError('Unexpected evaluation counts')
    protected = {str(generation / name): sha for name, sha in summary['files'].items()}
    protected |= {str(evaluation / name): sha for name, sha in complete['files'].items()}
    protected[str(generation / 'summary.json')] = digest(generation / 'summary.json')
    protected[str(evaluation / 'complete.json')] = digest(evaluation / 'complete.json')
    feature_count = 0
    for path in sorted((evaluation / 'features').glob('*.json')):
        records = read(path)['records']
        if len(records) != 80:
            raise ValueError('Incomplete saved features')
        for record in records:
            load_arrays(record['feature_cache'])  # SHA, fingerprint and finiteness
            protected[record['feature_cache']['arrays']] = record['feature_cache']['sha256']
            feature_count += 1
    if feature_count != 400:
        raise ValueError('Five backends x 80 audio required')
    target = output / 'listening'
    target.mkdir(exist_ok=False)
    assets = target / 'assets'
    assets.mkdir()
    private = read(generation / 'metrics/analysis_001_private_key.json')
    gain = private['gain']
    by_copy = {(v['source_image_id'], v['method']): v for v in private['clips'].values()}
    metric_rows = {(v['image_id'], v['method']): v for v in result['per_sample']}
    images, technical, vlm = [], [], []
    for index, row in enumerate(plan['selected'], 1):
        iid = f'I{index:02d}'
        # Copy original images without changing their pixel content.
        image_name = iid + Path(row['image_path']).suffix
        if digest(row['image_path']) != row['image_sha256']:
            raise ValueError('Pilot image changed')
        shutil.copyfile(row['image_path'], assets / image_name)
        cards = []
        protected[row['image_path']] = row['image_sha256']
        protected[row['audio_path']] = row['audio_sha256']
        for method in ('Reference',) + METHODS:
            if method == 'Reference':
                if digest(row['audio_path']) != row['audio_sha256']:
                    raise ValueError('Reference source changed')
                with sf.SoundFile(row['audio_path']) as stream:
                    rate = stream.samplerate
                    wave = stream.read(rate * 20, dtype='float32', always_2d=True)
                if len(wave) != rate * 20:
                    raise ValueError('Short Reference')
                audio_name = iid + '_Reference.wav'
                expected = wave * np.float32(gain)
                with (assets / audio_name).open('xb') as f:
                    sf.write(f, expected, rate, format='WAV', subtype='FLOAT')
                detail = None
            else:
                stem = row['id'] + '_' + method + '_seed0'
                clip = read(generation / 'audio' / (stem + '.json'))
                conditioning(clip, 500)
                if clip['registration'] != plan['signature'] or clip['generation_seed'] != 0 or clip['parameter_seed'] != 42:
                    raise ValueError('Generation contract mismatch')
                codes = np.load(generation / 'rvq' / (stem + '__rvq12.npy'), allow_pickle=False)
                style = np.load(generation / 'embeddings' / (stem + '__style.npy'), allow_pickle=False)
                if not np.array_equal(codes, clip['rvq12']) or np.any((codes < 0) | (codes > 1023)):
                    raise ValueError('RVQ saved tokens mismatch/range')
                if style.shape != (768,) or not np.isfinite(style).all() or not np.linalg.norm(style):
                    raise ValueError('Invalid saved style')
                wave, rate = sf.read(generation / clip['wav'], dtype='float32', always_2d=True)
                if rate != 48000 or wave.shape != (960000, 2):
                    raise ValueError('Generated duration/format mismatch')
                expected = wave * np.float32(gain)
                audio_name = iid + '_' + method + '.wav'
                source_copy = generation / 'listening/analysis_001/blind' / by_copy[row['id'], method]['file']
                if digest(source_copy) != by_copy[row['id'], method]['sha256']:
                    raise ValueError('Listening source changed')
                shutil.copyfile(source_copy, assets / audio_name)
                detail = None
                if method.startswith('V'):
                    text = read(generation / 'conditions' / method / (row['id'] + '.json'))
                    con = clip['space_contract']
                    raw = np.asarray(con['raw_text'], np.float32)
                    mapped = np.asarray(con['mapped_unit'], np.float32)
                    n = len(text['tags'])
                    if not 3 <= n <= 5 or len(set(text['tags'])) != n or text['texts'] != text['tags'] or con['texts'] != text['tags']:
                        raise ValueError('VLM tags/text path mismatch')
                    if raw.shape != (n, 768) or mapped.shape != (n, 768) or not np.isfinite(raw).all() or not np.isfinite(mapped).all():
                        raise ValueError('Invalid saved MusicCoCa/Mapper outputs')
                    if con['mapper_seed'] != 0 or con['mapper_input_count'] != n or not np.allclose(np.linalg.norm(mapped, axis=1), 1, atol=2e-6):
                        raise ValueError('Per-tag Mapper Unit contract mismatch')
                    if not np.array_equal(style, mapped.mean(axis=0, dtype=np.float32)):
                        raise ValueError('Style is not the unnormalized per-tag Unit mean')
                    detail = {'image': iid, 'image_id': row['id'], 'method': method, 'tags': text['tags'],
                              'raw': text['raw'], 'model_version': text['response']['model_version'],
                              'attempts': text['attempts'], 'style_norm': float(np.linalg.norm(style)),
                              'raw_text_shape': list(raw.shape), 'mapped_unit_shape': list(mapped.shape),
                              'rvq6': codes[:6].tolist()}
                    vlm.append(detail)
                technical.append({'image': iid, 'method': method, 'peak': float(np.max(abs(wave))),
                                  'rms': float(np.sqrt(np.mean(wave.astype(float) ** 2))),
                                  'overrange_fraction': float(np.mean(abs(wave) > 1)),
                                  'nonfinite': int((~np.isfinite(wave)).sum()),
                                  'silent': bool(np.sqrt(np.mean(wave.astype(float) ** 2)) < 1e-6),
                                  'unique_wav_sha': clip['wav_sha256'], 'rvq6': codes[:6].tolist()})
            decoded, decoded_rate = sf.read(assets / audio_name, dtype='float32', always_2d=True)
            if decoded_rate != rate or not np.array_equal(decoded, expected) or not np.isfinite(decoded).all() or np.max(abs(decoded)) > .950001:
                raise ValueError('Shared-gain listening copy mismatch/range')
            metrics = metric_rows[row['id'], method]
            instrument = metrics['tag_details']['instrument_strict']
            voice = instrument['scores'][instrument['classes'].index('voice')]
            cards.append({'method': method, 'label': 'MUSE-VA Reference' if method == 'Reference' else plan['models']['methods'][method]['label'],
                          'audio': 'assets/' + audio_name, 'tags': detail['tags'] if detail else None,
                          'source_peak': float(np.max(abs(wave))), 'listening_peak': float(np.max(abs(decoded))),
                          'source_rms': float(np.sqrt(np.mean(wave.astype(float) ** 2))), 'voice_proxy': voice,
                          'predicted_va': [metrics['valence'], metrics['arousal']]})
        images.append({'id': iid, 'source_id': row['id'], 'image': 'assets/' + image_name, 'genre': row['genre'],
                       'emotion': row['emotion'], 'target_va': [row['valence'], row['arousal']],
                       'reference_tags': row['music_tags'], 'reference_caption': row['music_caption'], 'clips': cards})
    primary = {}
    for method in METHODS:
        r = result['clap_retrieval'][method]
        primary[method] = {'fad_vggish': result['fad']['vggish']['methods'][method]['value'],
                           'fad_clap_music': result['fad']['clap_music']['methods'][method]['value'],
                           **{k: result['statistics'][k]['methods'][method] for k in ('target_va_distance', 'reference_va_distance',
                              'clap_audio_reference_cosine', 'clap_audio_text_music_tags', 'clap_audio_text_music_caption',
                              'clap_paired_minus_negative', 'clap_paired_minus_shuffled')},
                           'clap_shuffle_mean': float(np.mean(r['shuffled_cosine'])), 'retrieval': r,
                           'va': result['va_correlations'][method]}
    def finite_numbers(x):
        if isinstance(x, dict): return all(finite_numbers(v) for v in x.values())
        if isinstance(x, list): return all(finite_numbers(v) for v in x)
        return np.isfinite(x) if isinstance(x, (int, float)) else True
    if not finite_numbers(primary):
        raise ValueError('Nonfinite primary metric')
    stat = {}
    for method in METHODS:
        records = [r for r in technical if r['method'] == method]
        stat[method] = {'clips': len(records), 'peak_min': min(r['peak'] for r in records),
                        'peak_max': max(r['peak'] for r in records), 'rms_min': min(r['rms'] for r in records),
                        'rms_max': max(r['rms'] for r in records), 'overrange_clips': sum(r['overrange_fraction'] > 0 for r in records),
                        'nonfinite_samples': sum(r['nonfinite'] for r in records), 'silent_clips': sum(r['silent'] for r in records),
                        'unique_rvq6': len({tuple(r['rvq6']) for r in records}), 'unique_wav_sha': len({r['unique_wav_sha'] for r in records})}
    data = {'status': 'technical_review_complete_listening_pending', 'generation_registration': plan['signature'],
            'split': 'val', 'images': images, 'primary': primary, 'technical': technical, 'technical_by_method': stat,
            'vlm': vlm, 'listening_gain': gain, 'evaluation_gain': result['aggregation_config']['preprocessing']['gain'],
            'feature_records_verified': feature_count, 'saved_feature_models': 5,
            'vlm_tag_counts': {m: dict(Counter(len(v['tags']) for v in vlm if v['method'] == m)) for m in ('V1','V2','V3')},
            'source_files': protected, 'human_listening_performed_by_assistant': False,
            'perceptual_quality': 'not_assessed; listening page for personal review, no formal subjective scores',
            'real_inference': False, 'new_generation': False, 'test_access': False, 'freeze_executed': False}
    atomic(output / 'review.json', data)
    make_page(target, data)
    for path, sha in protected.items():
        if digest(path) != sha:
            raise ValueError('Original artifact changed during review')
    atomic(output / 'complete.json', {'status': data['status'], 'protected_files_verified': len(protected),
                                     'review_script_sha256': digest(__file__),
                                     'files': {str(p.relative_to(output)): digest(p) for p in output.rglob('*')
                                               if p.is_file() and p.name != 'complete.json' and p.suffix != '.log'}})
    print(json.dumps({'output': str(output), 'sources_verified': len(protected), 'audio': 80, 'feature_records': feature_count,
                      'listening_gain': gain, 'overrange_original_clips': sum(r['overrange_fraction'] > 0 for r in technical),
                      'listening': 'human_review_pending'}, indent=2))


def make_page(target, data):
    priority = {'I02': '合唱を指示したGeminiと他方式の比較', 'I05': 'Qwenのsoaring vocalsとDirectの声に似た音を確認',
                'I06': '最大PeakのD2とGemmaのorchestral解釈を確認', 'I09': 'Geminiのvoice代理ScoreがVLM内で最大',
                'I10': 'VLM内最大PeakのGeminiとディスコ／Chiptuneの質感を確認'}
    esc = lambda value: html.escape(str(value), quote=True)
    sections = []
    for im in data['images']:
        cards = []
        for c in im['clips']:
            tags = ', '.join(c['tags']) if c['tags'] else ('共通参照音楽' if c['method'] == 'Reference' else '画像Embeddingから直接条件生成')
            cards.append(f'''<article><h3>{esc(c['method'])} {esc(c['label'])}</h3><p class="tags">{esc(tags)}</p>
<audio controls preload="none" data-image="{im['id']}" src="{esc(c['audio'])}"></audio>
<button class="compare" type="button">同じ位置から比較</button><p class="technical">元Peak {c['source_peak']:.3f} → 再生Peak {c['listening_peak']:.3f} ／ 元RMS {c['source_rms']:.3f}<br>
DEAM VA {c['predicted_va'][0]:.2f}, {c['predicted_va'][1]:.2f} ／ voice代理Score {c['voice_proxy']:.3f}</p></article>''')
        focus = '<p class="focus">確認優先: ' + esc(priority[im['id']]) + '</p>' if im['id'] in priority else ''
        sections.append(f'''<section id="{im['id']}" data-priority="{str(im['id'] in priority).lower()}"><h2>{im['id']} {esc(im['genre'])} ／ {esc(im['emotion'])}</h2>
<div class="image-row"><img loading="lazy" src="{esc(im['image'])}" alt="{im['id']} の入力画像"><div><p>MUSE-VA目標VA: {esc(im['target_va'])}</p>{focus}
<details><summary>参照Music Tags・Caption</summary><p>{esc(im['reference_tags'])}</p><p>{esc(im['reference_caption'])}</p></details>
<details><summary>元画像ID</summary><p>{esc(im['source_id'])}</p></details></div></div><div class="grid">{''.join(cards)}</div></section>''')
    title = 'H1 共通7方式 Validation Pilot 画像とタグから音楽を比較'
    body = f'''<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
<link rel="stylesheet" href="style.css"><main><header><h1>{title}</h1><p>10画像 × Referenceと7方式。全音源20秒。正式な主観評価ではなく、ノイズ・不自然な声・音量・画像解釈を自分で確認するページです。</p>
<p>全80本に同じ再生Gain <strong>{data['listening_gain']:.9f}</strong>を使用。音源ごとの正規化なし。元FLOATには±1超過がありますが、この再生コピーのPeakは0.95以下です。評価用Gain {data['evaluation_gain']}とは別です。</p>
<p>voiceは保存済み分類器の連続Scoreで、声・ノイズの確定判定ではありません。自然さやノイズの有無は実際に聴いて確認してください。</p></header>
<div class="toolbar"><label>全体音量 <input id="volume" type="range" min="0" max="100" value="50"><output id="volume-label">50%</output></label>
<button id="stop" type="button">全て停止</button><button id="reset" type="button">再生位置を0秒へ</button>
<label><input id="priority" type="checkbox">確認優先の5画像だけ表示</label><nav>{' '.join('<a href="#'+im['id']+'">'+im['id']+'</a>' for im in data['images'])}</nav></div>
{''.join(sections)}<footer><p>試聴メモの観点: 音割れ／突発ノイズ、声に似た不自然な質感、音楽としての連続性、画像とタグの雰囲気。個別音量を揃え直さず、方式間の音量差も確認してください。</p></footer></main><script src="app.js"></script></html>'''
    (target / 'index.html').write_text(body, encoding='utf-8')
    (target / 'style.css').write_text('''body{margin:0;background:#f5f4ef;color:#172c34;font:16px/1.65 system-ui,sans-serif}main{max-width:1560px;margin:auto;padding:24px}h1{font-size:1.9rem}h2{font-size:1.4rem}h3{font-size:1.05rem}.toolbar{position:sticky;top:0;background:#e5eeeef5;z-index:2;padding:12px;border:1px solid #b7cbcd;display:flex;flex-wrap:wrap;align-items:center;gap:12px}nav{width:100%;display:flex;flex-wrap:wrap;gap:14px}a{color:#155d72}section{margin:36px 0;padding-top:16px;border-top:2px solid #9cb0b4;scroll-margin-top:150px}.image-row{display:flex;gap:24px;align-items:flex-start;margin-bottom:20px}.image-row img{width:280px;max-width:40%;border-radius:8px}.image-row>div{flex:1;min-width:0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:14px}article{padding:16px;background:white;border:1px solid #ccd4d3;border-radius:8px}.tags{min-height:5em}audio{width:100%}.technical{font-size:.85rem;color:#435960}.focus{padding:10px;background:#f6e6be}button{padding:7px 12px;border:1px solid #8aabab;border-radius:5px;background:#fff;cursor:pointer}.compare{margin-top:8px}details{overflow-wrap:anywhere}[hidden]{display:none!important}@media(max-width:650px){main{padding:12px}.image-row{display:block}.image-row img{max-width:100%;width:280px}.toolbar{position:static}}''', encoding='utf-8')
    (target / 'app.js').write_text('''"use strict";
const players = Array.from(document.querySelectorAll("audio"));
const slider = document.getElementById("volume");
const label = document.getElementById("volume-label");
let lastImage = null, lastTime = 0;
function setVolume(v) { for (const p of players) { if (Math.abs(p.volume-v)>0.0001) p.volume=v; } slider.value=Math.round(v*100); label.value=slider.value+"%"; }
setVolume(0.5);
slider.addEventListener("input",()=>setVolume(Number(slider.value)/100));
for (const p of players) {
  p.addEventListener("play",()=>{ for (const other of players) { if (other!==p) other.pause(); } lastImage=p.dataset.image; lastTime=p.currentTime; });
  p.addEventListener("timeupdate",()=>{ if (!p.paused) { lastImage=p.dataset.image; lastTime=p.currentTime; } });
  p.addEventListener("volumechange",()=>setVolume(p.volume));
  p.closest("article").querySelector(".compare").addEventListener("click",()=>{
    const t=lastImage===p.dataset.image?lastTime:0;
    for (const other of players) other.pause();
    function start() { p.currentTime=Math.min(t,Math.max(0,p.duration-0.05)); p.play().catch(()=>{}); }
    if (p.readyState>=1) start(); else { p.addEventListener("loadedmetadata",start,{once:true}); p.load(); }
  });
}
document.getElementById("stop").addEventListener("click",()=>{ for (const p of players) p.pause(); });
document.getElementById("reset").addEventListener("click",()=>{ for (const p of players) { p.pause(); if (p.readyState>=1) p.currentTime=0; } lastTime=0; });
document.getElementById("priority").addEventListener("change",e=>{ for (const section of document.querySelectorAll("section")) { section.hidden=e.target.checked&&section.dataset.priority!=="true"; if(section.hidden) for(const p of section.querySelectorAll("audio")) p.pause(); } });
''', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generation', type=Path, default=ROOT / 'outputs/evaluation/h1_multimodal_01/pilot')
    parser.add_argument('--evaluation', type=Path, default=ROOT / 'outputs/evaluation/h1_audio_metrics_02/pilot_seven')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    build(args.generation.resolve(), args.evaluation.resolve(), args.output.resolve())
