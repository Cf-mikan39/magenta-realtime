"""Separate, explicit Audio generation and new Audio/Text listening copies.

Saved predictions are tied to Best-checkpoint SHAs by the completed numerical
run. No training, Text Mapper or embedding normalization occurs here.
"""
import html
import json
from pathlib import Path
import random
import shutil
import time

import numpy as np

from .direct_text_data import read, save, digest, identity, array
from .museva_audio_data import SPACE, POLICY
from .pilot_runtime import generate_independent, audio_diagnostics, now

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("oracle", "mean_audio", "clip", "imagebind", "old_clip", "old_imagebind")
LABELS = {"oracle":"Audio Oracle (対応音源のEmbeddingから生成)", "mean_audio":"Mean Audio",
          "clip":"MUSE-VA CLIP Direct-Audio", "imagebind":"MUSE-VA ImageBind Direct-Audio",
          "old_clip":"Art2Mus CLIP Direct-Audio", "old_imagebind":"Art2Mus ImageBind Direct-Audio"}
TEXT_LABELS = {"oracle":"Text Oracle", "mean_text":"Mean Text", "clip":"CLIP Direct-Text",
               "imagebind":"ImageBind Direct-Text", "clip_prototype":"CLIP Text Prototype",
               "imagebind_prototype":"ImageBind Text Prototype"}


def absolute(p):
    return (ROOT / Path(p).expanduser()).resolve()


def checked_array(folder, item):
    path = folder / item["array"]
    if digest(path) != item["array_sha256"]:
        raise ValueError("Saved evaluation array changed")
    return np.load(path, allow_pickle=False)


def generate_audio_clips(root, plan, raw, tokens, music, mrt, reserved_tokens):
    """Dependency injection lets tests exercise the actual API with no NN."""
    import soundfile as sf
    manifests = []
    for i, row in enumerate(plan["selected"]):
        for method in plan["methods"]:
            stem = row["id"] + "_" + method + "_seed0"
            r = np.asarray(raw[method][i]); codes = np.asarray(tokens[method][i])
            if r.shape != (768,) or r.dtype != np.float32 or not np.isfinite(r).all():
                raise ValueError("Expected finite float32 Raw Audio768")
            if codes.shape != (12,) or codes.dtype.kind not in 'iu' or (codes<0).any() or (codes>1023).any():
                raise ValueError("Expected RVQ12")
            started = time.perf_counter()
            if not np.array_equal(music.tokenize(r), codes) or not np.array_equal(mrt.tokenize_style(r), codes):
                raise ValueError("Raw Audio RVQ differs from completed numerical evaluation")
            condition_seconds = time.perf_counter() - started
            started = time.perf_counter()
            wave, actual = generate_independent(mrt, r, codes, plan["frames"], reserved_tokens)
            seconds = time.perf_counter() - started
            samples = np.asarray(wave.samples)
            stats = audio_diagnostics(samples, wave.sample_rate, plan["frames"])
            stats["abs_ge_1_samples"] = int(np.count_nonzero(abs(samples) >= 1))
            stats["abs_gt_1_samples"] = int(np.count_nonzero(abs(samples) > 1))
            stats["fraction_abs_gt_1"] = float(np.mean(abs(samples)>1))
            save(root/"logs"/(stem+"_diagnostics.json"), stats)
            if stats["nonfinite_samples"]:
                raise ValueError("Nonfinite audio; no automatic retry or replacement")
            names = {"raw": "embeddings/"+stem+"__audio_raw.npy", "tokens": "rvq/"+stem+"__rvq12.npy",
                     "wav": "audio/"+stem+".wav"}
            array(root/names["raw"], r); array(root/names["tokens"], codes.astype(np.int32))
            with (root/names["wav"]).open("xb") as f:
                sf.write(f, samples, 48000, format="WAV", subtype="FLOAT")
            reread, rate = sf.read(root/names["wav"], dtype="float32", always_2d=True)
            if rate != 48000 or not np.array_equal(reread, samples):
                raise ValueError("FLOAT WAV roundtrip mismatch")
            m = {"status":"complete", "signature":plan["signature"], "image_id":row["id"], "split":"val",
                 "method":method, "space":SPACE, "normalization":"raw", "mapper":False, "teacher_policy":POLICY,
                 "source_audio_sha256":row["audio_key"], "checkpoint":plan["checkpoints"].get(method),
                 "prediction_source":"sealed Best-checkpoint evaluation; no training or encoder inference in generation",
                 "raw_norm":float(np.linalg.norm(r.astype(np.float64))), "rvq12":codes.tolist(), "rvq6":codes[:6].tolist(),
                 "actual_conditioning":actual, "state_reset":True, "frames":plan["frames"],
                 "generation_seed":0, "parameter_seed":42, "generation_parameters":plan["generation"],
                 "model_sources":plan["model_sources"], "audio":stats, "wav":names["wav"], "wav_subtype":"FLOAT", "gain":1,
                 "condition_seconds":condition_seconds, "generation_seconds":seconds,
                 "timing_scope":"two RVQ verification calls; generation includes API RVQ and block observation; excludes initialization and image/MLP",
                 "finished":now(), "files":{name:digest(root/name) for name in names.values()}}
            save(root/"audio"/(stem+".json"), m)
            manifests.append(m)
            print("AUDIO",len(manifests),"/",len(plan["selected"])*len(plan["methods"]),stem,flush=True)
    return manifests


def package_comparison(root, selected, clips, seed):
    """One common gain across ALL Audio and Text clips, originals read-only.

    Blind is self-contained; its private method key is outside listening/.
    Serve only listening/blind/ when sharing with independent raters.
    """
    from PIL import Image
    import soundfile as sf
    public = root/"listening"
    if public.exists():raise FileExistsError("Existing comparison package is preserved")
    peaks=[]
    for c in clips:
        if digest(c["source"]) != c["sha256"]:raise ValueError("Source WAV changed")
        a,rate=sf.read(c["source"],dtype="float32",always_2d=True)
        if rate!=48000 or a.shape[1]!=2 or not np.isfinite(a).all():raise ValueError("Invalid comparison WAV")
        peaks.append(float(np.max(abs(a))))
    gain=min(1., .95/max(peaks)) if max(peaks)>0 else 1.
    public.mkdir();(public/"named/assets").mkdir(parents=True);(public/"blind/assets").mkdir(parents=True)
    policy={"gain":gain,"maximum_original_peak":max(peaks),"rule":"min(1,0.95/max peak across all paired Audio+Text clips); same float32 scalar everywhere",
            "original_wavs":"unchanged FLOAT", "per_clip_normalization":False}
    rng=random.Random(seed)
    package_id=identity({"clips":[(c['image_id'],c['label'],c['sha256']) for c in clips],"seed":seed,"gain":policy})
    view={"package_id":package_id,"images":[]}
    key={"package_id":package_id,"clips":{},"images":{},"gain_policy":policy}
    sections=[];ordered=list(selected);rng.shuffle(ordered)
    for i,row in enumerate(ordered,1):
        neutral=f"I{i:02d}";key["images"][neutral]=row["id"]
        filename=f"assets/{rng.getrandbits(128):032x}.png"
        if digest(row["image_path"])!=row["image_sha256"]:raise ValueError("Comparison image changed")
        with Image.open(row["image_path"]) as im:
            image=im.convert("RGB");image.info.clear();image.save(public/"blind"/filename)
            image.save(public/"named"/filename)
        imageclips=[c for c in clips if c["image_id"]==row["id"]];rng.shuffle(imageclips)
        record={"image_id":neutral,"image":filename,"clips":[]};cards=[]
        for j,c in enumerate(imageclips,1):
            cid=f"{neutral}-C{j}";name=f"assets/{rng.getrandbits(128):032x}.wav"
            a,rate=sf.read(c["source"],dtype="float32",always_2d=True)
            scaled=a*np.float32(gain)
            for mode in ("blind","named"):
                with (public/mode/name).open("xb") as f:sf.write(f,scaled,rate,format="WAV",subtype="FLOAT")
                b,rr=sf.read(public/mode/name,dtype="float32",always_2d=True)
                if rr!=rate or not np.array_equal(b,scaled):raise ValueError("Listening-copy mismatch")
            record["clips"].append({"blind_clip_id":cid,"audio":name})
            key["clips"][cid]={**c,"source":str(c["source"]),"image_id":neutral,"source_image_id":row["id"],
                                "playback_sha256":digest(public/"blind"/name)}
            cards.append('<article><h3>'+html.escape(c['label'])+'</h3><audio controls preload="none" src="'+name+'"></audio></article>')
        if not imageclips:raise ValueError("Image without clips")
        view["images"].append(record)
        sections.append('<section><h2>'+html.escape(row['id'])+'</h2><img src="'+filename+'"><div class="clips">'+''.join(cards)+'</div></section>')
    template=(ROOT/"examples/pilot_listening/index.html").read_text()
    template=template.replace("音声には自動の音量調整を加えていません。", "全クリップに同じ減衰率の再生用コピーを使用しています。")
    template=template.replace('__PILOT_DATA__',json.dumps(view,ensure_ascii=False).replace('<','\\u003c'))
    with (public/"blind/index.html").open('x') as f:f.write(template)
    shutil.copyfile(ROOT/"examples/pilot_listening/app.js",public/"blind/app.js")
    style='<style>body{font:16px system-ui;max-width:1200px;margin:auto;padding:24px}img{max-width:100%;max-height:300px}.clips{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}article{border:1px solid #aaa;padding:12px}audio{width:100%}section{border-top:2px solid #aaa;margin-top:2em}</style>'
    with (public/"named/index.html").open('x') as f:
        f.write('<!doctype html><meta charset="utf-8"><title>Direct-Audio / Text 比較</title>'+style+
                '<h1>方式名を表示した比較</h1><p><a href="../index.html">表示モード選択</a></p><p>Audio Oracleは元の音源そのものではなく、音源Embeddingを条件にMRT2が生成した音楽です。AudioはRaw/RVQ、TextはMapper Unit/RVQです。</p><p>全クリップ共通の減衰率: '+str(gain)+'</p>'+''.join(sections))
    with (public/"index.html").open('x') as f:
        f.write('<!doctype html><meta charset="utf-8"><title>比較モード選択</title><h1>Direct-Audio / Text 比較</h1><p><a href="named/index.html">方式名を表示</a></p><p><a href="blind/index.html">方式名を隠す・評価入力</a></p><p>独立した評価者に共有する際はblindディレクトリのみを配信してください。方式名を見た後の試聴は探索的聴取として区別してください。</p>')
    key["public_files"]={str(p.relative_to(public)):digest(p) for p in public.rglob('*') if p.is_file()}
    save(root/"evaluation/blind_key.json",key);save(root/"evaluation/playback_gain.json",policy)
    return key


def generate(c, smoke=False):
    from scripts.museva_direct_audio import verify_training
    from scripts.museva_direct_text_phase2_pilot import verify_complete_run
    from .pilot_runtime import real_models
    training=absolute(c["output"]);sealed=verify_training(training)
    destinations={'generation_output','smoke_output','generation_report','smoke_report'}
    if {k:v for k,v in c.items() if k not in destinations}!={k:v for k,v in sealed['config'].items() if k not in destinations}:
        raise ValueError("Generation must use the completed numerical Config; only new generation destinations may change")
    root=absolute(c["smoke_output"] if smoke else c["generation_output"])
    report=absolute(c["smoke_report"] if smoke else c["generation_report"])
    if root.exists() or report.exists():raise FileExistsError("Choose a new generation output/report; partial outputs are preserved")
    phase2=absolute(c["phase2"]);p18,text_manifests,_=verify_complete_run(phase2)
    rows=read(training/"evaluation/embedding/val_rows.json");lookup={r['id']:i for i,r in enumerate(rows)}
    selected=p18['selected'][:1] if smoke else p18['selected']
    selected=[{**row,"audio_key":rows[lookup[row['id']]]["audio_key"]} for row in selected]
    methods=("oracle","clip") if smoke else METHODS
    metadata=read(training/"evaluation/embedding/metrics.json");rvq=read(training/"evaluation/rvq/metrics.json")
    if metadata['space']!=SPACE or metadata['normalization']!='raw':raise ValueError("Raw Audio only")
    for item in metadata['checkpoints'].values():
        if digest(item['path'])!=item['sha256']:raise ValueError("Best/legacy Checkpoint changed")
    indices=[lookup[row['id']] for row in selected]
    raw={k:checked_array(training/"evaluation/embedding",metadata['splits']['val'][k])[indices] for k in methods}
    tokens={k:checked_array(training/"evaluation/rvq",rvq['splits']['val'][k])[indices] for k in methods}
    plan={"mode":"smoke" if smoke else "main","selected":selected,"methods":list(methods),"frames":50 if smoke else p18['frames'],
          "generation":p18['config']['generation'],"mrt2_seed":0,"checkpoints":metadata['checkpoints'],
          "model_sources":{str(absolute(c['models']['musiccoca'])/k):v for k,v in c['expected_sha256'].items()},
          "training_signature":sealed['signature'],"config":c,"sources":sealed['sources']}
    plan['model_sources'][str(absolute(c['mrt2_checkpoint']))]=c['mrt2_checkpoint_sha256']
    plan['signature']=identity(plan)
    root.mkdir(parents=True,exist_ok=False)
    for folder in ('config','selected_images','embeddings','rvq','audio','evaluation','logs'):(root/folder).mkdir()
    save(root/"config/plan.json",plan)
    for row in selected:shutil.copyfile(row['image_path'],root/"selected_images"/(row['id']+'.png'))
    try:
        music,mrt,reserved,environment=real_models({"config":{"musiccoca":c['models']['musiccoca'],"mrt2_checkpoint":c['mrt2_checkpoint']}})
        manifests=generate_audio_clips(root,plan,raw,tokens,music,mrt,reserved)
        del mrt,music
        clips=[{"image_id":m['image_id'],"label":LABELS[m['method']],"method":m['method'],"family":"audio",
                "source":str(root/m['wav']),"sha256":m['files'][m['wav']]} for m in manifests]
        for m in text_manifests:
            if m['image_id'] in {r['id'] for r in selected}:
                clips.append({"image_id":m['image_id'],"label":TEXT_LABELS[m['method']],"method":m['method'],"family":"text",
                              "source":str(phase2/m['wav']),"sha256":m['files'][m['wav']]})
        key=package_comparison(root,selected,clips,c['blind_seed'])
        # Recheck original numerical/model/Text assets after all output is written.
        verify_training(training);verify_complete_run(phase2)
        with report.open('x') as f:
            f.write('# MUSE-VA Direct-Audio 音楽生成\n\n'+
                f"モード: {plan['mode']}。画像{len(selected)}枚、Audio {len(manifests)}クリップ。"+
                ('接続確認用2秒。既存Text参考音源は20秒のため主比較には使用しません。\n\n' if smoke else '各20秒、既存Text60クリップを読み取り専用で比較。\n\n')+
                'Audio Oracleは元音源ではなく、そのRaw Audio教師からMRT2で生成した音楽です。Raw Audioを正規化せずRVQへ入力し、Mapperは使用しません。\n\n'+
                'MRT2: Small / Seed0 / fresh state / RVQ先頭6段・後半6段mask / 48kHz stereo FLOAT。\n\n'+
                '設定: `'+json.dumps(plan['generation'],ensure_ascii=False)+'`\n\n'+
                f"振幅1以上を含むAudio出力: {sum(m['audio']['clipping_or_overrange'] for m in manifests)}/{len(manifests)}。非有限値: 0。無音: {sum(m['audio']['silent'] for m in manifests)}。\n\n"+
                '各クリップのPeak/RMS/±1超過数・割合はaudio/*.jsonに保存。元WAVは未加工。比較用コピーのみ全方式共通gain='+str(key['gain_policy']['gain'])+'。\n\n'+
                '比較ページ: `'+str(root/'listening/index.html')+'`。独立評価者にはlistening/blindのみを配信します。\n\n'+
                '**画像適合性・音質は未評価**（ブラインド聴取スコア未入力）。生成成功や数値一致を音楽品質の根拠にはしません。\n')
        save(root/'summary.json',{"status":"complete","signature":plan['signature'],"clip_count":len(manifests),"environment":environment,
             "report":str(report),"report_sha256":digest(report),"perceptual_scores":"unrated",
             "files":{str(p.relative_to(root)):digest(p) for p in root.rglob('*') if p.is_file() and 'logs' not in p.relative_to(root).parts}})
    except BaseException as exc:
        import traceback
        save(root/'logs/failure.json',{"status":"failed","error":str(exc),"traceback":traceback.format_exc(),"automatic_retry":False})
        raise
