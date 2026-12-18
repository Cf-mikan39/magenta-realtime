"""Part A: saved arrays only. Never imports any inference backend."""
from pathlib import Path
import numpy as np
from .common import *
from projection.direct_text_metrics import embedding_metrics,shuffled_indices
from projection.museva_audio_metrics import token_metrics

def between(values,rows):
    a=np.asarray(values,np.float64);u=unit(a);i,j=np.triu_indices(len(a),1)
    cos=(u@u.T)[i,j].clip(-1,1);norm2=np.sum(a*a,axis=1)
    distance=np.sqrt(np.maximum(0,(norm2[:,None]+norm2[None,:]-2*(a@a.T))[i,j]))
    disjoint=np.array([rows[x]['group_id']!=rows[y]['group_id'] and rows[x]['image_key']!=rows[y]['image_key'] for x,y in zip(i,j)])
    return {'all_pairs':len(i),'cosine':stats(cos),'l2':stats(distance),
            'group_and_image_disjoint':{'count':int(disjoint.sum()),'cosine':stats(cos[disjoint]),'l2':stats(distance[disjoint])}}

def analyze(config,output,report):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    text=absolute(config['text_run'])/'evaluation';audio=absolute(config['audio_run'])/'evaluation'
    tm=read(text/'text/text_metrics.json');am=read(audio/'embedding/metrics.json')
    rows=read(text/'text/val_rows.json');ar=read(audio/'embedding/val_rows.json')
    if [(r['id'],r['split']) for r in rows]!=[(r['id'],r['split']) for r in ar]:raise ValueError('Text/Audio Val image mismatch')
    sources={};arrays={};tokens={};missing=[]
    def load(p,sha,ids=None):
        if digest(p)!=sha:raise ValueError('Saved array SHA mismatch')
        sources[str(p)]=sha;v=np.load(p,allow_pickle=False)
        if len(v)!=len(rows) or not np.isfinite(v).all():raise ValueError('Saved array count/finite mismatch')
        if ids is not None and ids!=[r['id'] for r in rows]:raise ValueError('Saved mapper ID order differs')
        return v
    perm=np.asarray(read(text/'mapper/shuffle.json')['indices'])
    for stage in ('text_raw','mapper_raw','mapper_unit','audio_raw'):
        arrays[stage]={};tokens[stage]={}
        for method in ('oracle','mean','clip','imagebind','clip_shuffled','imagebind_shuffled'):
            if stage=='text_raw':
                source=method if method!='mean' else 'mean_text'
                original=source.replace('_shuffled','');m=tm['splits']['val'][original]
                v=load(text/'text'/m['array'],m['array_sha256']);v=v[perm] if method.endswith('_shuffled') else v
            elif stage=='audio_raw':
                source=method if method!='mean' else 'mean_audio';m=am['splits']['val'][source]
                v=load(audio/'embedding'/m['array'],m['array_sha256'])
                rm=read(audio/'rvq/metrics.json')['splits']['val'][source]
                tokens[stage][method]=load(audio/'rvq'/rm['array'],rm['array_sha256'])
            else:
                source=method if method!='mean' else 'mean_text';meta=read(text/'mapper'/f'{source}__{stage}.json')
                v=load(text/'mapper'/meta['file'],meta['sha256'],meta['ids'])
                if stage=='mapper_unit':
                    rt=read(text/'mapper'/f'{source}__rvq12.json')
                    tokens[stage][method]=load(text/'mapper'/rt['file'],rt['sha256'],rt['ids'])
            arrays[stage][method]=v
    result={'images':len(rows),'ids':[r['id'] for r in rows],
        'center_policy':'Supplementary centered cosine uses the same Val Oracle mean within each stage. Not Train-centered performance; no inference.',
        'missing':['Train Mapper arrays are absent; Train-centered Mapper cosine cannot be computed without new inference.',
                   'Saved RVQ is Mapper Unit only; Raw Mapper RVQ is not evaluated.'],
        'sources':sources,'stages':{},'cross_model':{}}
    for stage,conditions in arrays.items():
        oracle=conditions['oracle'];center=oracle.astype(np.float64).mean(0).astype(np.float32)
        result['stages'][stage]={}
        for method,v in conditions.items():
            item={'paired':embedding_metrics(v,oracle,center),'between_images':between(v,rows)}
            item['paired']['center']='Val Oracle mean; supplementary diagnostic'
            if method in tokens[stage]:item['rvq']=token_metrics(tokens[stage][method],tokens[stage]['oracle'])
            result['stages'][stage][method]=item
        if tokens[stage]:
            tc=token_metrics(tokens[stage]['clip'],tokens[stage]['imagebind'])
            result['cross_model'][stage]={'rvq6_position_agreement':tc['rvq6_match'],'rvq6_exact_agreement':tc['rvq6_exact']}
    save(output/'diagnostic.json',result)
    lines=['# Direct-AudioとDirect-TextのMapper診断','',
        '保存済みValidation625画像を同じID順で再集計した。再学習・MusicCoCa／Mapper／RVQ推論・音楽生成は行っていない。','',
        '| 空間 | 条件 | 予測/Oracle分散比 | Oracle Cosine | Val中心化Cosine | 画像間Cosine平均 | 画像間L2平均 |','|---|---|---:|---:|---:|---:|---:|']
    for stage,conditions in result['stages'].items():
        for name,item in conditions.items():
            e=item['paired'];b=item['between_images'];cc='未定義' if e['centered_cosine'] is None else f"{e['centered_cosine']:.4f}"
            lines.append(f"| {stage} | {name} | {e['variance_ratio']:.4f} | {e['cosine']:.4f} | {cc} | {b['cosine']['mean']:.4f} | {b['l2']['mean']:.4f} |")
    lines+=['','中心化は各空間のVal Oracle平均で統一した補助診断。元のTrain中心化性能とは区別する。Train Mapper配列は未保存なので、Train平均を使うMapper後Centered Cosineは未算出。保存がない値を新規推論で補完していない。','',
        '| 空間 | 条件 | RVQ6位置一致 | 平均Entropy6 | 段ごとの種類数 | 列種類数6 |','|---|---|---:|---:|---|---:|']
    for stage in ('audio_raw','mapper_unit'):
        for name,item in result['stages'][stage].items():
            q=item['rvq'];levels=q['levels'][:6]
            lines.append(f"| {stage} | {name} | {q['rvq6_match']:.4f} | {np.mean([x['entropy_bits'] for x in levels]):.4f} | {','.join(str(x['unique_tokens']) for x in levels)} | {q['unique_rvq6']} |")
    lines+=['','## CLIPとImageBindの条件一致','']
    for k,v in result['cross_model'].items():lines.append(f"- {k}: RVQ6位置一致{v['rvq6_position_agreement']:.4f}、列完全一致{v['rvq6_exact_agreement']:.4f}。")
    lines+=['','## 解釈','',
        'Mapper後に分散比と画像間の距離分布が変化することは、失われた意味情報の回復を示さない。非線形変換・出力スケール・L2正規化に加え、誤差が拡大する可能性もある。','',
        'Meanは定数で画像間差がなく、shuffleは分散やToken分布を保ちながら正しい画像との対応を壊す。この2対照を分け、画像間多様性とOracleへの対応を区別する。Raw AudioとMapper Unitの距離・Entropyだけで音楽品質や画像適合性の優劣を結論しない。','',
        '全ペアと同画像・注釈グループを除いたペアの距離/Cosine分布、各段ヒストグラム、同一IDと元配列SHAは `'+str(output/'diagnostic.json')+'` に保存した。診断対象はMUSE-VAの合成データであり、独立画像のH1結果ではない。','']
    with Path(report).open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    return result
