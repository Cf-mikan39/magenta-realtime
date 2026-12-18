"""Space-independent metrics, strict-pair/group retrieval, and Raw RVQ checks."""
from collections import Counter,defaultdict
import math
from pathlib import Path
import numpy as np

from .direct_text_data import read,save,digest,array,table
from .direct_text_metrics import unit_rows
from .museva_audio_data import SCHEMA,SPACE


def describe_embeddings(a):
    a=np.asarray(a,np.float64);n=np.linalg.norm(a,axis=1)
    return {"norm_mean":float(n.mean()),"norm_std":float(n.std()),"norm_min":float(n.min()),"norm_max":float(n.max()),
            "variance":float(a.var(0).mean()),"unique_vectors":len({r.tobytes() for r in a}),
            "collapsed_dimensions":int(np.sum(a.var(0)<1e-12))}


def retrieval(predicted,teachers,rows):
    keys=[];indices={};gallery=[];groups=defaultdict(set)
    for i,r in enumerate(rows):
        if r["audio_key"] not in indices:
            indices[r["audio_key"]]=len(keys);keys.append(r["audio_key"]);gallery.append(teachers[i])
        groups[r["group_id"]].add(r["audio_key"])
    gallery=unit_rows(gallery);queries=unit_rows(predicted)
    values={name:[] for name in ("strict_pair","annotation_group")}
    details=[]
    for offset in range(0,len(rows),64):
        scores=queries[offset:offset+64]@gallery.T
        for local,r in enumerate(rows[offset:offset+64]):
            score=scores[local];order=np.argsort(-score,kind="stable")
            for name,positive in (("strict_pair",{r["audio_key"]}),("annotation_group",groups[r["group_id"]])):
                positive_indices={indices[k] for k in positive}
                rank=int(np.flatnonzero(np.isin(order,list(positive_indices)))[0])+1
                hits={str(k):float(rank<=min(k,len(keys))) for k in (1,5,10)}
                random={}
                for k in (1,5,10):
                    n,m,kk=len(keys),len(positive),min(k,len(keys))
                    random[str(k)]=1-math.prod((n-m-j)/(n-j) for j in range(kk)) if kk<=n-m else 1.
                values[name].append({"rank":rank,"hits":hits,"random":random,
                                     "positive_cosine":float(max(score[j] for j in positive_indices))})
                if name=="strict_pair":details.append({"id":r["id"],"rank":rank,"paired_cosine":float(score[indices[r["audio_key"]]])})
    return {"gallery_size":len(keys),"query_count":len(rows),"gallery_keys":keys,
        "gallery_definition":"split-local unique full-file SHA + same first30s teacher policy; no embedding-value deduplication",
        "tie_policy":"stable first-occurrence order","group_note":"alternative annotation-group positives do not assert acoustic identity",
        **{name:{"recall":{str(k):float(np.mean([v["hits"][str(k)] for v in items])) for k in (1,5,10)},
                  "random_expected_recall":{str(k):float(np.mean([v["random"][str(k)] for v in items])) for k in (1,5,10)},
                  "mean_rank":float(np.mean([v["rank"] for v in items])),"median_rank":float(np.median([v["rank"] for v in items])),
                  "positive_cosine":float(np.mean([v["positive_cosine"] for v in items]))} for name,items in values.items()},"rows":details}


def token_metrics(tokens,oracle):
    t=np.asarray(tokens);o=np.asarray(oracle)
    if t.shape!=o.shape or t.ndim!=2 or t.shape[1]!=12 or t.dtype.kind not in "iu" or (t<0).any() or (t>=1024).any():
        raise ValueError("RVQ12 integer codes required")
    match=t==o;levels=[]
    for level in range(12):
        counts=Counter(int(x) for x in t[:,level]);p=np.asarray(list(counts.values()),float)/len(t)
        levels.append({"level":level+1,"unique_tokens":len(counts),"histogram":dict(sorted(counts.items())),
                       "entropy_bits":float(-np.sum(p*np.log2(p)))})
    return {"rvq6_match":float(match[:,:6].mean()),"rvq12_match":float(match.mean()),
            "rvq6_exact":float(match[:,:6].all(1).mean()),"rvq12_exact":float(match.all(1).mean()),
            "per_level_match":match.mean(0).tolist(),"unique_rvq6":len({tuple(r[:6]) for r in t}),
            "unique_rvq12":len({tuple(r) for r in t}),"levels":levels}


def rvq_evaluate(root,resources,model=None):
    root=Path(root);source=root/"evaluation/embedding";metadata=read(source/"metrics.json")
    if model is None:
        from magenta_rt.musiccoca import MusicCoCa
        model=MusicCoCa(resource_dir=resources)
    output=root/"evaluation/rvq";output.mkdir(parents=True,exist_ok=False)
    result={"schema":SCHEMA,"input_space":SPACE,"input_normalization":"raw; no Mapper or L2",
            "quantizer_sha256":digest(Path(resources)/"pretrained_vector_quantizer.tflite"),"splits":{}}
    for split,conditions in metadata["splits"].items():
        tokens={}
        for name,item in conditions.items():
            f=source/item["array"]
            if digest(f)!=item["array_sha256"] or item["normalization"]!="raw" or item["space"]!=SPACE:
                raise ValueError("RVQ requires unchanged saved Raw Audio")
            values=np.load(f,allow_pickle=False)
            tokens[name]=np.asarray(model.tokenize(values))
        result["splits"][split]={}
        for name,codes in tokens.items():
            scores=token_metrics(codes,tokens["oracle"])
            path=output/f"{split}_{name}__rvq12.npy";array(path,codes.astype(np.int32))
            result["splits"][split][name]={**scores,"array":path.name,"array_sha256":digest(path)}
    save(output/"metrics.json",result)
    return result
