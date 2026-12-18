#!/usr/bin/env python3
"""AGENTS19: Dry-run by default; real workers require explicit execution flags."""
import argparse
from datetime import datetime,timezone
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from projection.direct_text_data import read,save,digest,identity
from projection.museva_audio_data import SCHEMA,POLICY,static_audit,load_audio_dataset,image_features

DEFAULT=ROOT/"projection/configs/direct_audio/museva/museva_audio_pipeline.json"
STAGES=("decode","audio_cache","train_clip","train_imagebind","embedding","rvq","latency","comparison","report")


def resolve(path):return (ROOT/Path(path).expanduser()).resolve()


def executable(path):return os.path.abspath(ROOT/Path(path).expanduser())


def timestamp():return datetime.now(timezone.utc).isoformat()


def load_config(path):
    c=read(path)
    required={"schema","dataset_root","phase1","phase2","output","generation_output","smoke_output","report","generation_report","smoke_report",
              "python","configs","legacy","models","expected_sha256","mrt2_checkpoint","mrt2_checkpoint_sha256",
              "training_device","evaluation_device","latency_device","latency_repeats","latency_timeout","shuffle_seed","blind_seed","excluded_short_audio_ids"}
    if set(c)!=required or c["schema"]!=SCHEMA:raise ValueError("Unknown/missing pipeline keys/schema")
    if type(c["latency_repeats"]) is not int or c["latency_repeats"]<1:raise ValueError("Invalid repeats")
    for k in ("shuffle_seed","blind_seed"):
        if type(c[k]) is not int or not 0<=c[k]<2**32:raise ValueError("Invalid seed")
    for group in ("configs","legacy"):
        if set(c[group])!={"clip","imagebind"}:raise ValueError("Exactly CLIP/ImageBind required")
    for k in ("training_device","evaluation_device","latency_device"):
        if c[k]!="cpu" and c[k]!="cuda" and not c[k].startswith("cuda:"):raise ValueError("Invalid device")
    if len(c['excluded_short_audio_ids'])!=len(set(c['excluded_short_audio_ids'])):
        raise ValueError('Duplicate exclusion IDs')
    outputs=[resolve(c[k]) for k in ('output','generation_output','smoke_output')]
    if any(a==b or a in b.parents or b in a.parents for i,a in enumerate(outputs) for b in outputs[i+1:]):
        raise ValueError('Numerical/main/smoke outputs must be separate')
    protected=[resolve(c["phase1"]),resolve(c["phase2"]),resolve(c["dataset_root"]),ROOT.parent/"models",resolve(c["models"]["musiccoca"])]
    for k in ("output","generation_output","smoke_output"):
        out=resolve(c[k])
        if any(out==p or p in out.parents or out in p.parents for p in protected):raise ValueError("Output overlaps protected inputs")
    return c


def inspect_role(role,c):
    packages={"mrt2":["numpy","soundfile","resampy","ai-edge-litert","jax","jaxlib","flax","safetensors"],
              "projection":["numpy","torch","torchvision","transformers","timm","imagebind","wandb"],
              "plot":["numpy","matplotlib"]}[role]
    versions={p:importlib.metadata.version(p) for p in packages}
    result={"python":sys.version,"executable":sys.executable,"versions":versions}
    if role=="projection":
        from projection.config import resolve_config
        from projection.museva_audio_training import checkpoint_metadata,check_legacy
        from projection.direct_text_data import load_dataset
        from projection.direct_text_cache import open_cache
        ds=load_dataset(resolve(c["phase1"])/"dataset_audit/dataset.json")
        result["checkpoints"]={};result["training"]={}
        for kind in ("clip","imagebind"):
            cfg=resolve_config(resolve(c["configs"][kind]))
            old=checkpoint_metadata(resolve(c["legacy"][kind]))
            xm=read(resolve(c["phase1"])/"caches"/kind/"manifest.json")
            check_legacy(old,xm["contract"],c["expected_sha256"])
            if cfg["image_encoder"]!=kind or cfg["loss"]!={"mse_weight":1.,"cosine_weight":.1,"norm_weight":0.} or cfg["contrastive"]["weight"]!=0 or cfg["contrastive"]["gradient_diagnostics"]:
                raise ValueError("Baseline loss/encoder policy changed")
            for key in ("projection","training","loss","target_normalization","training_output_normalization"):
                if cfg[key]!=old["config"][key]:raise ValueError("New training differs from original Art2Mus in "+key)
            result["checkpoints"][kind]=old;result["training"][kind]=cfg
    return result


def preflight(c,allow_existing=False):
    root=resolve(c["output"])
    if not allow_existing and (root.exists() or resolve(c["report"]).exists()):
        raise FileExistsError("Choose new output/report paths; existing experiments are never overwritten")
    sources={}
    def pin(path,sha=None):
        path=Path(path).resolve();actual=digest(path)
        if sha and actual!=sha:raise ValueError("Source SHA mismatch: "+str(path))
        sources[str(path)]=actual
    for name,sha in c["expected_sha256"].items():pin(resolve(c["models"]["musiccoca"])/name,sha)
    pin(resolve(c["mrt2_checkpoint"]),c["mrt2_checkpoint_sha256"])
    for p in c["legacy"].values():pin(resolve(p))
    for p in c["configs"].values():pin(resolve(p))
    for pattern in ("projection/museva_audio*.py","scripts/museva_direct_audio*.py","scripts/run_all_museva_direct_audio.sh",
                    "projection/direct_text_data.py","projection/direct_text_cache.py","projection/direct_text_metrics.py",
                    "projection/model.py","projection/training.py","projection/tracking.py","projection/config.py",
                    "projection/encoders.py","projection/inference.py","projection/common.py",
                    "magenta_rt/musiccoca.py","magenta_rt/audio.py","magenta_rt/jax/*.py",
                    "projection/pilot_runtime.py","projection/pilot_inputs.py","projection/pilot_listening.py",
                    "scripts/museva_direct_text_phase2_pilot.py","examples/pilot_listening/*","magenta_rt/live_compat.py"):
        for f in sorted(ROOT.glob(pattern)):pin(f)
    dataset,audit=static_audit(resolve(c["phase1"]),resolve(c["dataset_root"]),approved_exclusions=c["excluded_short_audio_ids"])
    if audit["active_under30_count"]:raise ValueError("Short audio exists without an approved exclusion; no automatic padding")
    cache_ids={}
    for kind in ("clip","imagebind"):
        _,m=image_features(dataset,resolve(c["phase1"]),kind)
        cache_ids[kind]=m["fingerprint"]
        for name in ("manifest.json","features.npy"):pin(resolve(c["phase1"])/"caches"/kind/name)
        model=Path(m["contract"]["weights_location"])
        for item in m["contract"]["weights"]:pin(model/item["file"] if model.is_dir() else model,item["sha256"])
        pin(ROOT/"projection/encoders.py",m["contract"]["adapter_sha256"])
    pin(resolve(c["phase1"])/"dataset_audit/dataset.json")
    for name in ("evaluation/text/text_metrics.json","evaluation/mapper/mapper_metrics.json","evaluation/latency.json"):
        pin(resolve(c["phase1"])/name)
    from scripts.museva_direct_text_phase2_pilot import verify_complete_run
    p18,clips,_=verify_complete_run(resolve(c["phase2"]))
    from projection.pilot_inputs import GENERATION
    if (p18["mode"]!="main" or p18["frames"]!=500 or p18["config"]["generation_seed"]!=0 or
        p18["config"]["generation"]!=GENERATION or len(p18["selected"])!=10):
        raise ValueError("AGENTS18 generation contract differs; review rather than silently change")
    if not {r["id"] for r in p18["selected"]}.issubset({r["id"] for r in dataset["rows"] if r["split"]=="val"}):
        raise ValueError("Pilot images must be unchanged Validation members")
    pin(resolve(c["phase2"])/"summary.json");pin(resolve(c["phase2"])/"config/plan.json")
    env={}
    for role,path in c["python"].items():
        p=subprocess.run([executable(path),"-B",str(Path(__file__).resolve()),"--config",json.dumps(c),"--inspect-role",role],
                         capture_output=True,text=True,timeout=120,env={**os.environ,"CUDA_VISIBLE_DEVICES":""})
        if p.returncode:raise RuntimeError(role+" environment failed: "+p.stderr)
        env[role]=json.loads(p.stdout)
    gpu=subprocess.run(["nvidia-smi","--query-gpu=index,name,memory.total,memory.used,driver_version","--format=csv,noheader"],capture_output=True,text=True,timeout=20)
    if gpu.returncode:raise RuntimeError("NVIDIA inventory unavailable")
    plan={"schema":SCHEMA,"config":c,"dataset_fingerprint":dataset["fingerprint"],"sources":sources,
          "image_cache_ids":cache_ids,"environments":env,"gpu_inventory":gpu.stdout.strip(),
          "teacher_policy":POLICY,"static_audit":audit,"pilot_ids":[r["id"] for r in p18["selected"]],
          "mrt2_parameters":p18["config"]["generation"],"mrt2_seed":0,"model_inference":False}
    plan["signature"]=identity({k:v for k,v in plan.items() if k!="gpu_inventory"})
    return dataset,plan


def verify_plan(root):
    p=read(root/"plan.json")
    if p['signature']!=identity({k:v for k,v in p.items() if k not in ('signature','gpu_inventory')}):
        raise ValueError('Plan signature mismatch')
    for f,sha in p["sources"].items():
        if digest(f)!=sha:raise ValueError("Source changed since preparation: "+f)
    return p


def worker(stage,c):
    root=resolve(c["output"]);dataset=load_audio_dataset(root/"audit/dataset.json")
    if stage=="decode":
        from projection.museva_audio_data import decode_audit
        decode_audit(dataset,root/"audit/decode")
    elif stage=="audio_cache":
        from projection.museva_audio_data import build_audio_cache
        build_audio_cache(dataset,read(root/"audit/decode/full.json"),resolve(c["models"]["musiccoca"]),root/"caches/audio")
    elif stage.startswith("train_"):
        from projection.museva_audio_training import train_audio
        kind=stage[6:]
        train_audio(dataset,resolve(c["phase1"]),root/"caches/audio",root/kind,resolve(c["configs"][kind]),c["training_device"])
    elif stage=="embedding":
        from projection.museva_audio_training import evaluate_audio
        evaluate_audio(dataset,resolve(c["phase1"]),root/"caches/audio",root,{k:resolve(v) for k,v in c["legacy"].items()},c["evaluation_device"],c['shuffle_seed'])
    elif stage=="rvq":
        from projection.museva_audio_metrics import rvq_evaluate
        rvq_evaluate(root,resolve(c["models"]["musiccoca"]))
    elif stage=="latency":
        from projection.museva_audio_latency import latency
        latency(c,dataset,root,executable(c["python"]["mrt2"]),Path(__file__).resolve())
    elif stage in ("comparison","report"):
        from scripts.museva_direct_audio_report import comparison,report
        (comparison(c,root) if stage=="comparison" else report(c,root,resolve(c["report"])))
    else:raise ValueError("Unknown worker stage")


def verify_training(root):
    p=verify_plan(root);s=read(root/"summary.json")
    if s["status"]!="complete" or s["signature"]!=p["signature"]:raise ValueError("Complete training/evaluation required")
    for f,sha in s["files"].items():
        if digest(root/f)!=sha:raise ValueError("Completed output SHA mismatch")
    if digest(s["report"])!=s["report_sha256"]:raise ValueError("Original training report changed")
    return p


def run_pipeline(c,dataset,plan):
    root=resolve(c["output"]);root.mkdir(parents=True,exist_ok=False)
    for name in ("audit","caches","evaluation","logs","comparison"): (root/name).mkdir()
    save(root/"config.json",c);save(root/"plan.json",plan);save(root/"audit/dataset.json",dataset)
    save(root/"audit/static.json",plan["static_audit"])
    try:
        for stage in STAGES:
            role="projection" if stage.startswith("train_") or stage in ("embedding","latency") else "plot" if stage=="comparison" else "mrt2"
            cmd=[executable(c["python"][role]),"-B",str(Path(__file__).resolve()),"--config",json.dumps(c),"--run","--worker",stage]
            log=root/"logs"/(stage+".log");before={p for p in root.rglob('*') if p.is_file() and 'logs' not in p.relative_to(root).parts}
            started=timestamp();print("STAGE",stage,flush=True)
            with log.open("x") as f:
                result=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env={**os.environ,"WANDB_DISABLE_GIT":"true"})
            if result.returncode:raise RuntimeError(f"Stage {stage} failed ({result.returncode}); see {log}")
            after={p for p in root.rglob('*') if p.is_file() and 'logs' not in p.relative_to(root).parts}
            files={str(p.relative_to(root)):digest(p) for p in after-before}
            if stage=="report":
                if not resolve(c["report"]).is_file():raise RuntimeError("Worker exited without report")
            elif not files:raise RuntimeError("Worker exited without artifacts")
            verify_plan(root)
            save(root/"logs"/(stage+".json"),{"status":"complete","started":started,"finished":timestamp(),"files":files})
        files={str(p.relative_to(root)):digest(p) for p in root.rglob('*') if p.is_file() and 'logs' not in p.relative_to(root).parts}
        save(root/"summary.json",{"status":"complete","signature":plan["signature"],"finished":timestamp(),"stages":list(STAGES),"files":files,
            "report":str(resolve(c["report"])),"report_sha256":digest(resolve(c["report"])),"music_generation":"not run; use --generate"})
    except BaseException as exc:
        save(root/"logs/failure.json",{"status":"failed","time":timestamp(),"error":str(exc),"traceback":traceback.format_exc()})
        raise


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group()
    for flag in ("dry-run","run","generate","smoke-run"):g.add_argument("--"+flag,action="store_true")
    p.add_argument("--config",default=str(DEFAULT),help="Config path (internal workers may pass JSON)")
    p.add_argument("--audit-output",help="Dry-run only: new static audit directory")
    p.add_argument("--worker",choices=STAGES);p.add_argument("--inspect-role",choices=("mrt2","projection","plot"))
    p.add_argument("--rvq-server",action="store_true")
    a=p.parse_args(argv)
    c=load_config(resolve(a.config)) if not a.config.lstrip().startswith('{') else json.loads(a.config)
    if a.inspect_role:
        print(json.dumps(inspect_role(a.inspect_role,c),ensure_ascii=False));return 0
    if a.worker or a.rvq_server:
        if not a.run:p.error("Internal real workers require explicit --run")
        if a.rvq_server:
            from projection.museva_audio_latency import rvq_server
            rvq_server(resolve(c["models"]["musiccoca"]))
        else:worker(a.worker,c)
        return 0
    if a.generate or a.smoke_run:
        if a.audit_output:p.error("--audit-output is dry-run only")
        verify_training(resolve(c["output"]))
        from projection.museva_audio_generation import generate
        generate(c,smoke=a.smoke_run)
        print('Complete generation:',resolve(c['smoke_output'] if a.smoke_run else c['generation_output']))
        return 0
    if a.audit_output and a.run:p.error("--audit-output is dry-run only")
    print("Static preflight only: no neural model construction/inference",flush=True)
    dataset,plan=preflight(c)
    print(json.dumps({"status":"passed","signature":plan["signature"],"audit":plan["static_audit"],
          "image_caches":"reuse verified AGENTS17 CLIP/ImageBind", "teacher_policy":POLICY,
          "training":{k:v["training"] for k,v in plan["environments"]["projection"]["training"].items()},
          "stages":list(STAGES),"gpu":plan["gpu_inventory"]},ensure_ascii=False,indent=2),flush=True)
    if not a.run:
        if a.audit_output:
            out=resolve(a.audit_output);out.mkdir(parents=True,exist_ok=False)
            save(out/"dataset.json",dataset);save(out/"plan.json",plan)
            save(out/"dry_run.json",{"status":"passed","model_inference":False,"time":timestamp()})
        return 0
    run_pipeline(c,dataset,plan)
    print("Complete:",resolve(c["output"]));return 0


if __name__=="__main__":raise SystemExit(main())
