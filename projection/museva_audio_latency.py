"""Explicit-run batch1 image->Projection->CPU RVQ timing; no Mapper."""
import gc
import json
from pathlib import Path
import selectors
import subprocess
import time
import numpy as np

from .direct_text_data import save


def rvq_server(resources):
    from magenta_rt.musiccoca import MusicCoCa
    import sys
    model=MusicCoCa(resource_dir=resources)
    print(json.dumps({"ready":True,"mapper":False,"input_normalization":"raw"}),flush=True)
    for line in sys.stdin:
        r=json.loads(line)
        if r.get("close"):return
        a=np.asarray(r["audio"],np.float32)
        if a.shape!=(768,) or not np.isfinite(a).all():raise ValueError("Raw Audio768 required")
        start=time.perf_counter();codes=model.tokenize(a);elapsed=time.perf_counter()-start
        print(json.dumps({"tokens":codes.tolist(),"rvq_seconds":elapsed,"input_norm":float(np.linalg.norm(a))}),flush=True)


def latency(c,dataset,root,mrt_python,script):
    from .encoders import create_encoder,encoder_identity
    from .inference import ProjectionPredictor
    import torch
    row=next(r for r in dataset["rows"] if r["split"]=="val")
    result={"sample_id":row["id"],"batch_size":1,"warm_repeats":c["latency_repeats"],"mapper":False,
            "scope":"real image decode/encoder -> MLP -> JSON IPC -> CPU RVQ; no cached image features; no MRT2",
            "device":c["latency_device"],"models":{}}
    for kind in ("clip","imagebind"):
        error=(root/"logs"/("latency_"+kind+"_rvq.log")).open("x")
        proc=subprocess.Popen([mrt_python,"-B",str(script),"--config",json.dumps(c),"--run","--rvq-server"],
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=error,text=True,bufsize=1)
        def receive():
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout,selectors.EVENT_READ)
                if not selector.select(c["latency_timeout"]):raise TimeoutError("RVQ server timeout")
            line=proc.stdout.readline()
            if not line:raise RuntimeError("RVQ server exited; inspect latency log")
            return json.loads(line)
        try:
            if not receive().get("ready"):raise RuntimeError("RVQ protocol error")
            stamp=time.perf_counter()
            weights=(Path(__file__).resolve().parents[1]/c["models"][kind]).resolve()
            encoder=create_encoder(kind,weights,c["latency_device"])
            predictor=ProjectionPredictor(root/kind/"best.pt",c["latency_device"])
            if encoder_identity(encoder.metadata)!=encoder_identity(predictor.checkpoint["image_contract"]):
                raise ValueError("Actual online encoder differs from reused feature contract")
            samples=[]
            for i in range(c["latency_repeats"]+1):
                start=time.perf_counter();x=encoder.encode([row["image_path"]]);encoded=time.perf_counter()
                a=predictor.predict_features(x,encoder.metadata)[0];projected=time.perf_counter()
                proc.stdin.write(json.dumps({"audio":a.tolist()})+'\n');proc.stdin.flush();reply=receive();end=time.perf_counter()
                codes=np.asarray(reply["tokens"])
                if codes.shape!=(12,) or (codes<0).any() or (codes>1023).any():raise ValueError("Bad actual RVQ reply")
                samples.append({"encoder_ms":(encoded-start)*1000,"projection_ms":(projected-encoded)*1000,
                    "rvq_ms":reply["rvq_seconds"]*1000,"ipc_rvq_ms":(end-projected)*1000,
                    "total_ms":(end-start)*1000,"raw_audio_norm":reply["input_norm"]})
            warm=samples[1:]
            result["models"][kind]={"initialization_plus_measurements_seconds":time.perf_counter()-stamp,
                "first":samples[0],"warm":warm,"summary":{k:{"median":float(np.median([r[k] for r in warm])),
                "p95":float(np.percentile([r[k] for r in warm],95))} for k in warm[0]}}
        finally:
            if proc.poll() is None:
                try:proc.stdin.write('{"close":true}\n');proc.stdin.flush();proc.wait(timeout=20)
                except (BrokenPipeError,subprocess.TimeoutExpired):proc.kill();proc.wait()
            error.close()
        del encoder,predictor
        gc.collect()
        if c["latency_device"].startswith("cuda"):torch.cuda.empty_cache()
    save(root/"evaluation/latency.json",result)
