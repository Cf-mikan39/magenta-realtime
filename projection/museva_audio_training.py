"""Dense-cache Audio regression using the existing MLP/loss/epoch/tracker.

Only explicit projection workers import this Torch module. Audio checkpoint
schema/output space and old Art2Mus loaders are deliberately unchanged.
"""
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .config import resolve_config
from .model import ProjectionMLP
from .training import epoch_metrics, save_checkpoint, load_checkpoint, monitor_call
from .tracking import WandbTracker, public_contract
from .common import checked_device
from .encoders import encoder_identity
from .inference import ProjectionPredictor
from .direct_text_data import save, digest, table, array, identity
from .museva_audio_data import SCHEMA, SPACE, POLICY, image_features, open_audio_cache


def audio_contract(manifest):
    return {"model": "MusicCoCa", "assets": [{"name": n, "sha256": h} for n,h in manifest["assets"].items()],
            "normalization": "raw", "teacher_policy": POLICY,
            "config": {"sample_rate":16000,"clip_length":10.,"embedding_dim":768,"rvq_depth":12,"rvq_codebook_size":1024},
            "mono_strategy":"average", "hop_seconds":10., "pad_end":True, "default_pooling":"mean"}


def check_legacy(cp, image_contract, teacher_assets):
    if (cp["output_space"] != SPACE or cp["config"]["target_normalization"] != "raw" or
        cp["config"]["training_output_normalization"] != "none" or
        encoder_identity(cp["image_contract"]) != encoder_identity(image_contract)):
        raise ValueError("Legacy checkpoint image identity/Raw Audio output is incompatible")
    a = cp["audio_contract"]
    if (a["normalization"] != "raw" or a["mono_strategy"] != "average" or
        a["hop_seconds"] != 10 or a["pad_end"] is not True or a["default_pooling"] != "mean" or
        a["config"]["sample_rate"] != 16000 or a["config"]["clip_length"] != 10 or
        {v["name"]:v["sha256"] for v in a["assets"]} != teacher_assets):
        raise ValueError("Legacy Audio assets/preprocessing are incompatible")


def checkpoint_metadata(path):
    cp = load_checkpoint(path)
    return {k: cp[k] for k in ("schema_version", "output_space", "config", "model_config", "epoch", "image_contract", "audio_contract")}


def train_audio(dataset, phase1, cache, output, config_path, device="cuda"):
    checked_device(device)
    c = resolve_config(config_path)
    name = c["image_encoder"]
    if (name not in ("clip","imagebind") or c["target_normalization"] != "raw" or
        c["training_output_normalization"] != "none" or c["contrastive"]["weight"] != 0 or
        c["contrastive"]["gradient_diagnostics"] or c["loss"] != {"mse_weight":1.,"cosine_weight":.1,"norm_weight":0.}):
        raise ValueError("Initial MUSE-VA Audio experiment requires plain Raw MSE1+Cosine.1")
    x,xm = image_features(dataset,phase1,name); y,ym = open_audio_cache(dataset,cache)
    tr = np.array([r["split"]=="train" for r in dataset["rows"]]); va=~tr
    if not tr.any() or not va.any():raise ValueError("Train and Val required")
    s=c["training"]
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.set_num_threads(s["num_threads"])
    random.seed(s["seed"]);np.random.seed(s["seed"]);torch.manual_seed(s["seed"])
    torch.use_deterministic_algorithms(True)
    model_config={"input_dim":x.shape[1],**c["projection"]}
    model=ProjectionMLP(**model_config).to(device)
    if s["optimizer"]!="adamw":raise ValueError("AdamW baseline required")
    optimizer=torch.optim.AdamW(model.parameters(),lr=s["learning_rate"],weight_decay=s["weight_decay"])
    train_data=TensorDataset(torch.from_numpy(x[tr].copy()),torch.from_numpy(y[tr].copy()))
    val_data=TensorDataset(torch.from_numpy(x[va].copy()),torch.from_numpy(y[va].copy()))
    val_loader=DataLoader(val_data,batch_size=s["batch_size"],shuffle=False,generator=torch.Generator().manual_seed(s["seed"]))
    mean=y[tr].astype(np.float64).mean(0).astype(np.float32)
    ac=audio_contract(ym)
    output=Path(output);output.mkdir(parents=True,exist_ok=False);(output/"checkpoints").mkdir()
    save(output/"config.json",c)
    provenance={"dataset":"MUSE-VA","schema":SCHEMA,"dataset_fingerprint":dataset["fingerprint"],
        "image_dataset_fingerprint":dataset["image_dataset_fingerprint"],"teacher_policy":POLICY,
        "cache_ids":{"image":xm["fingerprint"],"audio":ym["fingerprint"]},"image_contract":xm["contract"],
        "audio_contract":ac,"device":device,"torch_version":str(torch.__version__),"numpy_version":np.__version__,
        "initialization":"fresh Seed42-compatible MLP, no pretrained Projection weights"}
    save(output/"provenance.json",provenance)
    save(output/"initial_validation.json",epoch_metrics(model,val_loader,c,device))
    run_cfg={"dataset":{"name":"MUSE-VA","fingerprint":dataset['fingerprint'],
                         "counts":{"train":int(tr.sum()),"val":int(va.sum())}},
             "image_encoder":name,"image_model":public_contract(xm['contract']),"audio_model":public_contract(ac),
             "cache_ids":provenance['cache_ids'],"teacher_policy":POLICY,"output_space":SPACE,
             "target_normalization":"raw","training_output_normalization":"none",
             "projection":model_config,"training":s,"loss":c["loss"]}
    run_cfg['training_signature']=identity(run_cfg)
    tracker=monitor_call(WandbTracker,device,output,c["wandb"],run_cfg)
    history=[];best=float('inf');best_epoch=bad=0;best_state=None;complete=False
    try:
        for epoch in range(1,s["epochs"]+1):
            started=time.perf_counter()
            loader=DataLoader(train_data,batch_size=s["batch_size"],shuffle=True,generator=torch.Generator().manual_seed(s["seed"]+epoch))
            trm=epoch_metrics(model,loader,c,device,optimizer);vm=epoch_metrics(model,val_loader,c,device)
            improved=vm["loss"]<best
            if improved:
                best,best_epoch,bad=vm["loss"],epoch,0
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:bad+=1
            row={"epoch":epoch,"seconds":time.perf_counter()-started,"learning_rate":s["learning_rate"],"is_best":improved,
                 **{"train_"+k:v for k,v in trm.items()},**{"val_"+k:v for k,v in vm.items()}}
            history.append(row)
            # Append-only per-epoch checkpoint/log; no overwrite of old experiments.
            save(output/"checkpoints"/f"epoch_{epoch:04d}.json",row)
            monitor_call(tracker.epoch,device,row,best,best_epoch)
            print(name,"epoch",epoch,"train",trm["loss"],"val",vm["loss"],flush=True)
            if s["patience"] and bad>=s["patience"]:break
        common={"schema_version":1,"kind":"inference","output_space":SPACE,"config":c,"model_config":model_config,
            "best_val_loss":best,"best_epoch":best_epoch,"cache_ids":provenance["cache_ids"],
            "image_contract":xm["contract"],"audio_contract":ac,"train_mean":torch.from_numpy(mean),
            "synthetic":bool(ym.get("synthetic",False)),"dataset":"MUSE-VA","museva_schema":SCHEMA,
            "dataset_fingerprint":dataset["fingerprint"],"teacher_space":"musiccoca_audio_raw",
            "teacher_policy":POLICY,"torch_version":str(torch.__version__),"wandb":tracker.snapshot()}
        save_checkpoint(output/"last.pt",{**common,"epoch":epoch,"state_dict":{k:v.detach().cpu().clone() for k,v in model.state_dict().items()}})
        save_checkpoint(output/"best.pt",{**common,"epoch":best_epoch,"state_dict":best_state})
        save(output/"history.json",history);table(output/"history.csv",history)
        complete=True
    finally:monitor_call(tracker.finish,device,failed=not complete)
    save(output/"summary.json",{"status":"complete","best_epoch":best_epoch,"last_epoch":epoch,"best_val_loss":best,
        "epoch_seconds":sum(r["seconds"] for r in history),"best_sha256":digest(output/"best.pt"),
        "wandb_status":tracker.state["status"],"wandb_errors":tracker.state["errors"]})


def evaluate_audio(dataset, phase1, cache, root, legacy, device="cpu", shuffle_seed=42):
    from .museva_audio_metrics import retrieval, describe_embeddings
    from .direct_text_metrics import embedding_metrics, shuffled_indices
    y,ym=open_audio_cache(dataset,cache)
    tr=np.array([r["split"]=="train" for r in dataset["rows"]]);mean=y[tr].astype(np.float64).mean(0).astype(np.float32)
    models={};contracts={}
    for kind in ("clip","imagebind"):
        x,xm=image_features(dataset,phase1,kind)
        for label,path in ((kind,Path(root)/kind/"best.pt"),("old_"+kind,Path(legacy[kind]))):
            p=ProjectionPredictor(path,device)
            if label.startswith("old_"):check_legacy(p.checkpoint,xm["contract"],ym["assets"])
            elif (p.checkpoint.get("museva_schema")!=SCHEMA or p.checkpoint.get("dataset_fingerprint")!=dataset["fingerprint"] or
                  p.checkpoint["cache_ids"]!={"image":xm["fingerprint"],"audio":ym["fingerprint"]} or
                  not np.array_equal(p.checkpoint["train_mean"].numpy(),mean)):
                raise ValueError("MUSE-VA Audio checkpoint/cache/Train mean mismatch")
            # Old models evaluated on Val only; no unnecessary cross-domain Train fit.
            indices=np.flatnonzero(~tr) if label.startswith("old_") else np.arange(len(y))
            result=np.concatenate([p.predict_features(x[indices[i:i+64]],xm["contract"],"as_trained") for i in range(0,len(indices),64)])
            models[label]=(indices,result)
            contracts[label]={"path":str(path.resolve()),"sha256":digest(path),"epoch":p.checkpoint["epoch"],
                              "image_contract":p.checkpoint["image_contract"],"audio_contract":p.checkpoint["audio_contract"]}
            del p
    output=Path(root)/"evaluation/embedding";output.mkdir(parents=True,exist_ok=False)
    metrics={"schema":SCHEMA,"space":SPACE,"normalization":"raw","dataset_fingerprint":dataset["fingerprint"],
             "teacher_cache_fingerprint":ym["fingerprint"],"checkpoints":contracts,"splits":{}}
    for split in ("train","val"):
        ids=np.flatnonzero(tr if split=="train" else ~tr);rows=[{**dataset["rows"][i],"audio_key":ym["audio_sha256"][i]} for i in ids]
        teacher=y[ids];conditions={"oracle":teacher,"mean_audio":np.broadcast_to(mean,teacher.shape).copy()}
        for label,(idx,pred) in models.items():
            if label.startswith("old_"):
                if split=="val":conditions[label]=pred
            else:conditions[label]=pred[ids]
        if split=="val":
            perm=shuffled_indices(rows,shuffle_seed)
            save(output/"val_shuffle.json",{"seed":shuffle_seed,"indices":perm.tolist(),"group_disjoint":True})
            for kind in ("clip","imagebind"):conditions[kind+"_shuffled"]=conditions[kind][perm]
        save(output/(split+"_rows.json"),rows);metrics["splits"][split]={}
        for label,pred in conditions.items():
            file=output/f"{split}_{label}__audio_raw.npy";array(file,pred)
            metrics["splits"][split][label]={"embedding":embedding_metrics(pred,teacher,mean),
                "distribution":describe_embeddings(pred),"retrieval":retrieval(pred,teacher,rows),
                "array":file.name,"array_sha256":digest(file),"space":SPACE,"normalization":"raw"}
    save(output/"metrics.json",metrics)
    return metrics
