"""User-run LR ablation launcher. --dry-run never trains, evaluates or contacts W&B."""
import argparse
from copy import deepcopy
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from projection.config import resolve_config, model_path
from scripts import art2mus_projection_train as launcher
from scripts.art2mus_postval import CACHES, TRAIN, digest, read, save, table

BASE_CONFIG=REPO/'projection/configs/art2mus_raw.json'
CONDITIONS={'1e-4':('LR-A0','lr1e4',1e-4),'3e-4':('LR-A1','lr3e4',3e-4),'1e-3':('LR-A2','lr1e3',1e-3)}
MODELS={'clip':'P-A1','imagebind':'P-A2'}
DEFAULT_ROOT=REPO/'outputs/projection/art2mus_lr_ablation_01'


def protected_output(path):
    path=Path(path).resolve()
    for old in (CACHES,TRAIN,REPO/'outputs/projection/art2mus_train_eval_01',
                REPO/'outputs/projection/art2mus_diagnostics_01',REPO/'outputs/projection/art2mus_postval_01'):
        if path==old or old in path.parents or path in old.parents:
            raise ValueError(f'Output overlaps protected artifacts: {old}')
    if path.exists():
        raise ValueError(f'Output already exists; preserve it and use a new --run-root/--eval-dir: {path}')
    return path


def core_config(config):
    value={k:deepcopy(config[k]) for k in ('target_normalization','training_output_normalization','projection','loss','training')}
    value['training'].pop('learning_rate')
    return value


def checked_config(path,lr):
    config=resolve_config(path);base=resolve_config(BASE_CONFIG)
    if core_config(config)!=core_config(base) or config['training']['learning_rate']!=lr or config['image_encoder'] is not None:
        raise ValueError('Only learning rate and W&B identity may differ from the original main configuration')
    for model in MODELS.values():
        trained=resolve_config(TRAIN/model/'config.json')
        if core_config(config)!=core_config(trained):
            raise ValueError(f'Training settings differ from saved main run {model}')
    for name in ('clip','imagebind','musiccoca'):
        if base['models'][name] is None:
            if config['models'][name] is not None:
                raise ValueError('Audio resource configuration changed')
        else:
            actual=model_path(config,name,path)
            if actual!=model_path(base,name,BASE_CONFIG) or not actual.exists():
                raise ValueError(f'Model path changed or missing: {name}')
    tracking=config['wandb']
    if (tracking['resume']!='new' or not tracking['name'] or not tracking['group'] or
        tracking['name']==base['wandb']['name'] or tracking['group']==base['wandb']['group']):
        raise ValueError('Ablation requires new W&B names/group and resume=new')
    return config


def gpu_probe(device):
    import torch
    from projection.common import checked_device
    result={'device':device,'torch_version':str(torch.__version__),'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
            'cuda_available':torch.cuda.is_available(),'device_count':torch.cuda.device_count(),'ready':False}
    try:
        if not device.startswith('cuda:') or not device.split(':',1)[1].isdigit():
            raise ValueError('Training requires explicit cuda:N; CPU fallback is disabled')
        index=int(device.split(':',1)[1])
        if not result['cuda_available'] or index>=result['device_count']:
            raise RuntimeError('CUDA unavailable or requested logical GPU index absent in this PyTorch environment')
        checked_device(device)  # Original all-GPU other-process safety check.
        result.update(ready=True,name=torch.cuda.get_device_name(index),
                      total_memory_bytes=torch.cuda.get_device_properties(index).total_memory)
    except (RuntimeError,ValueError,OSError) as exc:
        result['reason']=str(exc)
    return result


def gpu_status(device):
    # CUDA property queries can retain a context. Release the probe process
    # before the real trainer applies its unchanged other-process GPU guard.
    import json
    result=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--gpu-probe',device],
                          capture_output=True,text=True,timeout=30,check=False)
    if result.returncode:
        return {'device':device,'ready':False,'reason':'CUDA probe subprocess failed: '+result.stderr.strip()}
    return json.loads(result.stdout)


def preflight(args):
    identifier,key,lr=CONDITIONS[args.lr]
    config_file=(args.config or REPO/f'projection/configs/lr_ablation/art2mus_{key}.json').resolve()
    config=checked_config(config_file,lr)
    selected=list(MODELS) if args.model=='both' else [args.model]
    caches=args.cache_root.resolve()
    identifiers=launcher.cache_ids(caches,selected)
    from projection.cache import paired_caches
    inspected={}
    for encoder in selected:
        image,audio=paired_caches(caches/(encoder+'_cache'),caches/'audio_cache')
        if identifiers[encoder]!=read(TRAIN/MODELS[encoder]/'provenance.json')['cache_ids']:
            raise ValueError('Cache identity differs from the original main training')
        dim={'clip':512,'imagebind':1024}[encoder]
        if image.manifest['contract']['dimension']!=dim or audio.manifest['contract']['normalization']!='raw':
            raise ValueError('Wrong image dimension or teacher normalization')
        counts={}
        for split in ('train','val'):
            pairs=[p for p in image.pairs if p.split==split]
            for pair in pairs[:8]:
                if image.image(pair.pair_id).shape!=(dim,) or audio.audio(pair.pair_id).shape!=(768,):
                    raise ValueError('Cached feature dimension mismatch')
                if audio.manifest['refs'][pair.pair_id]['pooling']!='mean':
                    raise ValueError('Expected raw mean teacher')
            counts[split]=len(pairs)
        inspected[encoder]={'input_dim':dim,'output_dim':768,'counts':counts,
                            'sha_verified_samples_per_split':8,'test_features_read':0}
    root=args.run_root.resolve()/key
    if args.stage=='train':
        protected_output(root)
        gpu=gpu_status(args.device)
    else:
        gpu={'device':'cpu','note':'post-training evaluation is CPU; no CUDA fallback or training'}
        protected_output(args.eval_dir.resolve() if args.eval_dir else root/'evaluation')
    plan={'experiment_id':identifier,'condition':key,'learning_rate':lr,'config':str(config_file),
          'config_sha256':digest(config_file),'config_settings':config,'training_root':str(root),
          'cache_root':str(caches),'cache_ids':identifiers,'cache_checks':inspected,'gpu':gpu,
          'fresh_initialization':True,'resume':None,'scheduler':None,'best_selection':'strictly lowest Val total loss',
          'shuffle':'DataLoader shuffle=True; per-epoch generator seed42+epoch',
          'optimizer_steps_per_full_epoch':math.ceil(7997/config['training']['batch_size']),
          'wandb_run_names':[config['wandb']['name']+'_'+MODELS[e] for e in selected],
          'wandb_group':config['wandb']['group'],'test_evaluation':False,'dry_run':args.dry_run}
    return plan


def launch(args,plan):
    if args.dry_run:
        # Calling the original launcher only in its existing no-execution mode.
        launcher.run(SimpleNamespace(config=Path(plan['config']),run_dir=Path(plan['training_root']),
            cache_root=args.cache_root,model=args.model,resume=None,device=args.device,dry_run=True,stage='train',split='val'))
        return
    if not plan['gpu']['ready']:
        raise RuntimeError('GPU preflight failed: '+plan['gpu'].get('reason','unavailable'))
    launcher.run(SimpleNamespace(config=Path(plan['config']),run_dir=Path(plan['training_root']),
        cache_root=args.cache_root,model=args.model,resume=None,device=args.device,dry_run=False,stage='train',split='val'))
    root=Path(plan['training_root'])
    save(root/'ablation_preflight.json',plan)
    from scripts.art2mus_train_eval import samples
    for encoder in (list(MODELS) if args.model=='both' else [args.model]):
        model=MODELS[encoder];rows=samples(root/model/'history.csv');count=plan['optimizer_steps_per_full_epoch']
        seconds=0.;steps=[]
        for row in rows:
            seconds+=float(row['seconds'])
            steps.append({'epoch':int(row['epoch']),'optimizer_updates':count*int(row['epoch']),
                          'epoch_seconds':float(row['seconds']),'cumulative_epoch_seconds':seconds})
        table(root/model/'optimizer_steps.csv',steps)
        save(root/model/'ablation_summary.json',{'condition':plan['condition'],'learning_rate':plan['learning_rate'],
            'seed':plan['config_settings']['training']['seed'],'optimizer_updates':steps[-1]['optimizer_updates'],
            'epoch_seconds_sum':seconds,'best_checkpoint':str(root/model/'best.pt'),
            'best_checkpoint_sha256':digest(root/model/'best.pt'),**read(root/model/'summary.json')})


def main(argv=None):
    import json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lr',nargs='?',choices=list(CONDITIONS))
    parser.add_argument('--stage',choices=('train','evaluate','compare'),default='train')
    parser.add_argument('--model',choices=('both','clip','imagebind'),default='both')
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--config',type=Path)
    parser.add_argument('--run-root',type=Path,default=DEFAULT_ROOT)
    parser.add_argument('--cache-root',type=Path,default=CACHES)
    parser.add_argument('--eval-dir',type=Path)
    parser.add_argument('--dry-run',action='store_true',help='No training/evaluation/optimizer/epochs/output files/W&B; print config/cache/GPU checks and commands')
    args=parser.parse_args(argv)
    try:
        if args.stage=='compare':
            from scripts.art2mus_lr_evaluate import compare
            compare(args.run_root.resolve(),args.dry_run)
            return 0
        if not args.lr:
            parser.error('Specify learning rate: 1e-4, 3e-4 or 1e-3')
        plan=preflight(args)
        print(json.dumps(plan,indent=2,ensure_ascii=False),flush=True)
        if args.stage=='train':
            launch(args,plan)
        else:
            if args.model!='both':
                raise ValueError('Detailed evaluation requires both trained models')
            from scripts.art2mus_lr_evaluate import run
            run(Path(plan['training_root']),args.cache_root.resolve(),
                args.eval_dir.resolve() if args.eval_dir else Path(plan['training_root'])/'evaluation',args.dry_run)
    except (ValueError,RuntimeError,OSError) as exc:
        parser.exit(1,'error: '+str(exc)+'\n')
    return 0


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--gpu-probe':
        import json
        print(json.dumps(gpu_probe(sys.argv[2])))
    else:
        raise SystemExit(main())
