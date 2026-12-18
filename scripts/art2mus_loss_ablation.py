"""Loss-weight experiment launcher. Preparation uses --dry-run exclusively.

The user-run batch defaults to six fresh trainings, then Train/Val evaluation
and comparison. Training loops, losses, GPU guards and RVQ are reused unchanged.
"""
import argparse
from copy import deepcopy
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from projection.config import resolve_config,model_path
from scripts import art2mus_lr_ablation as lr
from scripts import art2mus_lr_evaluate as detail
from scripts.art2mus_postval import CACHES,TRAIN,read,save,table,digest
from scripts.art2mus_train_eval import samples

CONDITIONS={.1:('L-A0','cos01'),.5:('L-A1','cos05'),1.:('L-A2','cos10')}
DEFAULT_ROOT=REPO/'outputs/projection/art2mus_loss_ablation_01'
DEFAULT_REPORT=REPO/'docs/art2mus_loss_ablation_results_20261110.md'


def guard_output(path):
    path=lr.protected_output(path)
    for name in ('art2mus_lr_ablation_01','art2mus_lr_ablation_summary_01','art2mus_lr_ablation_preparation_01'):
        old=REPO/'outputs/projection'/name
        if old==path or old in path.parents or path in old.parents:
            raise ValueError(f'Output overlaps existing LR artifacts: {old}')
    return path


def comparable_config(config):
    value={key:deepcopy(config[key]) for key in ('training','projection','loss','target_normalization','training_output_normalization')}
    value['loss'].pop('cosine_weight')
    return value


def checked_config(path,weight):
    config=resolve_config(path);base=resolve_config(lr.BASE_CONFIG)
    if comparable_config(config)!=comparable_config(base) or config['loss']['cosine_weight']!=weight or config['image_encoder'] is not None:
        raise ValueError('Only Cosine loss weight and experiment tracking identity may change')
    for model in lr.MODELS.values():
        if comparable_config(config)!=comparable_config(resolve_config(TRAIN/model/'config.json')):
            raise ValueError('Settings differ from original main training')
    for name in ('clip','imagebind','musiccoca'):
        if base['models'][name] is None:
            if config['models'][name] is not None:raise ValueError('Teacher model path changed')
        elif model_path(config,name,path)!=model_path(base,name,lr.BASE_CONFIG) or not model_path(config,name,path).exists():
            raise ValueError('Model path changed or missing: '+name)
    old_names=set();old_groups=set()
    for file in [lr.BASE_CONFIG,*list((REPO/'projection/configs/lr_ablation').glob('*.json'))]:
        w=read(file)['wandb'];old_names.add(w['name']);old_groups.add(w['group'])
    w=config['wandb']
    if w['resume']!='new' or not w['name'] or not w['group'] or w['name'] in old_names or w['group'] in old_groups:
        raise ValueError('Use a new Loss-ablation W&B name/group and resume=new')
    return config


def training_arguments(args,config,root,dry_run):
    return SimpleNamespace(config=config,run_dir=root,cache_root=args.cache_root.resolve(),
        model='both',resume=None,device=args.device,dry_run=dry_run,stage='train',split='val')


def preflight(args,weight,training=True):
    identifier,key=CONDITIONS[weight]
    file=(args.config or REPO/f'projection/configs/loss_ablation/art2mus_{key}.json').resolve()
    config=checked_config(file,weight);root=args.run_root.resolve()/key
    if training:guard_output(root)
    else:guard_output(root/'evaluation')
    ids=lr.launcher.cache_ids(args.cache_root.resolve(),list(lr.MODELS))
    from projection.cache import paired_caches
    checks={}
    for encoder,model in lr.MODELS.items():
        image,audio=paired_caches(args.cache_root/(encoder+'_cache'),args.cache_root/'audio_cache')
        if ids[encoder]!=read(TRAIN/model/'provenance.json')['cache_ids']:
            raise ValueError('Different cache identity')
        dim={'clip':512,'imagebind':1024}[encoder]
        if image.manifest['contract']['dimension']!=dim or audio.manifest['contract']['normalization']!='raw':
            raise ValueError('Wrong image dimension or teacher normalization')
        for split in ('train','val'):
            for pair in [p for p in image.pairs if p.split==split][:8]:
                if image.image(pair.pair_id).shape!=(dim,) or audio.audio(pair.pair_id).shape!=(768,) or audio.manifest['refs'][pair.pair_id]['pooling']!='mean':
                    raise ValueError('Invalid cached image/raw mean teacher')
        checks[encoder]={'input_dim':dim,'output_dim':768,'train':7997,'val':1000,'hash_checked_per_split':8}
    gpu=lr.gpu_status(args.device) if training else {'device':'cpu','ready':True}
    plan={'experiment_id':identifier,'condition':key,'cosine_weight':weight,'config':str(file),'config_sha256':digest(file),
        'settings':config,'training_root':str(root),'cache_ids':ids,'cache_checks':checks,'gpu':gpu,
        'fresh_initialization':True,'resume':None,'reference_loss':'MSE + 0.1 * cosine_loss',
        'best_selection':'minimum Validation weighted total loss WITHIN this run; no reference-loss reselection',
        'wandb_names':[config['wandb']['name']+'_'+m for m in lr.MODELS.values()],
        'wandb_group':config['wandb']['group'],'test_features_read':0,'test_evaluation':False}
    print(json.dumps(plan,ensure_ascii=False,indent=2),flush=True)
    if not gpu['ready']:raise RuntimeError('CUDA preflight failed: '+gpu.get('reason','not ready'))
    return plan


def write_training_completion(root,plan):
    model_records={}
    for encoder,model in lr.MODELS.items():
        folder=root/model;s=read(folder/'summary.json');h=samples(folder/'history.csv')
        if s['status']!='complete' or len(h)!=s['last_epoch'] or not (folder/'best.pt').is_file():
            raise ValueError('Training incomplete: '+model)
        config=read(folder/'config.json');provenance=read(folder/'provenance.json')
        if comparable_config(config)!=comparable_config(plan['settings']) or config['loss']!=plan['settings']['loss'] or provenance['resume_from'] is not None:
            raise ValueError('Training settings changed or resumed')
        if provenance['cache_ids']!=plan['cache_ids'][encoder]:raise ValueError('Training used different caches')
        best=int(min(h,key=lambda r:float(r['val_loss']))['epoch'])
        if best!=s['best_epoch']:raise ValueError('Best selection differs from weighted Val loss')
        step=math.ceil(7997/config['training']['batch_size']);seconds=0.;components=[];lowest=float('inf');running_best=0
        for r in h:
            epoch=int(r['epoch']);seconds+=float(r['seconds'])
            if float(r['val_loss'])<lowest:lowest=float(r['val_loss']);running_best=epoch
            row={'epoch':epoch,'learning_rate':float(r['learning_rate']),'cosine_weight':plan['cosine_weight'],
                 'optimizer_updates':step*epoch,'epoch_seconds':float(r['seconds']),'cumulative_epoch_seconds':seconds,
                 'best_epoch_so_far':running_best,'early_stopping_epoch':s['last_epoch'] if s['last_epoch']<config['training']['epochs'] else None}
            for split in ('train','val'):
                mse=float(r[split+'_mse']);cos=float(r[split+'_cosine_loss']);weighted=mse+plan['cosine_weight']*cos
                if abs(weighted-float(r[split+'_loss']))>2e-6:raise ValueError('Logged loss components inconsistent')
                row.update({split+'_mse':mse,split+'_cosine_loss':cos,split+'_mse_contribution':mse,
                    split+'_cosine_contribution':plan['cosine_weight']*cos,
                    split+'_weighted_total_loss':float(r[split+'_loss']),split+'_reference_loss':mse+.1*cos})
            components.append(row)
        table(folder/'loss_components.csv',components)
        model_records[model]={'best_epoch':best,'last_epoch':s['last_epoch'],'optimizer_updates':step*s['last_epoch'],
            'best_optimizer_updates':step*best,'epoch_seconds_sum':seconds,
            'hashes':{f:digest(folder/f) for f in ('best.pt','summary.json','history.csv','config.json','provenance.json')}}
    save(root/'training_complete.json',{'status':'complete','cosine_weight':plan['cosine_weight'],'models':model_records,
        'preflight':plan,'fresh_initialization':True})


def validate_training(root,weight):
    path=root/'training_complete.json'
    if not path.is_file():raise ValueError('Training completion marker missing; evaluation refused: '+str(root))
    marker=read(path)
    if marker['status']!='complete' or marker['cosine_weight']!=weight or set(marker['models'])!=set(lr.MODELS.values()):
        raise ValueError('Incomplete/wrong training marker')
    for model,record in marker['models'].items():
        for file,sha in record['hashes'].items():
            if digest(root/model/file)!=sha:raise ValueError('Completed training artifact changed: '+model+'/'+file)
        summary=read(root/model/'summary.json')
        if summary['status']!='complete' or summary['best_epoch']!=record['best_epoch']:
            raise ValueError('Training summary mismatch')
    return marker


def train_one(args,plan):
    root=Path(plan['training_root'])
    # Same original launcher, no new optimizer or training implementation.
    lr.launcher.run(training_arguments(args,Path(plan['config']),root,args.dry_run))
    if not args.dry_run:write_training_completion(root,plan)


def evaluate_one(args,weight,plan):
    root=Path(plan['training_root']);out=root/'evaluation'
    if not args.dry_run:validate_training(root,weight)
    detail.run(root,args.cache_root.resolve(),out,dry_run=args.dry_run)
    if not args.dry_run:
        from scripts.art2mus_loss_report import augment_evaluation
        augment_evaluation(out,weight)
        validate_training(root,weight)


def planned_batch(args):
    base=[sys.executable,'-B',str(Path(__file__).resolve())]
    common=['--run-root',str(args.run_root.resolve()),'--cache-root',str(args.cache_root.resolve()),'--device',args.device,
            '--report',str(args.report.resolve())]
    result=[]
    for phase in ('preflight','train','evaluate'):
        for weight in CONDITIONS:
            stage='train' if phase=='preflight' else phase
            cmd=base+[str(weight),'--stage',stage,*common]
            if phase=='preflight':cmd+=['--dry-run']
            result.append((phase+'_'+CONDITIONS[weight][1],cmd))
    result.append(('compare',base+['--stage','compare',*common]))
    return result


def run_logged(root,name,command):
    folder=root/'pipeline_logs';folder.mkdir(exist_ok=True)
    record={'command':list(map(str,command)),'cwd':str(REPO),'started_utc':datetime.now(timezone.utc).isoformat(),'status':'running'}
    print('START',name,flush=True)
    try:
        with (folder/(name+'.log')).open('x') as log:
            result=subprocess.run(command,cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
        record.update(returncode=result.returncode,status='complete' if result.returncode==0 else 'failed')
    except Exception as exc:
        record.update(returncode=None,status='failed',error_type=type(exc).__name__)
        raise
    finally:
        record['ended_utc']=datetime.now(timezone.utc).isoformat();save(folder/(name+'.json'),record)
    if result.returncode:raise RuntimeError(f'{name} failed; stopped before subsequent stages; see {folder/(name+".log")}')
    print('FINISH',name,flush=True)


def batch(args):
    if args.config is not None:raise ValueError('--config is for one condition; edit the three dedicated configs for batch')
    if args.stage=='compare' and args.dry_run:
        from scripts.art2mus_loss_report import compare
        compare(args.run_root.resolve(),args.report.resolve(),True)
        return
    if args.stage in ('all','train'):
        names=[]
        for weight,(_,key) in CONDITIONS.items():
            cfg=checked_config(REPO/f'projection/configs/loss_ablation/art2mus_{key}.json',weight)
            names.extend(cfg['wandb']['name']+'_'+m for m in lr.MODELS.values())
        if len(set(names))!=6:raise ValueError('All six W&B run names must be distinct')
    stages=planned_batch(args)
    if args.stage=='train':stages=[s for s in stages if s[0].startswith(('preflight_','train_'))]
    elif args.stage=='evaluate':stages=[s for s in stages if s[0].startswith('evaluate_')]
    elif args.stage=='compare':stages=[stages[-1]]
    if args.dry_run:
        # No logging/output roots and no training/evaluation subprocesses.
        for weight in CONDITIONS:
            plan=preflight(args,weight,training=args.stage in ('all','train'))
            lr.launcher.run(training_arguments(args,Path(plan['config']),Path(plan['training_root']),True))
            detail.run(Path(plan['training_root']),args.cache_root.resolve(),Path(plan['training_root'])/'evaluation',True)
        if args.report.exists():raise ValueError('Result report already exists; choose --report')
        print(json.dumps({'pipeline_commands':stages,'execution':'DRY RUN ONLY','training_runs_planned':6,
                          'evaluation_splits':['train','val'],'no_test':True},indent=2))
        return
    root=args.run_root.resolve()
    if args.stage in ('all','train'):
        guard_output(root)
        if args.report.exists():raise ValueError('Result report already exists; choose --report')
        root.mkdir(parents=True,exist_ok=False)
    elif not root.is_dir():raise ValueError('Training root missing')
    start=datetime.now(timezone.utc).isoformat()
    name='not_started'
    try:
        for name,cmd in stages:run_logged(root,name,cmd)
    except Exception:
        save(root/(f'pipeline_{args.stage}_failed.json'),{'status':'failed','stage':name,'started_utc':start,
             'ended_utc':datetime.now(timezone.utc).isoformat(),'training_not_resumed':True})
        raise
    save(root/(f'pipeline_{args.stage}_complete.json'),{'status':'complete','started_utc':start,
        'ended_utc':datetime.now(timezone.utc).isoformat(),'commands':stages})


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('weight',nargs='?',type=float,choices=list(CONDITIONS))
    p.add_argument('--batch',action='store_true')
    p.add_argument('--stage',choices=('all','train','evaluate','compare'))
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--run-root',type=Path,default=DEFAULT_ROOT)
    p.add_argument('--cache-root',type=Path,default=CACHES)
    p.add_argument('--config',type=Path)
    p.add_argument('--report',type=Path,default=DEFAULT_REPORT)
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args(argv);args.stage=args.stage or ('all' if args.batch else 'train')
    try:
        if args.batch:
            if args.weight is not None:p.error('Batch always includes all three weights')
            batch(args)
        elif args.stage=='compare':
            from scripts.art2mus_loss_report import compare
            compare(args.run_root.resolve(),args.report.resolve(),args.dry_run)
        else:
            if args.weight is None or args.stage=='all':p.error('Specify weight and stage train/evaluate, or use --batch')
            plan=preflight(args,args.weight,training=args.stage=='train')
            if args.stage=='train':train_one(args,plan)
            else:evaluate_one(args,args.weight,plan)
    except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as exc:
        p.exit(1,'error: '+str(exc)+'\n')
    return 0


if __name__=='__main__':raise SystemExit(main())
