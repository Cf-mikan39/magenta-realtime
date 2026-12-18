"""User-run Contrastive ablation. Preparation must use --dry-run exclusively."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from projection.config import resolve_config
from scripts import art2mus_loss_ablation as base
from scripts.art2mus_postval import CACHES, TRAIN, read, save, table, digest
from scripts.art2mus_train_eval import samples

CONDITIONS = {0.: ('C0', 'ctr0'), .01: ('C1', 'ctr001'), .05: ('C2', 'ctr005'), .1: ('C3', 'ctr01')}
DEFAULT_ROOT = REPO / 'outputs/projection/art2mus_contrastive_ablation_01'
DEFAULT_REPORT = REPO / 'docs/art2mus_contrastive_ablation_results_20261110.md'


def guard_output(path):
    path = base.guard_output(path)
    for name in ('art2mus_loss_ablation_01', 'art2mus_loss_ablation_preparation_01',
                 'art2mus_contrastive_ablation_preparation_01'):
        old = REPO / 'outputs/projection' / name
        if path == old or old in path.parents or path in old.parents:
            raise ValueError('Output overlaps protected artifacts: ' + str(old))
    return path


def checked_config(path, weight):
    config = base.checked_config(path, .1)
    reference = resolve_config(REPO / 'projection/configs/contrastive_ablation/art2mus_ctr0.json')['contrastive']
    expected = dict(resolve_config()['contrastive'], weight=weight, gradient_diagnostics=True,
                    temperature=reference['temperature'])
    if config['contrastive'] != expected:
        raise ValueError('Only contrastive weight may differ; temperature must match C0 and positive mode is fixed')
    old_groups = {read(p)['wandb']['group'] for p in (REPO / 'projection/configs/loss_ablation').glob('*.json')}
    if config['wandb']['group'] in old_groups:
        raise ValueError('Use a new Contrastive W&B group')
    return config


def preflight(args, weight, training=True):
    from projection.cache import paired_caches
    from projection.contrastive import KnownPairs
    identifier, key = CONDITIONS[weight]
    file = (args.config or REPO / f'projection/configs/contrastive_ablation/art2mus_{key}.json').resolve()
    config = checked_config(file, weight)
    root = args.run_root.resolve() / key
    guard_output(root if training else root / 'evaluation')
    ids = base.lr.launcher.cache_ids(args.cache_root.resolve(), list(base.lr.MODELS))
    checks = {}
    for encoder, model in base.lr.MODELS.items():
        image, audio = paired_caches(args.cache_root / (encoder + '_cache'), args.cache_root / 'audio_cache')
        if ids[encoder] != read(TRAIN / model / 'provenance.json')['cache_ids']:
            raise ValueError('Cache identity differs from original main training')
        dim = {'clip': 512, 'imagebind': 1024}[encoder]
        if image.manifest['contract']['dimension'] != dim or audio.manifest['contract']['normalization'] != 'raw':
            raise ValueError('Image dimension or raw teacher mismatch')
        checks[encoder] = {}
        for split in ('train', 'val'):
            graph = KnownPairs.from_caches(image, audio, split)
            checks[encoder][split] = graph.summary()
            for pair in [p for p in image.pairs if p.split == split][:8]:
                if (image.image(pair.pair_id).shape != (dim,) or audio.audio(pair.pair_id).shape != (768,) or
                    audio.manifest['refs'][pair.pair_id]['pooling'] != 'mean'):
                    raise ValueError('Invalid cached image/raw mean teacher')
    gpu = base.lr.gpu_status(args.device) if training else {'device': 'cpu', 'ready': True}
    plan = {'experiment_id': identifier, 'condition': key, 'contrastive_weight': weight,
            'config': str(file), 'config_sha256': digest(file), 'settings': config,
            'training_root': str(root), 'cache_ids': ids, 'cache_checks': checks, 'gpu': gpu,
            'fresh_initialization': True, 'resume': None, 'reference_loss': 'MSE + 0.1*(1-cosine)',
            'best_selection': 'own native weighted Validation loss; no reference/retrieval reselection',
            'wandb_names': [config['wandb']['name'] + '_' + m for m in base.lr.MODELS.values()],
            'wandb_group': config['wandb']['group'], 'test_features_read': 0, 'test_evaluation': False,
            'source_sha256': {str(p.relative_to(REPO)): digest(p) for p in
                (Path(__file__), REPO/'projection/contrastive.py', REPO/'projection/training.py',
                 REPO/'projection/config.py', REPO/'projection/tracking.py')}}
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if not gpu['ready']:
        raise RuntimeError('CUDA preflight failed: ' + gpu.get('reason', 'not ready'))
    return plan


def write_training_completion(root, plan):
    records = {}
    for encoder, model in base.lr.MODELS.items():
        folder = root / model
        summary, config, provenance = (read(folder / name) for name in ('summary.json', 'config.json', 'provenance.json'))
        history = samples(folder / 'history.csv')
        if (summary['status'] != 'complete' or len(history) != summary['last_epoch'] or
            provenance['resume_from'] is not None or provenance['cache_ids'] != plan['cache_ids'][encoder] or
            base.comparable_config(config) != base.comparable_config(plan['settings']) or
            config['contrastive'] != plan['settings']['contrastive']):
            raise ValueError('Training incomplete, resumed or settings changed: ' + model)
        best = int(min(history, key=lambda r: float(r['val_loss']))['epoch'])
        if best != summary['best_epoch']:
            raise ValueError('Best differs from native weighted Validation minimum')
        seconds = 0.; rows = []; gradients = []
        steps = math.ceil(7997 / config['training']['batch_size'])
        for r in history:
            epoch = int(r['epoch']); seconds += float(r['seconds'])
            row = {'epoch': epoch, 'learning_rate': float(r['learning_rate']),
                   'optimizer_steps': epoch * steps, 'epoch_seconds': float(r['seconds']),
                   'cumulative_epoch_seconds': seconds, 'best_epoch': best,
                   'early_stopping_epoch': summary['last_epoch'] if summary['last_epoch'] < config['training']['epochs'] else None}
            for split in ('train', 'val'):
                mse, cos, ctr = (float(r[split + '_' + k]) for k in ('mse', 'cosine_loss', 'contrastive_loss'))
                if abs(mse + .1 * cos + plan['contrastive_weight'] * ctr - float(r[split + '_loss'])) > 3e-6:
                    raise ValueError('Native loss components inconsistent')
                row.update({split + '_mse': mse, split + '_cosine_loss': cos, split + '_contrastive_loss': ctr,
                            split + '_weighted_cosine': .1 * cos,
                            split + '_weighted_contrastive': plan['contrastive_weight'] * ctr,
                            split + '_weighted_total_loss': float(r[split + '_loss']),
                            split + '_reference_loss': mse + .1 * cos})
            rows.append(row)
            gradients.append({'epoch': epoch, **{k[6:]: float(v) for k, v in r.items() if k.startswith('train_gradient_')}})
        table(folder / 'loss_components.csv', rows)
        table(folder / 'gradient_diagnostics.csv', gradients)
        names = ('best.pt', 'summary.json', 'history.csv', 'config.json', 'provenance.json',
                 'contrastive_diagnostics.json', 'loss_components.csv', 'gradient_diagnostics.csv')
        records[model] = {'best_epoch': best, 'last_epoch': summary['last_epoch'],
                          'reference_min_epoch_diagnostic_only': min(rows, key=lambda r: r['val_reference_loss'])['epoch'],
                          'optimizer_updates': steps * summary['last_epoch'], 'epoch_seconds_sum': seconds,
                          'hashes': {name: digest(folder / name) for name in names}}
    save(root / 'training_complete.json', {'status': 'complete', 'contrastive_weight': plan['contrastive_weight'],
         'cosine_weight': .1, 'models': records, 'preflight': plan, 'fresh_initialization': True})


def validate_training(root, weight):
    marker = base.validate_training(root, .1)
    if marker['contrastive_weight'] != weight or not marker['fresh_initialization']:
        raise ValueError('Wrong Contrastive weight or initialization in completed training')
    return marker


def train_one(args, plan):
    base.lr.launcher.run(base.training_arguments(args, Path(plan['config']), Path(plan['training_root']), args.dry_run))
    if not args.dry_run:
        write_training_completion(Path(plan['training_root']), plan)


def evaluate_one(args, weight, plan):
    root = Path(plan['training_root'])
    if not args.dry_run:
        validate_training(root, weight)
    base.detail.run(root, args.cache_root.resolve(), root / 'evaluation', args.dry_run)
    if not args.dry_run:
        from scripts.art2mus_contrastive_report import augment_evaluation
        augment_evaluation(root, weight)
        validate_training(root, weight)


def planned_batch(args):
    command = [sys.executable, '-B', str(Path(__file__).resolve())]
    common = ['--run-root', str(args.run_root.resolve()), '--cache-root', str(args.cache_root.resolve()),
              '--device', args.device, '--report', str(args.report.resolve())]
    result = []
    for phase in ('preflight', 'train', 'evaluate'):
        for weight, (_, key) in CONDITIONS.items():
            stage = 'train' if phase == 'preflight' else phase
            result.append((phase + '_' + key, command + [str(weight), '--stage', stage, *common] +
                           (['--dry-run'] if phase == 'preflight' else [])))
    result.append(('compare', command + ['--stage', 'compare', *common]))
    return result


def batch(args):
    if args.config is not None:
        raise ValueError('--config is for individual conditions only')
    if args.stage in ('all', 'train'):
        names = []
        for weight, (_, key) in CONDITIONS.items():
            cfg = checked_config(REPO / f'projection/configs/contrastive_ablation/art2mus_{key}.json', weight)
            names.extend(cfg['wandb']['name'] + '_' + m for m in base.lr.MODELS.values())
        if len(set(names)) != 8:
            raise ValueError('All eight W&B run names must differ')
    stages = planned_batch(args)
    if args.stage == 'train': stages = [s for s in stages if s[0].startswith(('preflight_', 'train_'))]
    elif args.stage == 'evaluate': stages = [s for s in stages if s[0].startswith('evaluate_')]
    elif args.stage == 'compare': stages = [stages[-1]]
    if args.dry_run:
        if args.stage != 'compare':
            for weight in CONDITIONS:
                plan = preflight(args, weight, args.stage in ('all', 'train'))
                if args.stage in ('all', 'train'): train_one(args, plan)
                if args.stage in ('all', 'evaluate'): evaluate_one(args, weight, plan)
        if args.report.exists(): raise ValueError('Report exists; choose --report')
        print(json.dumps({'pipeline_commands': stages, 'execution': 'DRY RUN ONLY', 'training_runs_planned': 8,
                          'evaluation_splits': ['train', 'val'], 'test_features_read': 0}, indent=2))
        return
    root = args.run_root.resolve()
    if args.stage in ('all', 'train'):
        guard_output(root)
        if args.report.exists(): raise ValueError('Report exists; choose --report')
        root.mkdir(parents=True, exist_ok=False)
    elif not root.is_dir(): raise ValueError('Training root missing')
    start = datetime.now(timezone.utc).isoformat(); name = 'not_started'
    try:
        for name, command in stages:
            base.run_logged(root, name, command)
    except Exception:
        save(root / f'pipeline_{args.stage}_failed.json', {'status': 'failed', 'stage': name,
             'started_utc': start, 'ended_utc': datetime.now(timezone.utc).isoformat()})
        raise
    save(root / f'pipeline_{args.stage}_complete.json', {'status': 'complete', 'started_utc': start,
         'ended_utc': datetime.now(timezone.utc).isoformat(), 'commands': stages})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('weight', nargs='?', type=float, choices=list(CONDITIONS))
    p.add_argument('--batch', action='store_true')
    p.add_argument('--stage', choices=('all', 'train', 'evaluate', 'compare'))
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--run-root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--cache-root', type=Path, default=CACHES)
    p.add_argument('--config', type=Path)
    p.add_argument('--report', type=Path, default=DEFAULT_REPORT)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args(argv)
    args.stage = args.stage or ('all' if args.batch else 'train')
    try:
        if args.batch:
            if args.weight is not None: p.error('Batch includes all four weights')
            batch(args)
        elif args.stage == 'compare':
            from scripts.art2mus_contrastive_report import compare
            compare(args.run_root.resolve(), args.report.resolve(), args.dry_run)
        else:
            if args.weight is None or args.stage == 'all': p.error('Specify weight and train/evaluate, or --batch')
            plan = preflight(args, args.weight, args.stage == 'train')
            if args.stage == 'train': train_one(args, plan)
            else: evaluate_one(args, args.weight, plan)
    except (ValueError, RuntimeError, OSError) as exc:
        p.exit(1, 'error: ' + str(exc) + '\n')
    return 0


if __name__ == '__main__': raise SystemExit(main())
