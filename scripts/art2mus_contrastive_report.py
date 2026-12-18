"""Saved-results-only Contrastive diagnostics and post-user-run report.

No encoder/MLP inference or training. Plot worker needs NumPy/Matplotlib only.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.art2mus_postval import read, save, table, digest
from scripts.art2mus_train_eval import MODELS, SPLITS, samples
from scripts.art2mus_loss_report import result_rows, markdown_table

BASELINE = REPO / 'outputs/projection/art2mus_train_eval_01'


def unit(values):
    values = np.asarray(values, np.float64)
    norms = np.linalg.norm(values, axis=1)
    if np.any(norms <= 1e-8) or not np.isfinite(values).all():
        raise ValueError('Undefined/nonfinite direction in saved diagnostics')
    return values / norms[:, None]


def fixed_batch_loss(predicted, teachers, rows, temperature, batch_size=64):
    from projection.contrastive import KnownPairs
    graph = KnownPairs(rows, rows[0]['split'])
    total = 0.; inactive = 0
    for start in range(0, len(rows), batch_size):
        stop = min(start + batch_size, len(rows))
        first, positive = graph.batch(range(start, stop))
        mask = np.asarray(positive, bool)
        logits = (unit(predicted[start:stop]) @ unit(teachers[start:stop][first]).T) / temperature
        maximum = logits.max(axis=1)
        logz = maximum + np.log(np.exp(logits - maximum[:, None]).sum(axis=1))
        values = logz - (logits * mask).sum(axis=1) / mask.sum(axis=1)
        no_negative = mask.all(axis=1)
        values[no_negative] = 0.; inactive += int(no_negative.sum())
        total += values.sum()
    return {'contrastive_loss': float(total / len(rows)), 'batch_size': batch_size,
            'no_negative_queries': inactive, 'split': rows[0]['split'],
            'policy': 'saved eval-mode predictions; fixed pair order/partition; split-local positives; unique audio gallery'}


def similarity_distributions(predicted, rows, gallery, gallery_keys, chunk=64):
    """All unique-image/common-gallery scores, streamed into fixed histograms."""
    if len(set(gallery_keys)) != len(gallery_keys): raise ValueError('Duplicate common gallery keys')
    queries = {}; positives = {}
    for i, row in enumerate(rows):
        queries.setdefault(row['image_key'], i)
        positives.setdefault(row['image_key'], set()).add(row['audio_key'])
    gallery = unit(gallery)
    keys = list(queries)
    q = unit(np.asarray(predicted)[list(queries.values())])
    bins = np.linspace(-1., 1., 201)
    accum = {g: {'count': 0, 'sum': 0., 'sum_squared': 0., 'min': 1., 'max': -1.,
                 'histogram': np.zeros(200, np.int64)} for g in ('positive', 'unobserved_candidate')}
    for start in range(0, len(q), chunk):
        scores = np.clip(q[start:start + chunk] @ gallery.T, -1., 1.)
        mask = np.asarray([[k in positives[image] for k in gallery_keys] for image in keys[start:start + chunk]])
        for group, select in [('positive', mask), ('unobserved_candidate', ~mask)]:
            values = scores[select]; a = accum[group]
            if not len(values): continue
            a['count'] += len(values); a['sum'] += float(values.sum()); a['sum_squared'] += float(np.square(values).sum())
            a['min'] = min(a['min'], float(values.min())); a['max'] = max(a['max'], float(values.max()))
            a['histogram'] += np.histogram(values, bins=bins)[0]
    hist = []; statistics = {}
    for group, a in accum.items():
        n = a['count']; mean = a['sum'] / n if n else None
        statistics[group] = {'count': n, 'mean': mean,
            'std': float(np.sqrt(max(0., a['sum_squared'] / n - mean * mean))) if n else None,
            'min': a['min'] if n else None, 'max': a['max'] if n else None}
        hist.extend({'group': group, 'bin_lower': float(bins[i]), 'bin_upper': float(bins[i+1]),
                     'count': int(value)} for i, value in enumerate(a['histogram']))
    return statistics, hist


def augment_evaluation(training, weight):
    evaluation = training / 'evaluation'
    if read(evaluation / 'complete.json')['status'] != 'complete': raise ValueError('Detailed evaluation incomplete')
    provenance = read(evaluation / 'provenance.json')
    rows = result_rows(evaluation, str(weight), .1)
    gallery = []; keys = []; seen = set(); loaded = {}
    for model in MODELS:
        config = provenance['models'][model]['config']
        if config['contrastive']['weight'] != weight: raise ValueError('Wrong contrastive setting in evaluated Best')
        for split in SPLITS:
            folder = evaluation / (model + '_' + split)
            p = np.load(folder / 'predictions.npy', allow_pickle=False)
            t = np.load(folder / 'teachers.npy', allow_pickle=False)
            sample = samples(folder / 'samples.csv')
            if len(sample) != SPLITS[split] or any(r['split'] != split for r in sample): raise ValueError('Wrong split/count')
            loaded[model, split] = p, t, sample
            if model == 'P-A1':
                for r, target in zip(sample, t):
                    if r['audio_key'] not in seen:
                        seen.add(r['audio_key']); keys.append(r['audio_key']); gallery.append(target)
    gallery = np.stack(gallery)
    histogram = []; distributions = {}; fixed = {}
    for row in rows:
        model, split = row['model'], row['split']; p, t, sample = loaded[model, split]
        config = provenance['models'][model]['config']
        key = model + '_' + split
        fixed[key] = fixed_batch_loss(p, t, sample, config['contrastive']['temperature'], config['training']['batch_size'])
        distributions[key], hist = similarity_distributions(p, sample, gallery, keys)
        histogram.extend({'model': model, 'split': split, **r} for r in hist)
        marker = read(training / 'training_complete.json')['models'][model]
        h = samples(training / model / 'history.csv')
        native = next(r for r in h if int(r['epoch']) == marker['best_epoch'])
        row.pop('training_weighted_total_loss')
        row.update(contrastive_weight=weight, fixed_batch_contrastive_loss=fixed[key]['contrastive_loss'],
            fixed_batch_weighted_total_loss=row['reference_loss'] + weight * fixed[key]['contrastive_loss'],
            native_best_validation_weighted_loss=float(native['val_loss']),
            reference_min_epoch_diagnostic_only=marker['reference_min_epoch_diagnostic_only'])
    table(evaluation / 'analysis/contrastive_comparison.csv', rows)
    save(evaluation / 'analysis/contrastive_comparison.json', {'rows': rows, 'fixed_batch': fixed,
        'weighted_total_comparable_between_weights': False,
        'note': 'reference is base loss; native Val total from history and saved fixed-batch recomputation are separate'})
    table(evaluation / 'analysis/similarity_histograms.csv', histogram)
    save(evaluation / 'analysis/similarity_distributions.json', {'statistics': distributions,
        'gallery_size': len(keys), 'definition': 'unique images; same Train+Val gallery and split-observed positives as common retrieval',
        'negative_caveat': 'unobserved candidates may be musically valid; semantic false negatives remain'})
    names = ['analysis/summary.json', 'analysis/common_retrieval.json', 'analysis/contrastive_comparison.json',
             'analysis/contrastive_comparison.csv', 'analysis/similarity_histograms.csv',
             'analysis/similarity_distributions.json', 'analysis/full_token_statistics.csv', 'provenance.json', 'complete.json']
    save(evaluation / 'contrastive_evaluation_complete.json', {'status': 'complete', 'contrastive_weight': weight,
         'sha256': {n: digest(evaluation / n) for n in names}})


def collect(root, baseline=BASELINE):
    from scripts.art2mus_contrastive_ablation import CONDITIONS, validate_training
    rows = result_rows(baseline, 'existing_baseline', .1)
    for r in rows:
        r.pop('training_weighted_total_loss'); r['contrastive_weight'] = 0.
        r.update(fixed_batch_contrastive_loss=None, fixed_batch_weighted_total_loss=None,
                 native_best_validation_weighted_loss=None, reference_min_epoch_diagnostic_only=None)
    sources = []; reproduction = {}; distributions = {}
    for weight, (identifier, key) in CONDITIONS.items():
        training = root / key; marker = validate_training(training, weight); ev = training / 'evaluation'
        done = read(ev / 'contrastive_evaluation_complete.json')
        if done['status'] != 'complete' or done['contrastive_weight'] != weight: raise ValueError('Evaluation incomplete')
        for name, sha in done['sha256'].items():
            if digest(ev / name) != sha: raise ValueError('Completed evaluation changed: ' + name)
        provenance = read(ev / 'provenance.json')
        for model in MODELS:
            old = read(baseline / (model + '_val') / 'evaluation.json')['cache_ids']
            if provenance['models'][model]['cache_ids'] != old: raise ValueError('Cache identity differs from baseline')
        for r in read(ev / 'analysis/contrastive_comparison.json')['rows']:
            r['condition'] = identifier; rows.append(r)
        sources.append({'condition': identifier, 'evaluation': str(ev), 'training_marker_sha256': digest(training / 'training_complete.json')})
        distributions[identifier] = read(ev / 'analysis/similarity_distributions.json')
        if weight == 0:
            for model in MODELS:
                reproduction[model] = {}
                for split in SPLITS:
                    for name in ('predictions.npy', 'teachers.npy', 'baseline.npy'):
                        a = np.load(baseline / (model + '_' + split) / name, allow_pickle=False)
                        b = np.load(ev / (model + '_' + split) / name, allow_pickle=False)
                        if a.shape != b.shape: raise ValueError('C0 reproduction shape mismatch')
                        reproduction[model][split + '/' + name] = {'equal': bool(np.array_equal(a, b)),
                            'max_absolute_difference': float(np.max(np.abs(a.astype(np.float64) - b)))}
    return {'rows': rows, 'sources': sources, 'reproduction_C0': reproduction, 'similarity_distributions': distributions,
            'selection': 'native weighted Validation minimum within each run; reference minimum diagnostic only',
            'comparison': 'MSE, cosine, centered cosine, retrieval and RVQ jointly; no cross-weight native total ranking'}


def compare(root, document, dry_run=False):
    from scripts.art2mus_contrastive_ablation import guard_output
    from scripts.art2mus_loss_ablation import run_logged
    if dry_run:
        print('COMPARISON/REPORT PLANNED:', root, document); return
    destination = guard_output(root / 'comparison')
    if document.exists(): raise ValueError('Report exists; choose --report')
    data = collect(root)
    destination.mkdir(parents=True, exist_ok=False)
    table(destination / 'comparison.csv', data['rows'])
    save(destination / 'comparison.json', data)
    run_logged(root, 'result_report', [str(REPO.parent / '.venv-diagnostics-plot/bin/python'), '-B', str(Path(__file__).resolve()),
                                     '--run-root', str(root), '--report', str(document)])
    save(destination / 'complete.json', {'status': 'complete', 'document': str(document),
        'document_sha256': digest(document), 'test_features_read': 0})


def plots(root, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scripts.art2mus_contrastive_ablation import CONDITIONS
    out = root / 'comparison/plots'; out.mkdir(exist_ok=False)
    def finish(fig, name):
        fig.tight_layout()
        for ext in ('png', 'svg'): fig.savefig(out / (name + '.' + ext), dpi=150)
        plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for j, model in enumerate(MODELS):
        for split, style in [('train', '-'), ('val', '--')]:
            selected = [next(r for r in rows if r['model'] == model and r['split'] == split and r['condition'] == identifier)
                        for identifier, _ in CONDITIONS.values()]
            for ax, metric in zip(axes[j], ('cosine', 'common_recall_at_5', 'variance_ratio', 'rvq_first_6')):
                ax.plot(list(CONDITIONS), [r[metric] for r in selected], style, marker='o', label=split)
                ax.set(title=model, xlabel='Contrastive weight', ylabel=metric); ax.legend(); ax.grid(alpha=.2)
    finish(fig, 'selected_best')
    fig, axes = plt.subplots(2, 5, figsize=(19, 8))
    fig2, grad_axes = plt.subplots(1, 2, figsize=(12, 4))
    for j, model in enumerate(MODELS):
        for weight, (_, key) in CONDITIONS.items():
            h = samples(root / key / model / 'history.csv')
            for ax, metric in zip(axes[j], ('mse', 'cosine_loss', 'contrastive_loss', 'loss', 'reference_loss')):
                for split, style in [('train', '-'), ('val', '--')]:
                    name = split + '_' + metric
                    ax.plot([int(r['epoch']) for r in h], [float(r[name]) for r in h], style, label=f'{weight} {split}')
                ax.set(title=model, xlabel='Epoch', ylabel=metric); ax.grid(alpha=.2)
            for component, style in [('mse', '-'), ('cosine', '--'), ('contrastive', ':')]:
                grad_axes[j].plot([int(r['epoch']) for r in h], [float(r['train_gradient_' + component + '_weighted']) for r in h],
                                  style, label=f'{weight} {component}')
        axes[j, 0].legend(fontsize=7); grad_axes[j].set(title=model, xlabel='Epoch', ylabel='Weighted parameter gradient norm')
        grad_axes[j].legend(fontsize=7); grad_axes[j].grid(alpha=.2)
    finish(fig, 'learning_history'); finish(fig2, 'gradient_contributions')
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for j, model in enumerate(MODELS):
        for _, (identifier, key) in CONDITIONS.items():
            hist = samples(root / key / 'evaluation/analysis/similarity_histograms.csv')
            for ax, group in zip(axes[j], ('positive', 'unobserved_candidate')):
                selected = [r for r in hist if r['model'] == model and r['split'] == 'val' and r['group'] == group]
                count = sum(int(r['count']) for r in selected)
                ax.plot([(float(r['bin_lower']) + float(r['bin_upper'])) / 2 for r in selected],
                        [int(r['count']) / count if count else 0. for r in selected], label=identifier)
                ax.set(title=model + ' ' + group, xlabel='Cosine similarity', ylabel='Probability per bin')
                ax.legend(); ax.grid(alpha=.2)
    finish(fig, 'similarity_distributions')


def write_report(root, document):
    import os
    from scripts.art2mus_contrastive_ablation import CONDITIONS
    data = read(root / 'comparison/comparison.json'); rows = data['rows']
    plots(root, rows)
    primary = []; secondary = []; native = []; gradients = []; answers = []; settings = []; timeline = []
    for r in rows:
        primary.append([r['model'], r['split'], r['condition'], r['best_epoch'], f"{r['mse']:.6f}", f"{r['cosine']:.6f}",
            '-' if r['centered_cosine'] is None else f"{r['centered_cosine']:.6f}", f"{r['reference_loss']:.6f}",
            f"{100*r['common_recall_at_1']:.3f}%", f"{100*r['common_recall_at_5']:.3f}%", f"{100*r['rvq_first_6']:.3f}%"])
        secondary.append([r['model'], r['split'], r['condition'], f"{r['norm_rmse']:.4f}", f"{100*r['variance_ratio']:.3f}%",
            f"{r['entropy_first_6']:.4f}", r['level1_unique_tokens'], r['unique_sequences_first_6'], f"{100*r['rvq_12']:.3f}%"])
        if r['condition'] != 'existing_baseline':
            native.append([r['model'], r['split'], r['condition'], f"{r['fixed_batch_contrastive_loss']:.6f}",
                f"{r['fixed_batch_weighted_total_loss']:.6f}", f"{r['native_best_validation_weighted_loss']:.6f}",
                r['reference_min_epoch_diagnostic_only']])
    for model in MODELS:
        c0 = next(r for r in rows if r['model'] == model and r['split'] == 'val' and r['condition'] == 'C0')
        for identifier, _ in list(CONDITIONS.values())[1:]:
            r = next(r for r in rows if r['model'] == model and r['split'] == 'val' and r['condition'] == identifier)
            center = None if r['centered_cosine'] is None or c0['centered_cosine'] is None else r['centered_cosine']-c0['centered_cosine']
            answers.append(f"- {model}/{identifier}のC0比：共通R@5 {(r['common_recall_at_5']-c0['common_recall_at_5'])*100:+.3f} pp、Cosine {r['cosine']-c0['cosine']:+.6f}、中心化Cosine {center}、MSE {r['mse']-c0['mse']:+.6f}、分散比 {(r['variance_ratio']-c0['variance_ratio'])*100:+.3f} pp、RVQ6 {(r['rvq_first_6']-c0['rvq_first_6'])*100:+.3f} pp。")
    for weight, (identifier, key) in CONDITIONS.items():
        config = read(root / key / 'P-A1/config.json')
        settings.append([identifier, weight, config['contrastive']['temperature'], config['training']['seed'],
                         config['training']['learning_rate'], config['training']['batch_size']])
        marker = read(root / key / 'training_complete.json')
        for model in MODELS:
            h = samples(root / key / model / 'history.csv')
            record = marker['models'][model]
            timeline.append([identifier, model, record['best_epoch'], record['reference_min_epoch_diagnostic_only'],
                             record['last_epoch'], record['optimizer_updates'], f"{record['epoch_seconds_sum']:.2f}"])
            gradients.append([identifier, model, *[f"{np.mean([float(r['train_gradient_'+c+'_weighted']) for r in h]):.6g}"
                                                 for c in ('mse', 'cosine', 'contrastive')]])
    # Predeclared descriptive screens, not a new Best/checkpoint selection rule.
    q1 = []; q2 = []; q3 = []; q4 = []; q5 = []; generation_candidates = []; distributions = []
    for model in MODELS:
        baseline = next(r for r in rows if r['model'] == model and r['split'] == 'val' and r['condition'] == 'C0')
        candidates = [r for r in rows if r['model'] == model and r['split'] == 'val' and r['condition'] in ('C1', 'C2', 'C3')]
        best_retrieval = max(candidates, key=lambda r: r['common_recall_at_5'])
        q1.append(f"{model}の最大Val共通R@5は{best_retrieval['condition']}の{100*best_retrieval['common_recall_at_5']:.3f}%（C0比{100*(best_retrieval['common_recall_at_5']-baseline['common_recall_at_5']):+.3f} pp）。")
        def centered_at_least_base(r):
            return r['centered_cosine'] is not None and baseline['centered_cosine'] is not None and r['centered_cosine'] >= baseline['centered_cosine']
        joint = [r['condition'] for r in candidates if r['common_recall_at_5'] > baseline['common_recall_at_5'] and
                 r['cosine'] >= baseline['cosine'] and centered_at_least_base(r)]
        q2.append(model + 'でVal共通R@5が上がり、Cosine・中心化Cosineが低下しない条件：' + (', '.join(joint) or 'なし') + '。')
        joint = [r['condition'] for r in candidates if r['variance_ratio'] > baseline['variance_ratio'] and
                 r['entropy_first_6'] > baseline['entropy_first_6'] and r['rvq_first_6'] > baseline['rvq_first_6']]
        q3.append(model + 'でVal分散比・Entropy・RVQ6がすべて上がる条件：' + (', '.join(joint) or 'なし') + '。')
        worsened = [r['condition'] for r in candidates if r['mse'] > baseline['mse'] or r['norm_rmse'] > baseline['norm_rmse'] or r['cosine'] < baseline['cosine']]
        q4.append(model + 'でVal MSE・Norm RMSE・Cosineの少なくとも一つが悪化する条件：' + (', '.join(worsened) or 'なし') + '。')
        q5.append(f"{model}の最大Val共通R@5差は{100*(best_retrieval['common_recall_at_5']-baseline['common_recall_at_5']):+.3f} pp。")
        generation_candidates += [model + '/' + r['condition'] for r in candidates if
            r['common_recall_at_5'] > baseline['common_recall_at_5'] and r['cosine'] >= baseline['cosine'] and
            centered_at_least_base(r) and r['rvq_first_6'] >= baseline['rvq_first_6']]
        for identifier, _ in CONDITIONS.values():
            stats = data['similarity_distributions'][identifier]['statistics'][model + '_val']
            def fmt(value): return '-' if value is None else f'{value:.6f}'
            distributions.append([model, identifier, fmt(stats['positive']['mean']), fmt(stats['positive']['std']),
                                  fmt(stats['unobserved_candidate']['mean']), fmt(stats['unobserved_candidate']['std'])])
    interpretation = '\n\n'.join([
        '**Q1 対応識別**：' + ' '.join(q1) + '単一Seedの数値差であり、有意差の検証ではありません。',
        '**Q2 方向・個別性**：' + ' '.join(q2),
        '**Q3 分散・Token集中**：' + ' '.join(q3) + '増加だけで集中解消や音質向上とは判断しません。',
        '**Q4 交換条件**：' + ' '.join(q4),
        '**Q5 Encoder差**：' + ' '.join(q5) + '効果の頑健性やEncoder優劣の一般化には複数Seedが必要です。',
        '**Q6 音楽生成候補**：Val共通R@5がC0より高く、Cosine・中心化Cosine・RVQ6が低下しないという事前の数値上の条件を満たす候補は' +
            (', '.join(generation_candidates) if generation_candidates else 'ありません') + '。これは調査候補の抽出であり、自動採用や新しいBest選択ではありません。MSE等の交換条件と聴感の確認が別途必要です。',
        '**Q7 データ・表現の調査**：改善が限定的な場合、観測対応の曖昧さ・画像特徴の情報・教師表現を切り分ける調査が候補です。改善が見られる場合も、データや表現の制約がなくなったとは言えません。今回だけで原因は断定できません。'])
    figure = os.path.relpath(root / 'comparison/plots', document.parent)
    report = '\n\n'.join([
        '# Art2Mus Contrastive Loss Ablation：実行結果',
        'ユーザー実行後の8学習とTrain/Validation評価から生成。Seed42の単一Seed比較です。Test評価・音楽生成を含みません。',
        '## 設定と選択基準',
        'MSE1＋Cosine0.1＋Contrastive λ（0/0.01/0.05/0.1）、Image-to-Audioのみ。Temperatureの実設定は次表（初期設定0.07）。Train/Val 7997/1000、raw平均教師、正規化なしのMLP出力、LR1e-4、batch64、最大50 Epoch、AdamW、weight decay1e-4、dropout0.1。',
        markdown_table(['条件','Contrastive重み','Temperature','Seed','LR','Batch'], settings),
        'Bestは各Run自身のNative Weighted Validation Loss最小です。Reference=MSE+0.1*(1-Cosine)は比較用で、Bestを再選択しません。重みの異なるWeighted Totalは条件間で順位付けしません。',
        '## 共通指標',
        markdown_table(['Model','Split','条件','Best Epoch','MSE','Cosine','中心化Cosine','Reference','共通R@1','共通R@5','RVQ6'], primary),
        '## ノルム・分散・Token',
        markdown_table(['Model','Split','条件','Norm RMSE','分散比','6段Entropy','第1段種類','6段列種類','RVQ12'], secondary),
        'TrainとValで標本数が異なるため種類数・経験Entropyの大小だけで汎化や改善を判断しません。RVQ一致は段位置単位で、聴感品質を表しません。',
        '## Loss成分と固定バッチ診断',
        markdown_table(['Model','Split','条件','固定Best Contrastive','固定バッチWeighted（非横比較）','Native Best Val Total（非横比較）','Reference最小Epoch（診断のみ）'], native),
        '固定バッチ値は保存済みeval予測をfloat64で再計算。Native Val Totalは学習履歴の値です。Train固定Best値と学習中dropoutありのTrain値も区別してください。C0の学習ではContrastive未計算・0ですが、ここでは診断用に保存済み予測から計算しています。',
        '## 勾配寄与',
        markdown_table(['条件','Model','MSE weighted grad','Cosine weighted grad','Contrastive weighted grad'], gradients),
        '各Epochの最初のTrainバッチにおけるProjectionパラメータ勾配ノルムのEpoch平均です。相対比もhistory/gradient_diagnostics.csvに保存。勾配ベクトルの方向は加味しないためノルムの単純和を総勾配ノルムとは解釈しません。',
        '## C0との差（確認できた事実）', '\n'.join(answers),
        '## 考察と次の判断',
        interpretation,
        '## 類似度分布と制約',
        markdown_table(['Model','条件','Val正例平均','Val正例SD','Val未観測候補平均','Val未観測候補SD'], distributions),
        '各evaluation/analysis/similarity_histograms.csvとsimilarity_distributions.jsonに共通Galleryの正例・未観測候補の全スコア分布を保存。正例は評価Splitで観測された直接対応です。既知正例の偽負例化は防ぎますが、意味的なFalse Negativeは残ります。Validation Contrastiveは固定順・固定64分割です。TrainはepochごとにShuffleするので候補集合が異なり、両SplitのContrastive値は直接同じ難易度を意味しません。',
        '## C0再現性', repr(data['reproduction_C0']),
        '## 学習期間', markdown_table(['条件','Model','Native Best','Reference最小（診断）','終了Epoch','総更新','Epoch時間合計 秒'], timeline),
        f'![固定Best]({figure}/selected_best.png)\n\n![Loss曲線]({figure}/learning_history.png)\n\n![勾配寄与]({figure}/gradient_contributions.png)\n\n![類似度分布]({figure}/similarity_distributions.png)',
        'Epochごとの重み付きLoss寄与・更新数・時間はloss_components.csv、native/referenceの最小Epochと正例設定はcontrastive_diagnostics.jsonに保存。比較CSVにはL2・平均ノルム・Baseline・Split内取得等も含みます。既存Baseline・Encoder・MusicCoCa・RVQ・MRT2は変更していません。']) + '\n'
    document.parent.mkdir(parents=True, exist_ok=True)
    with document.open('x') as f: f.write(report)
    with (root / 'comparison/report.md').open('x') as f: f.write(report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    a = p.parse_args(); write_report(a.run_root.resolve(), a.report.resolve())
