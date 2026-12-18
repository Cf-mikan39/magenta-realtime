#!/usr/bin/env python3
"""Audit saved quality records and export descriptive diagnostics; no inference."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.h1_quality.common import config, digest, identity, read
from evaluation.h1_quality.pipeline import frozen, selected_rows
from evaluation.h1_quality.records import checked
from evaluation.h1_quality.report import METRICS, analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=Path(
        'outputs/evaluation/h1_quality_metrics_20261215_01/reports/analysis_b7ac226fe0e1'))
    parser.add_argument('--output', type=Path, default=Path(
        'outputs/evaluation/h1_quality_review_20261216_01'))
    args = parser.parse_args()
    report = (ROOT / args.report).resolve()
    output = (ROOT / args.output).resolve()
    if output.exists():
        raise FileExistsError('Preserve prior review: choose a new output directory')
    c = config()
    freeze, manifest = frozen(c)
    source = ROOT / c['output']
    seal = read(report / 'complete.json')
    assert seal['status'] == 'complete' and seal['freeze_signature'] == freeze['signature']
    for name, sha in seal['files'].items():
        assert digest(report / name) == sha, name
    rows = selected_rows(manifest, 'generated')
    with (report / 'per_sample.csv').open() as stream:
        exported = list(csv.DictReader(stream))
    table = {r['sample_id']: r for r in exported}
    assert len(table) == len(exported) == len(rows) == 4368
    assert set(table) == {r['sample_id'] for r in rows}
    assert len({r['image_id'] for r in rows}) == 624
    assert len({r['annotation_group_id'] for r in rows}) == 314
    assert Counter(r['method'] for r in rows) == dict.fromkeys(
        ('V1', 'V2', 'V3', 'D1', 'D2', 'D3', 'D4'), 624)
    records = []
    audits = {}
    for backend, rate in (('muq', 24000), ('audiobox', 16000)):
        directory = source / 'scores/generated' / backend
        assert {p.stem for p in directory.glob('*.json')} == set(table)
        model_peaks, model_rms = [], []
        record_pins = {}
        for row in rows:
            record = checked(directory / (row['sample_id'] + '.json'),
                             freeze['signature'], backend, row, check_audio=False)
            assert record['model_identity'] == c['backends'][backend]
            audit = record['audio']
            assert audit['audio_sha256'] == row['audio_sha']
            assert audit['gain'] == .125
            assert all(audit[key] is False for key in
                       ('clip', 'padding', 'per_file_normalization'))
            model = audit['model_input']
            assert model['frames'] == rate * 20 and model['channels'] == 1
            assert model['sample_rate'] == rate and model['seconds'] == 20
            assert model['nonfinite_samples'] == model['abs_gt1_samples'] == 0
            assert math.isfinite(model['peak']) and 0 <= model['peak'] <= 1
            assert math.isfinite(model['rms']) and model['rms'] > 0
            if backend == 'muq':
                assert len(audit['windows']) == 2
                assert all(w['frames'] == 240000 and w['seconds'] == 10
                           for w in audit['windows'])
            item = table[row['sample_id']]
            for key in ('image_id', 'annotation_group_id', 'method', 'audio_sha'):
                assert item[key] == row[key]
            for key, value in record['scores'].items():
                if key in METRICS:
                    assert float(item[key]) == value
            model_peaks.append(model['peak'])
            model_rms.append(model['rms'])
            records.append(record)
            record_pins[row['sample_id']] = record['record_sha256']
        audits[backend] = {
            'completed': len(record_pins), 'missing': 0,
            'record_signature_set_sha256': identity(record_pins),
            'model_input_peak_max': max(model_peaks),
            'model_input_rms_min': min(model_rms),
            'model_input_rms_max': max(model_rms),
            'input_nonfinite_samples': 0, 'input_abs_gt1_samples': 0,
        }
        print(backend, 'saved records / CSV / model identity / input audit OK', flush=True)
    # Recalculate all fixed group-bootstrap summaries solely from saved scores.
    result, _ = analyze(rows, records, c['statistics'])
    previous = read(report / 'summary.json')
    for key, value in result.items():
        assert previous[key] == value, key
    prior_csv = ROOT / c['existing_metrics']['per_sample']
    prior_aggregate = ROOT / c['existing_metrics']['aggregate']
    assert digest(prior_csv) == seal['existing_metrics']['per_sample_sha256']
    assert digest(prior_aggregate) == seal['existing_metrics']['aggregate_sha256']
    with prior_csv.open() as stream:
        old = list(csv.DictReader(stream))
    by = {(r['image_id'], r['method']): r for r in old}
    assert len(by) == len(old)  # Prior table also contains 624 Reference rows.
    assert {(r['image_id'], r['method']) for r in rows} <= set(by)
    for row in rows:
        item = by[row['image_id'], row['method']]
        assert all(item[k] == row[k] for k in
                   ('audio_sha', 'annotation_group_id', 'generation_manifest_sha'))
    distributions = {}
    import numpy as np
    for method in ('V1', 'V2', 'V3', 'D1', 'D2', 'D3', 'D4'):
        method_rows = [r for r in exported if r['method'] == method]
        distributions[method] = {}
        for metric in METRICS:
            values = np.array([float(r[metric]) for r in method_rows])
            assert np.isfinite(values).all()
            distributions[method][metric] = {
                'min': float(values.min()), 'max': float(values.max()),
                'p05': float(np.quantile(values, .05)),
                'p95': float(np.quantile(values, .95)),
                'distinct': len(set(values)),
            }
        distributions[method]['PQ_below_5'] = sum(float(r['PQ']) < 5 for r in method_rows)
        distributions[method]['MI_below_3'] = sum(float(r['MI']) < 3 for r in method_rows)
    attempts = {str(p.relative_to(source)): read(p) for p in
                sorted((source / 'attempts/generated').rglob('complete.json'))}
    audit_result = {
        'status': 'complete', 'review_date': '2026-12-16',
        'source_report': str(report.relative_to(ROOT)),
        'source_report_complete_sha256': digest(report / 'complete.json'),
        'review_script_sha256': digest(__file__),
        'freeze_signature': freeze['signature'], 'sealed_report_files': len(seal['files']),
        'images': 624, 'annotation_groups': 314, 'per_method': 624,
        'saved_score_checks': audits, 'all_bootstrap_summaries_reproduced': True,
        'prior_H1_join_audio_manifest_group_verified': True,
        'failed_attempts': [str(p.relative_to(source)) for p in
                            sorted((source / 'attempts/generated').rglob('failed.json'))],
        'attempts': attempts,
        'reference_score_records': len(list((source / 'scores/reference').rglob('*.json'))),
        'fresh_original_wav_sha_recheck': False,
        'verification_scope': 'Frozen manifest and parent metadata SHA; score signatures, '
            'model identity, stored waveform audit, exported CSV, paired statistics and old-H1 '
            'join verified. Original WAV bytes and model weights not freshly rehashed.',
        'model_inferences': 0, 'distributions': distributions,
        'descriptive_thresholds': 'MI<3 and PQ<5 are post-hoc distribution counts, '
            'not preregistered pass/fail thresholds or estimates of perceptual defects.',
    }
    output.mkdir(parents=True)
    (output / 'audit.json').write_text(json.dumps(audit_result, ensure_ascii=False,
                                                indent=2, allow_nan=False) + '\n')
    print(json.dumps({'status': 'complete', 'output': str(output), 'model_inferences': 0}))


if __name__ == '__main__':
    main()
