"""Deterministic, separately stored perturbations; resume verifies original bytes."""
import hashlib
import html
import importlib.metadata
from pathlib import Path
from PIL import Image
from evaluation.h3.common import absolute, atomic, checked, digest, identity, publish, safe_name
from .augmentations.adapter import transform, conditions


def generate(c, rows, requested, folder):
    folder = Path(folder)
    result = []
    for row in rows:
        safe_name(row['id'])
        if digest(row['image_path']) != row['image_sha256']:
            raise ValueError('Original image changed')
        for name, severity in requested:
            key = row['id'] + '__' + name + '__s' + str(severity)
            path = folder / 'images' / (key + '.png')
            meta_path = folder / 'records' / (key + '.json')
            request = {'source_id': row['id'], 'source_path': row['image_path'], 'source_sha256': row['image_sha256'],
                       'name': name, 'severity': severity, 'seed': c['seed'], 'parameter_source': c['parameter_source'],
                       'upstream_sha': digest(absolute(c['upstream']) / 'code/aug.py'),
                       'adapter_sha': digest(Path(__file__).parent / 'augmentations/adapter.py'),
                       'font_sha': digest(c['font']),
                       'versions': {k: importlib.metadata.version(k) for k in ('Pillow', 'numpy', 'scipy')}}
            if meta_path.exists():
                record = checked(meta_path)
                if record['request'] != request or record['path'] != str(path.resolve()) or digest(path) != record['image_sha256']:
                    raise ValueError('Perturbation input/config/output changed; never silently reuse')
                with Image.open(path) as im: im.load()
            else:
                data, metadata = transform(c, row['image_path'], row['id'], name, severity)
                path.parent.mkdir(parents=True, exist_ok=True)
                # A crash after image publication can recover identical bytes.
                if path.exists():
                    if digest(path) != hashlib.sha256(data).hexdigest():
                        raise ValueError('Orphan image differs from deterministic regeneration')
                else:
                    with path.open('xb') as f: f.write(data)
                record = {'status': 'complete', 'request': request, 'image_id': row['id'], 'group_id': row['group_id'],
                          'split': row['split'], 'augmentation': name, 'severity': severity,
                          'path': str(path.resolve()), 'image_sha256': digest(path), 'metadata': metadata}
                publish(meta_path, record)
                record = checked(meta_path)
            result.append(record)
    return result


def gallery(records, path):
    path = Path(path)
    lines = ['<!doctype html><meta charset="utf-8"><title>H3 perturbation gallery</title>',
             '<style>body{font:15px sans-serif;margin:24px}section{display:flex;flex-wrap:wrap}figure{width:240px;margin:8px}img{max-width:240px;max-height:220px}figcaption{overflow-wrap:anywhere}</style>',
             '<h1>H3: Clean and Low / Mid / High</h1><p>Native image transformations; model preprocessing is applied separately. Binary severity=0.</p>']
    groups = {}
    for r in records: groups.setdefault((r['image_id'], r['augmentation']), []).append(r)
    import os
    for (image_id, name), rows in groups.items():
        lines.append('<h2>' + html.escape(name) + '</h2><p>' + html.escape(image_id) + '</p><section>')
        for r in sorted(rows, key=lambda x: x['severity']):
            rel = os.path.relpath(r['path'], path.parent)
            lines.append('<figure><img loading="lazy" src="' + html.escape(rel, quote=True) + '"><figcaption>' +
                         html.escape(name + ' / severity ' + str(r['severity']) + ' / ' + str(r['metadata']['output_size'])) + '</figcaption></figure>')
        lines.append('</section>')
    text = '\n'.join(lines)
    if path.exists() and path.read_text() != text: raise ValueError('Gallery differs from saved records')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')


def pilot_jobs(c, registration):
    rows = registration['dataset']['sets']['pilot'][:c['pilot_primary_images']]
    jobs = []
    folder = absolute(c['output']) / 'pilot_images'
    for i, row in enumerate(rows):
        requested = conditions(c, 'primary')
        if i < c['pilot_auxiliary_images']:
            requested += conditions(c, 'auxiliary', include_clean=False)
        jobs += generate(c, [row], requested, folder)
    return jobs


def inference_jobs(images, repeats):
    result = []
    for im in images:
        count = 1 + repeats if im['augmentation'] == 'clean' else 1
        for repeat in range(count):
            result.append({'key': identity([im['image_id'], im['augmentation'], im['severity'], repeat]),
                           'image': im, 'repeat': repeat,
                           'kind': 'clean_repeat' if repeat else 'clean' if im['augmentation'] == 'clean' else 'perturbation'})
    return result
