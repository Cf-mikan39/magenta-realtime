"""Deterministic group splits, explicit candidate taxonomies, immutable manifests."""
from collections import Counter, defaultdict
from pathlib import Path
import ast
import json
import numpy as np
from evaluation.h1.common import ROOT, absolute, atomic, read, digest, identity

SEED = 20261202
OUT = ROOT / 'outputs/evaluation/h1_tag_metrics_review_01'
VALID = Path('/disk/fs1/bigtmp/kai.ogata.r5/current/dataset/muse_va/extracted/valid')
PILOT = ROOT / 'outputs/evaluation/h1_audio_metrics_01/pilot'


def immutable(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError('Immutable review artifact differs: ' + str(path))
    else:
        atomic(path, value)


def signed(value):
    return value | {'sha256': identity(value)}


def verify_signed(value):
    if value['sha256'] != identity({k: v for k, v in value.items() if k != 'sha256'}):
        raise ValueError('Review manifest checksum mismatch')
    return value


def split_groups(rows, pilot_groups, seed=SEED):
    groups, strata = defaultdict(list), defaultdict(list)
    for row in rows:
        groups[row['group_id']].append(row)
    if not set(pilot_groups) <= set(groups):
        raise ValueError('Pilot group missing from Validation')
    for group, rr in groups.items():
        if len({r['genre'] for r in rr}) != 1:
            raise ValueError('Annotation group has inconsistent genre')
        strata[rr[0]['genre']].append(group)
    rng, calibration = np.random.RandomState(seed), set(pilot_groups)
    for genre in sorted(strata):
        names = sorted(strata[genre])
        forced = set(names) & set(pilot_groups)
        quota = max(len(forced), round(.6 * len(names)))
        if len(names) > 1 and len(forced) < len(names):
            quota = max(1, min(len(names) - 1, quota))
        remaining = [g for g in names if g not in forced]
        calibration.update(list(rng.permutation(remaining))[:max(0, quota - len(forced))])
    result = {r['id']: ('calibration' if r['group_id'] in calibration else 'audit') for r in rows}
    assert all(result[r['id']] == 'calibration' for r in rows if r['group_id'] in pilot_groups)
    return result


GENRE_FAMILIES = {
    'ambient_newage': ['ambient', 'atmospheric', 'darkambient', 'newage'],
    'electronic': ['electronic', 'electronica', 'edm', 'dance', 'club', 'house', 'deephouse', 'techno', 'trance', 'drumnbass', 'breakbeat', 'dubstep', 'downtempo', 'idm', 'electropop', 'eurodance', 'triphop', 'synthpop', 'disco', 'industrial', 'darkwave', 'minimal'],
    'classical_orchestral': ['classical', 'orchestral', 'symphonic', 'choir', 'medieval'],
    'jazz': ['jazz', 'jazzfusion', 'fusion', 'acidjazz', 'swing', 'bossanova'],
    'rock': ['rock', 'alternativerock', 'classicrock', 'bluesrock', 'hardrock', 'instrumentalrock', 'rocknroll', 'punkrock', 'postrock', 'progressive', 'psychedelic', 'grunge', 'indie', 'alternative', 'newwave', 'poprock'],
    'metal': ['metal', 'hard'],
    'pop': ['pop', 'instrumentalpop', 'popfolk', 'singersongwriter'],
    'folk_world': ['folk', 'ethno', 'world', 'worldfusion', 'celtic', 'latin', 'chanson'],
    'blues_soul_funk': ['blues', 'soul', 'rnb', 'funk', 'groove'],
    'hiphop': ['hiphop', 'rap'], 'reggae': ['reggae', 'dub'],
}
INSTRUMENT_FAMILIES = {
    'piano_keyboard': ['piano', 'electricpiano', 'rhodes', 'keyboard'],
    'guitar': ['guitar', 'acousticguitar', 'classicalguitar', 'electricguitar'],
    'bass': ['bass', 'acousticbassguitar', 'doublebass'],
    'bowed_strings': ['strings', 'violin', 'viola', 'cello'],
    'synth': ['synthesizer', 'pad'],
    'drums_percussion': ['drums', 'drummachine', 'percussion', 'beat', 'bongo'],
    'brass': ['brass', 'horn', 'trumpet', 'trombone'],
    'woodwind': ['flute', 'clarinet', 'oboe', 'saxophone'],
    'free_reed': ['accordion', 'harmonica'], 'organ': ['organ', 'pipeorgan'],
}


def mapping(kind):
    old = read(ROOT / 'evaluation/h1/metrics/configs' / (kind + '_mapping.json'))
    classes = old['classes']
    normalize = lambda x: ''.join(c.lower() for c in x if c.isalnum())
    names = {normalize(c): c for c in classes}
    aliases = {'Drum & Bass': 'drumnbass'} if kind == 'genre' else {
        'Violin, fiddle': 'violin', 'Drum kit': 'drums', 'Rhodes piano': 'rhodes', 'French horn': 'horn'}
    strict = {}
    for name in old['mappings']:
        label = aliases.get(name, names.get(normalize(name)))
        strict[name] = {'labels': [label] if label else [], 'relation': 'explicit_synonym' if name in aliases else ('orthographic' if label else 'unsupported'),
                        'reason': 'Exact native class/orthography or documented alias; no prediction-based reassignment'}
    families = dict(GENRE_FAMILIES if kind == 'genre' else INSTRUMENT_FAMILIES)
    used = [x for values in families.values() for x in values]
    if len(used) != len(set(used)) or not set(used) <= set(classes):
        raise ValueError('Family classes must be disjoint and supported')
    for c in classes:
        if c not in used:
            families[c] = [c]
    owner = {c: f for f, values in families.items() for c in values}
    family = {}
    for name, value in old['mappings'].items():
        labels = strict[name]['labels'] or value['labels']
        family[name] = {'labels': sorted({owner[c] for c in labels}),
                        'native_bridge': labels, 'relation': 'family_proxy' if labels else 'unsupported',
                        'reason': 'Predeclared analyst taxonomy, max score within family; not exact-class accuracy'}
    # This is a known electronic family, not an assertion of a native Chiptune detector.
    if kind == 'genre':
        family['Chiptune'] = {'labels': ['electronic'], 'native_bridge': [], 'relation': 'family_proxy',
                              'reason': 'Broad electronic family only; native Chiptune remains unsupported'}
    return {'kind': kind, 'native_classes': classes,
            'strict': {'classes': classes, 'mappings': strict},
            'legacy': {'classes': classes, 'mappings': old['mappings']},
            'family': {'classes': sorted(families), 'mappings': family, 'members': families,
                       'pooling': 'max of native Sigmoid scores; no probability calibration'},
            'limitations': ['Family proxies are coarser and have different chance levels; never compare their hit rate directly with strict accuracy.',
                           'Bass is an intentionally broad register family; bowed double bass belongs here, not bowed_strings.',
                           'Rhodes is a specific electric piano; synth pad/lead are not acoustic piano. Acoustic/electric guitar remain distinct in strict mapping.',
                           'Drums and drum machine, bowed instruments, keyboard timbres, and brass/woodwinds lose subtype distinctions in family reporting.',
                           'Unsupported Train vocabulary and unseen Validation names remain explicit, never score zero.']}


def annotations(row, kind, role='all'):
    if kind == 'genre':
        return [row['genre']]
    if role == 'all':
        return row['lead_instruments'] + row['supporting_instruments']
    return row[role + '_instruments']


def preflight():
    import soundfile as sf
    import importlib.metadata as md
    from evaluation.h1.metrics.pipeline import verify_complete
    OUT.mkdir(parents=True, exist_ok=True)
    verify_complete(PILOT, read(PILOT / 'complete.json'))
    config = read(ROOT / 'evaluation/h1/metrics/configs/audio_metrics.json')
    config['preprocessing'] = read(absolute(config['preprocessing_file']))
    spec = config['models']['essentia_tags']
    assets = {k: v for k,v in spec['assets'].items() if k in ('effnet', 'genre', 'instrument')}
    for value in assets.values():
        if digest(absolute(value['path'])) != value['sha256']:
            raise ValueError('Model SHA mismatch')
    protected_paths = sorted((ROOT / 'evaluation/h1/metrics').rglob('*.py')) + sorted((ROOT / 'evaluation/h1/metrics').rglob('*.json'))
    protected = {str(p.relative_to(ROOT)): digest(p) for p in protected_paths}
    immutable(OUT / 'preflight/protected.json', protected)
    pilot_records = read(PILOT / 'features/essentia_tags.json')['records']
    pilot_groups = {r['annotation_group_id'] for r in pilot_records if r['method'] == 'Reference'}
    metadata = VALID / 'metadata.jsonl'
    rows = []
    for line in metadata.read_text().splitlines():
        if not line.strip():
            continue
        source = json.loads(line)
        audio = (VALID.parent / source['audio']['path']).resolve()
        if not audio.is_relative_to((VALID / 'audio').resolve()):
            raise ValueError('Only Validation audio paths are allowed')
        info, st = sf.info(audio), audio.stat()
        row = {k: source[k] for k in ('id', 'genre', 'emotion')}
        row.update(group_id=source['id'].split('__')[0], split='val', path=str(audio),
                   audio_stat={'size': st.st_size, 'mtime_ns': st.st_mtime_ns},
                   frames=info.frames, sample_rate=info.samplerate, seconds=info.duration,
                   channels=info.channels)
        for key in ('lead_instruments', 'supporting_instruments'):
            value = source[key]
            row[key] = ast.literal_eval(value) if isinstance(value, str) else value
        rows.append(row)
    rows.sort(key=lambda r: r['id'])
    if len(rows) != 625 or len({r['id'] for r in rows}) != 625:
        raise ValueError('Expected exactly 625 unique Validation records')
    split = split_groups(rows, pilot_groups)
    for row in rows:
        row['partition'] = split[row['id']]
    # Every Calibration group contributes exactly one deterministic sensitivity representative.
    representatives = [min(r['id'] for r in rows if r['group_id'] == g) for g in sorted({r['group_id'] for r in rows if r['partition'] == 'calibration'})]
    maps = {k: mapping(k) for k in ('genre', 'instrument')}
    for k,v in maps.items():
        immutable(OUT / 'label_mapping' / (k + '_candidate.json'), v)
    protocol = {'schema': 1, 'seed': SEED, 'validation_metadata': str(metadata), 'metadata_sha': digest(metadata),
                'selection': 'All625 Validation. Genre-stratified group split ~60/40, all previously observed Pilot groups forced to Calibration. No audio score used.',
                'sensitivity_selection': 'Smallest lexicographic image ID in every Calibration group, fixed before inference',
                'sensitivity_ids': representatives, 'pilot_groups': sorted(pilot_groups), 'records': rows,
                'split_counts': dict(Counter(r['partition'] for r in rows)),
                'group_counts': {p: len({r['group_id'] for r in rows if r['partition'] == p}) for p in ('calibration', 'audit')},
                'models': assets, 'mapping_sha': {k: identity(v) for k,v in maps.items()},
                'runtime': {k: md.version(k) for k in ('numpy', 'scipy', 'soundfile', 'essentia-tensorflow')},
                'preprocessing': config['preprocessing'],
                'sensitivity_conditions': ['baseline', 'middle20', 'end20', 'first60', 'gain_00625', 'gain_025'],
                'thresholds': [.05, .10, .15, .20, .30, .40, .50],
                'candidate_policy': 'Keep first20/gain0.125 for fair equal-length comparison. Do not optimize Recall/F1 with incomplete negatives. Candidate metrics use strict and separately named family proxies; adopt no main config changes here.',
                'code_sha': {str(p.relative_to(ROOT)): digest(p) for p in sorted(Path(__file__).parent.glob('*.py')) + [ROOT/'scripts/h1_tag_metrics_review.py', ROOT/'scripts/run_h1_tag_metrics_review.sh']},
                'official_urls': ['https://essentia.upf.edu/models/classification-heads/mtg_jamendo_genre/mtg_jamendo_genre-discogs-effnet-1.json',
                                  'https://essentia.upf.edu/models/classification-heads/mtg_jamendo_instrument/mtg_jamendo_instrument-discogs-effnet-1.json',
                                  'https://essentia.upf.edu/reference/std_TensorflowPredictEffnetDiscogs.html'],
                'test_access': 'none; only explicit valid metadata/audio and saved val Pilot are used'}
    immutable(OUT / 'splits/plan.json', signed(protocol))
    atomic(OUT / 'preflight/summary.json', {'status': 'ready', 'split_counts': protocol['split_counts'], 'group_counts': protocol['group_counts'],
                                        'sensitivity_references': len(representatives), 'plan_sha': identity(protocol),
                                        'short20': sum(r['seconds'] < 20 for r in rows), 'short60': sum(r['seconds'] < 60 for r in rows)})
    return protocol


def plan():
    result = verify_signed(read(OUT / 'splits/plan.json'))
    if digest(VALID / 'metadata.jsonl') != result['metadata_sha']:
        raise ValueError('Validation metadata changed')
    for path, sha in result['code_sha'].items():
        if digest(ROOT / path) != sha:
            raise ValueError('Review implementation changed; start a new review output, do not mix caches')
    for path, sha in read(OUT / 'preflight/protected.json').items():
        if digest(ROOT / path) != sha:
            raise ValueError('Existing AGENTS21 implementation/config changed')
    for model in result['models'].values():
        if digest(absolute(model['path'])) != model['sha256']:
            raise ValueError('Existing model changed')
    return result
