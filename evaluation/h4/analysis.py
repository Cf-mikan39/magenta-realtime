"""Saved H4 events only; failures and missing updates remain in denominators."""
import collections
import csv
import json
from pathlib import Path
import time
from .common import absolute,read,atomic,publish,checked,digest,percentiles,parent,ROOT


def events(folder):
    path=Path(folder)/'events.jsonl'
    return [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []


def gpu_summary(rows):
    rs=[r for r in rows if r['event']=='gpu']
    if not rs:return {'samples':0}
    gaps=[b['t']-a['t'] for a,b in zip(rs,rs[1:])]
    pids=collections.defaultdict(list)
    for r in rs:
        for p in r['processes']:pids[p['pid']].append(p['used_bytes'])
    return {'samples':len(rs),'peak_bytes':max(r['used_bytes'] for r in rs),
        'peak_GB':max(r['used_bytes'] for r in rs)/1e9,'peak_GiB':max(r['used_bytes'] for r in rs)/2**30,
        'used_bytes_distribution':percentiles([r['used_bytes'] for r in rs]),'gpu_percent':percentiles([r['gpu_percent'] for r in rs]),
        'sample_interval_ms':percentiles([v*1000 for v in gaps]),
        'process_peak_bytes':dict((str(k),max(v)) for k,v in pids.items()),
        'process_roles':{str(p['pid']):p.get('role','not recorded in early Pilot') for r in rs for p in r['processes']},
        'meaning':'Maximum sampled NVML used VRAM, not a proof of no sub-sampling spike; includes driver/framework reservations.'}


def trial_summary(rows):
    generated=[r for r in rows if r['event']=='audio_generated'];t0={}
    t2={};rvq_ready={};t3={};t4={};t5={};clock=[];worklet=[]
    for r in rows:
        seq=r.get('sequence')
        if r['event']=='t2_embedding':t2.setdefault(seq,r['t'])
        if r['event']=='t2_rvq_t3':
            t3.setdefault(seq,r.get('t3',r['t']))
            if r.get('t2_rvq') is not None:rvq_ready.setdefault(seq,r['t2_rvq'])
        if r['event']=='t4_send' and seq is not None:t4.setdefault(seq,r['t'])
        if r['event']=='browser':
            if r['kind']=='t0':t0[r['sequence']]=r
            if r['kind']=='clock':clock.append(r['calibration'])
            if r['kind']=='worklet_metrics':worklet.append(r)
            if r['kind']=='t5' and r['frame'].get('sequence') is not None:
                t5.setdefault(r['frame']['sequence'],r['t5_server_seconds'])
    updates=[]
    for seq,row in sorted(t0.items()):
        start=row['t0_server_seconds']
        updates.append({'sequence':seq,'image_id':row.get('image_id'),'t0':start,
            't0_source':row.get('source','browser'),
            'schedule_error_ms':(start-row['scheduled_server_seconds'])*1000 if 'scheduled_server_seconds' in row else row.get('client_ms',0)-row.get('scheduled_ms',0),
            **{key:((times[seq]-start)*1000 if seq in times else None) for key,times in [('embedding_ms',t2),('rvq_ready_ms',rvq_ready),('rvq_apply_ms',t3),('audio_send_ms',t4),('browser_graph_ms_estimate',t5)]},
            'clock_error_bound_ms':row['clock_error_bound_ms']})
    times=[r['compute_ms'] for r in generated]
    error_sequences={r.get('sequence') for r in rows if r['event']=='condition_error'}
    error_sequences.update(r['data'].get('sequence') for r in rows if r['event']=='server_message' and r['data'].get('type')=='visual_error')
    stream_errors=sum(r['event']=='server_message' and r['data'].get('type')=='error' for r in rows)
    result={'frames':len(generated),'compute_ms':percentiles(times),'rtf':percentiles([v/40 for v in times]),
        'deadline_misses':sum(v>40 for v in times),'deadline_miss_rate':sum(v>40 for v in times)/len(times) if times else None,
        'state_initializations':sum(r['state_reset'] for r in generated),
        'submitted_updates':len(t0),'applied_updates':sum(s in t3 for s in t0),'played_updates':sum(s in t5 for s in t0),
        'missing_apply_rate':sum(s not in t3 for s in t0)/len(t0) if t0 else None,
        'latency':{key:percentiles([r[key] for r in updates if r[key] is not None]) for key in ['embedding_ms','rvq_ready_ms','rvq_apply_ms','audio_send_ms','browser_graph_ms_estimate']},
        'updates':updates,'server_underrun_events':sum(r['event']=='server_underrun' for r in rows),
        'server_missing_samples':sum(r.get('missing_samples',0) for r in rows if r['event']=='server_underrun'),
        'audio_write_timeouts':sum(r['event']=='audio_write_timeout' for r in rows),
        'queue_replaced':sum(r['event']=='queue_replaced' for r in rows),
        'condition_errors':len(error_sequences)+stream_errors,
        'upload_errors':sum(r['event']=='browser' and r['kind']=='upload_result' and r['http_status']!=202 for r in rows),
        'negative_latency_counts':{key:sum(u[key] is not None and u[key]<0 for u in updates) for key in ['embedding_ms','rvq_ready_ms','rvq_apply_ms','audio_send_ms','browser_graph_ms_estimate']},
        'clock_offset_drift_ms':clock[-1]['offset_ms']-clock[0]['offset_ms'] if len(clock)>1 else None,
        'clock_calibrations':clock,'gpu':gpu_summary(rows)}
    if worklet:
        result['worklet']={'underruns':max(r['underruns'] for r in worklet),
            'missing_and_rebuffer_samples':max(r.get('h4MissingSamples',0) for r in worklet),
            'missing_and_rebuffer_ms':max(r.get('h4MissingSamples',0) for r in worklet)/48,
            'startup_buffering_ms':max(r.get('h4StartupSamples',0) for r in worklet)/48,
            'buffer_ms':percentiles([r['bufferMs'] for r in worklet]),
            'scope':'AudioWorklet graph; headless output, not physical speaker timing'}
    sent=[r['frame_id'] for r in rows if r['event']=='t4_send' and r.get('frame_id') is not None]
    played=[r['frame']['frame_id'] for r in rows if r['event']=='browser' and r['kind']=='t5' and r['frame'].get('frame_id') is not None]
    result['frame_tracking']={'sent_frames':len(sent),'played_frames':len(played),
        'sent_out_of_order':sum(b<=a for a,b in zip(sent,sent[1:])),
        'played_out_of_order':sum(b<=a for a,b in zip(played,played[1:])),
        'sent_internal_gaps':sum(max(0,b-a-1) for a,b in zip(sent,sent[1:])),
        'played_internal_gaps':sum(max(0,b-a-1) for a,b in zip(played,played[1:])),
        'unplayed_sent_frames_including_shutdown_tail':len(set(sent)-set(played))}
    return result


def aggregate(c):
    root=absolute(c['output']);value={'schema':'h4_summary_v1','created_unix':time.time(),'A':{},'B':{},'C':{},'failures':{},'gemini_real_measured':False}
    for method in c['methods']+['V1_mock']:
        path=root/'A'/method/'samples.json'
        if not path.exists():continue
        samples=read(path);steady=[r for r in samples if not r['warmup']];success=[r for r in steady if r['status']=='complete']
        stages={key:percentiles([r['stages'][key] for r in success if key in r['stages']]) for key in {k for r in success for k in r['stages']}}
        erows=events(path.parent)
        sample_events=[r for r in erows if r['event']=='condition_sample' and not r['warmup']]
        steady_gpu= gpu_summary([r for r in erows if sample_events and sample_events[0]['t']<=r['t']<=sample_events[-1]['t']])
        value['A'][method]={'success':len(success),'attempted':len(steady),'failures':len(steady)-len(success),
            'latency_ms':percentiles([r['latency_ms'] for r in success]),'stages_ms':stages,
            'first_inference':samples[0] if samples else None,'warmup_samples':sum(r['warmup'] for r in samples),
            'gpu':gpu_summary(erows),'steady_gpu':steady_gpu,
            'mock_local_pipeline_only':method.endswith('_mock')}
    for folder in (root/'B').glob('*') if (root/'B').exists() else []:
        value['B'][folder.name]=gpu_summary(events(folder))
        child=events(root/'C'/folder.name)
        starts=[r['t'] for r in child if r['event']=='t2_rvq_t3'] or [r['t'] for r in child if r['event']=='server_ready']
        ends=[r['t'] for r in child if r['event']=='trial_end']
        if starts and ends:
            value['B'][folder.name]['steady_after_first_condition']=gpu_summary([r for r in events(folder) if min(starts)<=r['t']<=max(ends)])
    for folder in (root/'C').glob('*') if (root/'C').exists() else []:
        rows=events(folder);groups=collections.defaultdict(list)
        for row in rows:
            if row.get('trial') is not None:groups[row['trial']].append(row)
        value['C'][folder.name]={name:trial_summary(rs) for name,rs in groups.items()}
        value['C'][folder.name]['full_gpu']=gpu_summary(rows)
    for p in root.glob('**/orchestration.json'):value['failures'][str(p.relative_to(root))]=read(p)
    value['gemini_real_measured']='V1' in value['A'] or 'V1' in value['C']
    out=root/'summary.json';atomic(out,value)
    flat=[]
    for method,trials in value['C'].items():
        for trial,v in trials.items():
            if trial=='full_gpu':continue
            flat.append({'method':method,'trial':trial,'frames':v['frames'],'rtf_mean':v['rtf']['mean'],'rtf_p95':v['rtf']['p95'],
                'deadline_miss_rate':v['deadline_miss_rate'],'server_underruns':v['server_underrun_events'],
                'browser_underruns':v.get('worklet',{}).get('underruns'),
                'condition_apply_p95_ms':v['latency']['rvq_apply_ms']['p95'],'browser_graph_p95_ms':v['latency']['browser_graph_ms_estimate']['p95'],
                'submitted':v['submitted_updates'],'applied':v['applied_updates']})
    if flat:
        with (root/'trials.csv').open('w') as f:
            w=csv.DictWriter(f,list(flat[0]));w.writeheader();w.writerows(flat)
    return {'output':str(out),'A_methods':list(value['A']),'C_methods':list(value['C'])}


def source_pins():
    paths=list((ROOT/'evaluation/h4').glob('*.py'))+[ROOT/'evaluation/h4/config.json',ROOT/'evaluation/h4/browser_requirements.txt']
    paths+=list((ROOT/'examples/linux_web/h4').glob('*'))+[ROOT/'scripts/h4_realtime_benchmark.py',ROOT/'scripts/run_h4_realtime_benchmark.sh']
    return {str(p):digest(p) for p in paths if p.is_file()}


def freeze(c):
    root=absolute(c['output']);parent(c);aggregate(c)
    pilot=read(root/'pilot_orchestration.json')
    if pilot['status'] not in ['complete','complete_with_failures']:raise ValueError('Complete Pilot inventory required')
    value={'config':c,'sources':source_pins(),'selection_sha':digest(root/'selection.json'),
        'pilot_sha':digest(root/'pilot_orchestration.json'),'main_policy':'Fixed before main: repeated same Validation sequence, no image/model/prompt tuning; all failed methods retained.',
        'gemini':'User-managed explicit flag/key/cumulative cap; no assistant API calls'}
    publish(root/'freeze.json',value);return {'status':'frozen','path':str(root/'freeze.json')}


def require_freeze(c):
    value=checked(absolute(c['output'])/'freeze.json')
    if value['config']!=c or value['sources']!=source_pins():raise ValueError('H4 main freeze differs; do not auto-refreeze')
    if value['selection_sha']!=digest(absolute(c['output'])/'selection.json'):raise ValueError('H4 selected images changed')


def verify(c):
    root=absolute(c['output']);parent(c);count=0
    for path in root.glob('**/manifest.json'):
        m=checked(path)
        for source,sha in m['sources'].items():
            if digest(path.parent/'source_snapshot'/sha)!=sha:raise ValueError('Recorded source snapshot changed')
        count+=1
    cases=0
    for path in root.glob('C/*/orchestration.json'):
        value=read(path)
        for relative,sha in value.get('files_sha256',{}).items():
            if digest(path.parent/relative)!=sha:raise ValueError('Saved case changed: '+str(path.parent/relative))
        if value.get('gpu_events_sha256'):
            if digest(root/'B'/path.parent.name/'events.jsonl')!=value['gpu_events_sha256']:raise ValueError('GPU trace changed')
        cases+=1
    if (root/'freeze.json').exists():require_freeze(c)
    return {'status':'valid','manifests':count,'case_inventories':cases,'H1_H3_parent_sources':'valid'}
