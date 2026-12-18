"""Per-sample immutable results and strict resume checks."""
import math
from .common import atomic, digest, identity, read

REQUIRED = {'muq':{'MI','MI_window1','MI_window2','TA','TA_window1','TA_window2','MI_second_minus_first'},
            'audiobox':{'PQ','CE','PC','CU'}}


def score_values(backend, scores):
    if set(scores) != REQUIRED[backend]:
        raise ValueError('Missing/foreign output head: '+backend)
    if any(isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value)
           for value in scores.values()):
        raise ValueError('Nonfinite/invalid score; never replace it with zero')
    if backend == 'muq':
        for head in ('MI','TA'):
            if scores[head] != (scores[head+'_window1']+scores[head+'_window2'])/2:
                raise ValueError('Incorrect two-window arithmetic mean')
        if scores['MI_second_minus_first'] != scores['MI_window2']-scores['MI_window1']:
            raise ValueError('Incorrect MI half difference')


def publish(path, contract, backend, row, scores, audit, operational):
    score_values(backend,scores)
    value={'status':'complete','contract':contract,'backend':backend,'input':row,
           'scores':scores,'audio':audit,'operational':operational,
           'model_identity':operational.get('model_identity')}
    value['record_sha256']=identity(value)
    atomic(path,value,immutable=True)
    return value


def checked(path, contract, backend, row, *, check_audio=False):
    value=read(path)
    if (value.get('status')!='complete' or value.get('contract')!=contract or
        value.get('backend')!=backend or value.get('input')!=row or
        value.get('record_sha256')!=identity({k:v for k,v in value.items() if k!='record_sha256'})):
        raise ValueError('Saved score/config/model/input mismatch: '+str(path))
    score_values(backend,value['scores'])
    if check_audio and digest(row['path'])!=row['audio_sha']:
        raise ValueError('Audio changed since quality scoring: '+row['sample_id'])
    return value
