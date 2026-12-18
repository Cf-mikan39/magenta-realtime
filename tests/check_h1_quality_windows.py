"""Audit the actual official window helpers using synthetic arrays only."""
import argparse
import ast
import json
from pathlib import Path
import random
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.h1_quality.common import config,absolute


def check(backend):
    import numpy as np
    import torch
    c=config()
    if backend=='audiobox':
        from audiobox_aesthetics.infer import make_inference_batch
        wave=torch.linspace(-.1,.1,320000).unsqueeze(0)
        windows,masks,weights,bids=make_inference_batch([wave],sample_rate=16000)
        assert len(windows)==2 and weights==[1.,1.] and bids==[0,0]
        assert all(mask.all() for mask in masks)
        assert torch.equal(torch.cat(windows,dim=-1),wave)
        return {'backend':backend,'samples':320000,'windows':2,'window_samples':[160000,160000],
                'padding_samples':0,'official_weights':weights,'wave_preserved':True,'model_inferences':0}
    import torchaudio
    path=absolute(c['backends']['muq']['source_directory'])/'src/data.py'
    module=ast.parse(path.read_text())
    processor=next(node for node in module.body if isinstance(node,ast.ClassDef) and node.name=='AudioProcessor')
    # Isolate the unchanged official helper from training-only datasets/sklearn
    # imports. This does not alter vendor source or inference behavior.
    isolated=ast.Module(body=[processor],type_ignores=[])
    namespace={'np':np,'torch':torch,'torchaudio':torchaudio,'random':random}
    exec(compile(ast.fix_missing_locations(isolated),str(path),'exec'),namespace)
    process=namespace['AudioProcessor'](target_sr=24000,clip_samples=240000)
    wave=np.linspace(-.1,.1,480000,dtype=np.float32)
    center=process.process(wave,24000,mode='center').numpy()
    assert np.array_equal(center,wave[120000:360000])
    for half in (wave[:240000],wave[240000:]):
        assert np.array_equal(process.process(half,24000,mode='center').numpy(),half)
    return {'backend':backend,'official_full20_center_crop_seconds':[5,15],
            'explicit_10s_windows_unchanged_by_helper':True,'padding_samples':0,'model_inferences':0}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--backend',choices=('muq','audiobox'),required=True)
    print(json.dumps(check(parser.parse_args().backend)))
