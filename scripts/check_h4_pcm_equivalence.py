#!/usr/bin/env python3
"""Same-instance original/instrumented producer equivalence, not a latency trial."""
import asyncio
import hashlib
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from types import SimpleNamespace
from evaluation.h4.common import config,absolute,checked_parent,atomic,digest
from evaluation.h4.orchestrate import wait_idle
from evaluation.h4.server import Runtime,original_web


def main():
    from magenta_rt import MagentaRT2Jax
    from magenta_rt.realtime_server import JaxRealtimeProducer,MidiConditioning,DrumConditioning,SamplingConditioning,PerformanceConditioning,PromptSnapshot
    c=config();r=checked_parent(c);wait_idle();out=absolute(c['output'])/'overhead/same_process';out.mkdir(parents=True,exist_ok=True)
    mrt=MagentaRT2Jax(checkpoint=r['models']['mrt2_checkpoint'],**r['config']['generation'])
    rt=Runtime(c,'MRT2',out,mrt);web=original_web();rt.bindings(web)
    results={};waves={}
    class Sink:
        def __init__(self):self.parts=[];self.producer=None
        def write(self,samples,timeout=None):
            self.parts.append(samples.copy())
            if len(self.parts)==50:self.producer._stop_event.set()
            return True
        def close(self):pass
    try:
        for label,cls in [('on1',web.JaxRealtimeProducer),('off1',JaxRealtimeProducer),('off2',JaxRealtimeProducer),('on2',web.JaxRealtimeProducer)]:
            sink=Sink();p=cls(mrt=mrt,prompt=SimpleNamespace(get=lambda:PromptSnapshot('unconditional',None,0)),ring_buffer=sink,
                midi=MidiConditioning(),drums=DrumConditioning(),sampling=SamplingConditioning(temperature=mrt.temperature,top_k=mrt.top_k),
                performance=PerformanceConditioning(base_cfg_notes=mrt.cfg_notes))
            sink.producer=p;p.run()
            if p.error:raise p.error
            z=np.concatenate(sink.parts);waves[label]=z
            results[label]={'frames':len(sink.parts),'sha256':hashlib.sha256(z.tobytes()).hexdigest()}
        comparisons={}
        for a,b in [('on1','off1'),('off1','off2'),('on1','on2')]:
            comparisons[a+'_'+b]={'bitwise_equal':bool(np.array_equal(waves[a],waves[b])),
                'max_abs_difference':float(np.max(np.abs(waves[a]-waves[b])))}
        value={'meaning':'Same MRT2 instance, parameters, compiled executables and initial-state procedure. Original JaxRealtimeProducer.run; recording sink avoids FIFO pacing only for output-equivalence validation. No performance scores derived.',
            'results':results,'comparisons':comparisons,'all_equal':all(v['bitwise_equal'] for v in comparisons.values()),
            'script_sha256':digest(__file__),'gemini_calls':0}
        atomic(absolute(c['output'])/'overhead/same_process_equivalence.json',value)
        print(value)
    finally:asyncio.run(rt.close())


if __name__=='__main__':main()
