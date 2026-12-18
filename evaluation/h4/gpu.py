"""Read-only NVML, 50ms target; sampled peak is not an absolute hardware maximum."""
import ctypes as C
import threading
import time
from pathlib import Path


class Memory(C.Structure):
    _fields_ = [('total',C.c_ulonglong),('free',C.c_ulonglong),('used',C.c_ulonglong)]
class Util(C.Structure):
    _fields_ = [('gpu',C.c_uint),('memory',C.c_uint)]
class Process(C.Structure):
    _fields_ = [('pid',C.c_uint),('usedGpuMemory',C.c_ulonglong),('gpuInstanceId',C.c_uint),('computeInstanceId',C.c_uint)]


class GPU:
    def __init__(self):
        self.lib = C.CDLL('libnvidia-ml.so.1'); self.check(self.lib.nvmlInit_v2())
        self.handle = C.c_void_p(); self.check(self.lib.nvmlDeviceGetHandleByIndex_v2(0,C.byref(self.handle)))
        self.roles={}
    def check(self, code):
        if code: raise RuntimeError('NVML error '+str(code))
    def info(self):
        name=C.create_string_buffer(128);driver=C.create_string_buffer(128);cuda=C.c_int()
        self.check(self.lib.nvmlDeviceGetName(self.handle,name,128))
        self.check(self.lib.nvmlSystemGetDriverVersion(driver,128))
        self.check(self.lib.nvmlSystemGetCudaDriverVersion_v2(C.byref(cuda)))
        return {'name':name.value.decode(),'driver':driver.value.decode(),'cuda_driver_api':cuda.value,
                'api':'NVML ctypes, memory info v1 and compute-running-processes v2'}
    def sample(self):
        mem=Memory(); util=Util(); self.check(self.lib.nvmlDeviceGetMemoryInfo(self.handle,C.byref(mem)))
        self.check(self.lib.nvmlDeviceGetUtilizationRates(self.handle,C.byref(util)))
        count=C.c_uint(64); processes=(Process*64)()
        code=self.lib.nvmlDeviceGetComputeRunningProcesses_v2(self.handle,C.byref(count),processes)
        records=[]
        if code==0:
            for p in processes[:count.value]:
                if p.pid not in self.roles:
                    try:
                        command=(Path('/proc')/str(p.pid)/'cmdline').read_bytes()
                        name=(Path('/proc')/str(p.pid)/'comm').read_text().strip()
                        role='Ollama' if b'llama-server' in command or b'ollama' in command else 'Projection/Torch' if b'evaluation.h4.direct_worker' in command else 'MRT2/JAX + CPU MusicCoCa' if b'h4_realtime_benchmark' in command else 'other'
                        self.roles[p.pid]={'process_name':name,'role':role}
                    except OSError:self.roles[p.pid]={'process_name':'unknown','role':'unknown'}
                records.append({'pid':p.pid,'used_bytes':p.usedGpuMemory,**self.roles[p.pid]})
        return {'used_bytes':mem.used,'total_bytes':mem.total,'gpu_percent':util.gpu,
            'processes':records,
            'process_query_status':code}


class Monitor:
    def __init__(self, events, interval=.05):
        self.events=events; self.interval=interval; self.stop_event=threading.Event();self.gpu=GPU()
        self.thread=threading.Thread(target=self.run,daemon=True)
    def start(self): self.thread.start()
    def run(self):
        while not self.stop_event.is_set():
            t=time.perf_counter()
            try:self.events.emit('gpu',**self.gpu.sample(),sampling_target_seconds=self.interval)
            except Exception as e:self.events.emit('gpu_error',exception_type=type(e).__name__)
            self.stop_event.wait(max(0,self.interval-(time.perf_counter()-t)))
    def close(self):self.stop_event.set();self.thread.join(5)
