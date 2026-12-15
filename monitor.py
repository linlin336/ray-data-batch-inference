import os, time, threading, psutil, json
import pynvml as nv
from ray._private.internal_api import get_memory_info_reply
from ray._private.state import state
MiB=2**20

def cards():
    nv.nvmlInit()
    names={}
    for card in map(int,os.environ['CUDA_VISIBLE_DEVICES'].split(',')):
        h=nv.nvmlDeviceGetHandleByIndex(card)
        uuid=nv.nvmlDeviceGetUUID(h).lower().replace('gpu-','')
        names[uuid]=card
    return names

class Monitor:
    def __init__(self,allowed):
        self.stop=threading.Event()
        self.rows=[]
        self.handles={i:nv.nvmlDeviceGetHandleByIndex(i) for i in allowed.values()}
        self.proc=psutil.Process()
        self.thread=threading.Thread(target=self.loop,daemon=True)
        self.sample()
        self.thread.start()

    def sample(self):
        data={}
        pids={self.proc.pid}
        rss=0
        for p in self.proc.children(recursive=True)+[self.proc]:
            try:
                pids.add(p.pid)
                m=p.memory_info()
                rss+=max(0,m.rss-m.shared)
            except psutil.Error: pass
        for card,h in self.handles.items():
            procs=nv.nvmlDeviceGetComputeRunningProcesses(h)
            data[card]=[nv.nvmlDeviceGetUtilizationRates(h).gpu,nv.nvmlDeviceGetMemoryInfo(h).used//MiB,
                        sum(p.usedGpuMemory or 0 for p in procs if p.pid in pids)//MiB]
        store=get_memory_info_reply(state).store_stats
        self.rows.append(dict(ts=time.time(),gpu=data,private_mib=rss/MiB,host_cpu=psutil.cpu_percent(),
                              store_mib=store.object_store_bytes_used/MiB,spill_mib=store.spilled_bytes_total/MiB))
    def loop(self):
        while not self.stop.wait(.20):
            self.sample()
    def finish(self,path):
        self.stop.set()
        self.thread.join()
        self.sample()
        path.write_text(json.dumps(self.rows))
        return self.rows
