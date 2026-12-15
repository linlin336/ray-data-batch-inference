"""Extra paired test: Ray Data -> iter_batches -> one persistent Ray Core GPU Actor."""
import os, time, json, csv, gc
import ray, ray.data
from operators import ROOT, cpu, Predict
from monitor import Monitor, cards
from bench import rows
import argparse

class Resident(Predict):
    def ping(self): return self.card

def trial(mode,rep):
    gc.collect()
    name=f'{mode}_G1_W4_B32_R{rep}'
    timer=Monitor(allowed)
    start=time.time()
    try:
        ds=ray.data.from_items([{'sample_id':i} for i in ids],override_num_blocks=40)
        ds=ds.map_batches(cpu,batch_size=128,batch_format='numpy',concurrency=4,num_cpus=1)
        if mode=='A1': ds=ds.materialize()
        result=[]
        for batch in ds.iter_batches(batch_size=32,batch_format='numpy',prefetch_batches=2):
            result.extend(rows(ray.get(actor.__call__.remote(batch))))
        with (out/(name+'.csv')).open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=list(result[0]))
            wr.writeheader()
            wr.writerows(result)
        end=time.time()
    finally: mon=timer.finish(out/(name+'.monitor.json'))
    assert sorted(int(r['sample_id']) for r in result)==sorted(ids)
    assert {r['gpu'] for r in result}=={gpu}
    first=min(r['gpu0'] for r in result)
    last=max(r['gpu1'] for r in result)
    info=dict(run=name,mode=mode,g=1,w=4,b=32,rep=rep,n=len(ids),start=start,seconds=end-start,
        ips=len(ids)/(end-start),first=first-start,last=last-start,cpu_done=max(r['cpu1'] for r in result)-start,
        window_ips=len(ids)/(last-first),cards=[gpu],counts={gpu:len(ids)},actor_load=0,
        alloc_mib=max(r['alloc'] for r in result)/2**20,reserved_mib=max(r['reserved'] for r in result)/2**20,
        store_mib=max(r['store_mib'] for r in mon),spill_mib=mon[-1]['spill_mib']-mon[0]['spill_mib'],
        private_mib=max(r['private_mib'] for r in mon),own_mib=max(r['gpu'][gpu][2] for r in mon),
        device_util=sum(r['gpu'][gpu][0] for r in mon)/len(mon),
        device_idle=sum(r['gpu'][gpu][0]<10 for r in mon)/len(mon))
    with (out/'runs.jsonl').open('a') as f: print(json.dumps(info,default=lambda x:x.item()),file=f)
    print('DONE',name,round(info['ips'],2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output')
    args=parser.parse_args()
    out=ROOT/'results'/args.output
    out.mkdir(parents=True,exist_ok=False)
    ids=json.loads((ROOT/'data/ids.json').read_text())[:5000]
    assert len(ids)==5000
    allowed=cards()
    assert len(allowed)==1,'Set CUDA_VISIBLE_DEVICES to exactly one physical card'
    ray.init(address='local',include_dashboard=False,num_cpus=12,num_gpus=1,
             object_store_memory=4*1024**3,_node_ip_address='127.0.0.1',log_to_driver=False)
    ray.data.DataContext.get_current().enable_progress_bars=False
    try:
        actor=ray.remote(num_gpus=1,num_cpus=1)(Resident).remote(allowed,32)
        gpu=ray.get(actor.ping.remote())
        print('Resident on GPU',gpu)
        ray.data.from_items([{'sample_id':i} for i in ids[:512]],override_num_blocks=4).map_batches(
            cpu,batch_size=128,batch_format='numpy',concurrency=4,num_cpus=1).materialize()
        for rep in range(1,4):
            for mode in (['A1','A2'] if rep%2 else ['A2','A1']):
                trial(mode,rep)
    finally: ray.shutdown()
