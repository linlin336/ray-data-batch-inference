"""Ray Data / ResNet50: one local Ray cluster, cold actors per job."""
from pathlib import Path
import argparse, csv, json, os, time, random, gc, math, sys, hashlib, shutil
import numpy as np
import ray, ray.data
from operators import Predict, cpu, ROOT
from monitor import Monitor, cards

def rows(batch):
    return [dict(zip(batch,vals)) for vals in zip(*batch.values())]

def run(out,ids,allowed,cfg,rep):
    mode,g,w,b=cfg
    name=f'{mode}_G{g}_W{w}_B{b}_R{rep}'
    print('START',name,time.ctime(),flush=True)
    gc.collect()
    if shutil.disk_usage(ROOT).free < 1.0*2**30: raise RuntimeError('low disk space')
    for _ in range(100):
        if ray.available_resources().get('GPU',0)>=len(allowed): break
        time.sleep(.1)
    timer=Monitor(allowed)
    start=time.time()
    try:
        if mode=='A0':
            actor=ray.remote(num_gpus=1,num_cpus=1)(Predict).remote(allowed,b)
            result=[]
            for i in range(0,len(ids),b):
                batch=cpu({'sample_id':np.array(ids[i:i+b])})
                result.extend(rows(ray.get(actor.__call__.remote(batch))))
            ray.kill(actor)
        else:
            ds=ray.data.from_items([{'sample_id':i} for i in ids],override_num_blocks=math.ceil(len(ids)/128))
            ds=ds.map_batches(cpu,batch_size=128,batch_format='numpy',num_cpus=1,concurrency=w)
            if mode=='A1': ds=ds.materialize()
            infer=ds.map_batches(Predict,fn_constructor_args=(allowed,b),batch_size=b,batch_format='numpy',
                                 num_gpus=1,concurrency=g)
            result=infer.take_all()
        with (out/(name+'.csv')).open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=list(result[0]))
            wr.writeheader()
            wr.writerows(result)
        end=time.time()
    finally:
        mon=timer.finish(out/(name+'.monitor.json'))
    if mode!='A0': (out/(name+'.stats.txt')).write_text(infer.stats())
    assert sorted(int(r['sample_id']) for r in result)==sorted(ids)
    used=sorted(set(int(r['gpu']) for r in result))
    assert len(used)==g,(name,used)
    first=min(r['gpu0'] for r in result)
    last=max(r['gpu1'] for r in result)
    cpu_end=max(r['cpu1'] for r in result)
    counts={i:sum(r['gpu']==i for r in result) for i in used}
    assert all(0<=r['pred']<1000 for r in result)
    info=dict(run=name,mode=mode,g=g,w=w,b=b,rep=rep,n=len(ids),start=start,seconds=end-start,
              ips=len(ids)/(end-start),first=first-start,last=last-start,cpu_done=cpu_end-start,
              window_ips=len(ids)/(last-first),cards=used,counts=counts,
              actor_load=max(float(r['ready']-r['init']) for r in result),
              alloc_mib=max(r['alloc'] for r in result)/2**20,reserved_mib=max(r['reserved'] for r in result)/2**20,
              store_mib=max(r['store_mib'] for r in mon),spill_mib=mon[-1]['spill_mib']-mon[0]['spill_mib'],
              private_mib=max(r['private_mib'] for r in mon),
              own_mib=max(r['gpu'][i][2] for r in mon for i in used),
              device_util=float(np.mean([r['gpu'][i][0] for r in mon for i in used])),
              device_idle=float(np.mean([r['gpu'][i][0]<10 for r in mon for i in used])))
    line=json.dumps(info,default=lambda x:x.item())
    with (out/'runs.jsonl').open('a') as f: print(line,file=f)
    print('DONE',name,round(info['ips'],1),counts,round(info['seconds'],2),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('output')
    ap.add_argument('--n',type=int,default=5000)
    ap.add_argument('--reps',type=int,default=3)
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    out=ROOT/'results'/args.output
    out.mkdir(parents=True,exist_ok=False)
    allowed=cards()
    ids=json.loads((ROOT/'data/ids.json').read_text())[:args.n]
    assert 0<len(ids)==args.n<=10000
    (out/'config.json').write_text(json.dumps(dict(args=vars(args),allowed=allowed,seed=42,
        manifest=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),ray=ray.__version__,
        code={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.py')}),indent=2))
    ray.init(address='local',include_dashboard=False,num_cpus=12,num_gpus=len(allowed),
             object_store_memory=4*1024**3,_node_ip_address='127.0.0.1',log_to_driver=False)
    ray.data.DataContext.get_current().enable_progress_bars=False
    try:
        main_g=min(2,len(allowed))
        configs=[('A0',1,1,32),('A1',1,4,32),('A2',1,4,32)]
        if not args.smoke:
            if main_g>1: configs.append(('A1',2,4,32))
            configs+=[('A2',g,4,32) for g in range(2,len(allowed)+1)]
            configs+=[('A2',main_g,w,32) for w in [1,2,8]]
            configs+=[('A2',main_g,4,b) for b in [8,16,64,128]]
        for rep in range(1,args.reps+1):
            if not args.smoke: random.Random(42+rep).shuffle(configs)
            for cfg in configs: run(out,ids,allowed,cfg,rep)
    finally: ray.shutdown()
