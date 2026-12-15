"""Regenerate aggregate CSVs from per-sample output and monitor logs."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

def union(frame,part):
    intervals=frame[[part+'0',part+'1']].drop_duplicates().sort_values(part+'0')
    spans=[]
    for x,y in intervals.itertuples(index=False,name=None):
        if spans and x<=spans[-1][1]: spans[-1][1]=max(spans[-1][1],y)
        else: spans.append([x,y])
    return spans

def total(xs):
    return sum(y-x for x,y in xs)

def summarize(folder):
    records=[]
    ids=json.loads((Path('data')/'ids.json').read_text()) if Path('data/ids.json').exists() else None
    meta=json.loads((folder/'config.json').read_text()) if (folder/'config.json').exists() else {}
    ref=None
    logs=[json.loads(line) for line in (folder/'runs.jsonl').read_text().splitlines()]
    logs.sort(key=lambda x:(x['mode'],x['g'],x['w'],abs(x['b']-32),x['rep']))
    for r in logs:
        f=folder/(r['run']+'.csv')
        table=pd.read_csv(f)
        current=table.set_index('sample_id').pred.sort_index()
        assert len(current)==r['n'] and current.index.is_unique and current.between(0,999).all(),f
        if ids:
            assert list(current.index)==sorted(ids[:r['n']]),f
            if 'manifest' in meta:
                assert hashlib.sha256(json.dumps(ids[:r['n']]).encode()).hexdigest()==meta['manifest']
        if ref is None: ref=current
        assert current.index.equals(ref.index)
        r['different_top1']=int((current!=ref).sum())
        assert sorted(table.gpu.unique())==r['cards'] and len(r['cards'])==r['g'],f
        assert {str(k):v for k,v in table.gpu.value_counts().items()}==r['counts'],f
        assert (table.gpu0>=table.cpu1).all() and (table.gpu0>=table.ready).all(),f
        assert (table.gpu1>=table.gpu0).all() and (table.cpu1>=table.cpu0).all(),f
        assert table.groupby(['gpu','gpu0']).size().max()<=r['b']
        mon=json.loads((folder/(r['run']+'.monitor.json')).read_text())
        assert mon[0]['ts']<=r['start'] and mon[-1]['ts']>=r['start']+r['seconds']-.001
        samples=[float(x['gpu'][str(i)][2]) for i,sub in table.groupby('gpu') for x in mon
                 if sub.gpu0.min()<=x['ts']<=sub.gpu1.max()]
        r['active_mib']=max(samples,default=float('nan'))
        cpu=union(table,'cpu')
        gpu=union(table,'gpu')
        r['overlap_s']=sum(max(0,min(b,d)-max(a,c)) for a,b in cpu for c,d in gpu)
        if r['mode']=='A1': assert gpu[0][0]>=cpu[-1][1] and not r['overlap_s']
        r['cpu_span_s']=total(cpu)
        r['gpu_span_s']=total(gpu)
        r['batches']=len(table[['gpu','gpu0']].drop_duplicates())
        r['post_gpu_s']=r['seconds']-r['last']
        r['host_cpu_pct']=np.mean([x['host_cpu'] for x in mon])
        r['monitor_samples']=len(mon)
        r['cpu_tasks']=table.cpu0.nunique()
        r['gpu_udf_fraction']=sum(total(union(part,'gpu')) for _,part in table.groupby('gpu'))/r['g']/r['seconds']
        r['ref']=logs[0]['run']
        records.append(r)
    runs=pd.DataFrame(records)
    assert runs.run.is_unique
    runs.to_csv(folder/'metrics.csv',index=False,float_format='%.6f')
    keys=['mode','g','w','b']
    grouped=runs.groupby(keys)
    med=grouped.median(numeric_only=True).drop(columns=['rep','start'])
    med['reps']=grouped.size()
    med['ips_min']=grouped.ips.min()
    med['ips_max']=grouped.ips.max()
    med['max_diff']=grouped.different_top1.max()
    med['max_active_mib']=grouped.active_mib.max()
    med['max_own_mib']=grouped.own_mib.max()
    med['max_alloc_mib']=grouped.alloc_mib.max()
    med['max_reserved_mib']=grouped.reserved_mib.max()
    med['max_spill_mib']=grouped.spill_mib.max()
    med.to_csv(folder/'summary.csv',float_format='%.5f')
    print(folder,len(runs),'runs',runs.n.sum(),'validated IDs, reference:',logs[0]['run'])
    print(med[['reps','seconds','ips','ips_min','ips_max','overlap_s','max_diff','max_own_mib']].round(2))
    return med

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('directories',nargs='+',type=Path)
    for directory in ap.parse_args().directories: summarize(directory)
