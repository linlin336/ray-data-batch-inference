"""Check cross-run Top-1 disagreements against FP32 re-evaluation of only the affected IDs."""
from pathlib import Path
import torch, torchvision
import numpy as np
import pandas as pd
import sys
from operators import cpu,ROOT
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
out=ROOT/'results'/sys.argv[1]
tables={}
for folder in sys.argv[1:]:
    d=ROOT/'results'/folder
    for name in pd.read_csv(d/'metrics.csv').run:
        tables[folder+'/'+name]=pd.read_csv(d/(name+'.csv')).set_index('sample_id').pred
df=pd.DataFrame(tables).sort_index()
assert not df.isna().any().any() and len(df)==5000
changed=df[df.nunique(axis=1)>1]
print('changed IDs',len(changed),'of',len(df))
changed.to_csv(out/'disagreement.csv')
if not len(changed): sys.exit()
net=torchvision.models.resnet50(weights=None)
net.load_state_dict(torch.load(ROOT/'models/resnet50-11ad3fa6.pth',map_location='cpu',weights_only=True))
net=net.eval().cuda()
x=torch.as_tensor(cpu({'sample_id':changed.index.to_numpy()})['image'],device='cuda')
x=x.permute(0,3,1,2).contiguous().float()/255
x=(x-torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None])/torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
with torch.inference_mode():
    logits=net(x)
    vals,top=logits.topk(2,dim=1)
records=[]
for i,(sid,r) in enumerate(changed.iterrows()):
    observed=sorted(set(map(int,r)))
    records.append(dict(sample_id=sid,fp32_first=top[i,0].item(),fp32_second=top[i,1].item(),
                        fp32_margin=(vals[i,0]-vals[i,1]).item(),predictions=observed,
                        within_fp32_top2=set(observed).issubset(top[i].tolist())))
tab=pd.DataFrame(records)
tab.to_csv(out/'audit.csv',index=False)
print('within FP32 top2',tab.within_fp32_top2.sum(),'largest margin',tab.fp32_margin.max())
