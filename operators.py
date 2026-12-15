import os, time
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent

def cpu(batch):
    start=time.time()
    ids=batch["sample_id"]
    imgs=np.empty((len(ids),224,224,3),dtype=np.uint8)
    for k,i in enumerate(ids):
        with Image.open(ROOT/'data/png'/f'{i}.png') as im:
            imgs[k]=np.asarray(im.resize((232,232),Image.Resampling.BILINEAR).crop((4,4,228,228)))
    return dict(sample_id=ids,image=imgs,cpu0=np.full(len(ids),start),cpu1=np.full(len(ids),time.time()),
                cpu_pid=np.full(len(ids),os.getpid()))

class Predict:
    def __init__(self, allowed, b):
        self.init=time.time()
        import torch, torchvision
        self.t=torch
        torch.set_num_threads(1)
        uuid=str(torch.cuda.get_device_properties(0).uuid).lower().replace('gpu-','')
        self.card=allowed[uuid]
        net=torchvision.models.resnet50(weights=None)
        net.load_state_dict(torch.load(ROOT/'models/resnet50-11ad3fa6.pth',map_location='cpu',weights_only=True))
        self.net=net.eval().half().cuda()
        self.mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
        self.std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
        with torch.inference_mode():
            for _ in range(2):
                self.net(torch.zeros((b,3,224,224),device='cuda',dtype=torch.float16))
        torch.cuda.synchronize()
        self.ready=time.time()

    def __call__(self,batch):
        t=self.t
        st=time.time()
        t.cuda.reset_peak_memory_stats()
        with t.inference_mode():
            x=t.as_tensor(np.asarray(batch["image"]),device="cuda").permute(0,3,1,2).contiguous()
            x=((x.float()/255-self.mean)/self.std).half()
            pred=self.net(x).argmax(1).cpu().numpy()
            del x
        en=time.time()
        info={'gpu':self.card,'gpu_pid':os.getpid(),'init':self.init,'ready':self.ready,'gpu0':st,'gpu1':en,
              'alloc':t.cuda.max_memory_allocated(),'reserved':t.cuda.max_memory_reserved()}
        return {**{k:batch[k] for k in ('sample_id','cpu0','cpu1','cpu_pid')}, 'pred':pred,
                **{k:np.full(len(pred),v) for k,v in info.items()}}
