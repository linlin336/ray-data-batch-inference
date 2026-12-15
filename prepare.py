"""Verify sources before parsing. Use a fixed prefix of a seeded test-set permutation."""
from pathlib import Path
import hashlib, tarfile, pickle, urllib.request, json
import numpy as np
from PIL import Image
from io import BytesIO

def fetch(name, digest, urls):
    p=Path(name)
    p.parent.mkdir(exist_ok=True)
    def valid(f):
        return f.exists() and hashlib.sha256(f.read_bytes()).hexdigest().startswith(digest)
    if valid(p): return p
    for url in urls:
        tmp=p.with_suffix('.part')
        try:
            urllib.request.urlretrieve(url,tmp)
            if valid(tmp):
                tmp.replace(p)
                return p
        except Exception as e:
            print(url,e)
    raise RuntimeError(f'Check network and SHA256 of {name}')

if __name__=='__main__':
    src=fetch('data/cifar-10-python.tar.gz','6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce',[
        'https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz',
        'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz'])
    weights=fetch('models/resnet50-11ad3fa6.pth','11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca',[
        'https://download.pytorch.org/models/resnet50-11ad3fa6.pth'])
    with tarfile.open(src) as tf:
        data=pickle.load(tf.extractfile('cifar-10-batches-py/test_batch'),encoding='bytes')
    images=data[b'data'].reshape(10000,3,32,32).transpose(0,2,3,1)
    out=Path('data/png')
    out.mkdir(exist_ok=True)
    ids=np.random.default_rng(42).permutation(10000).tolist()
    for i in ids:
        Image.fromarray(images[i]).save(out/f'{i}.png')
    Path('data/ids.json').write_text(json.dumps(ids))
    print('PNG count:',len(ids),'weights sha256:',hashlib.sha256(weights.read_bytes()).hexdigest())
