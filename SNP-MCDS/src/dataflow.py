# Split each dataset before fitting the common preprocessing pipeline.
# The cache keys IMS2, USP and UCI14 correspond to IMS, GRM and CMHS.
import metrics as s, original_network as net
from types import SimpleNamespace
from functools import lru_cache
import numpy as np, re, json
from pathlib import Path
p=SimpleNamespace(jobs=[(d,i) for d,n in [('IMS2',1),('USP',5),('UCI14',4)] for i in range(n)])
def episodes(w,f):
    changes=np.diff(np.r_[0,w,0].astype(int))
    a=np.flatnonzero(changes==1)+f+1
    b=np.flatnonzero(changes==-1)+f
    return dict(first=int(a[0]) if len(a) else None,sustained=int(a[-1]) if w[-1] else None,
                segments=len(a),warned=int(w.sum()),periods='; '.join(f'{u}-{v}' for u,v in zip(a,b)))
c=SimpleNamespace(episodes=episodes)
def grm(i):
    # Split by file before expanding each file into five windows. This keeps
    # windows from the same acquisition on the same side of every split.
    feat=s.FEAT
    with np.load(feat/'usp.npz') as z:
        ids=z['ids'];x=z['x'];y=z['labels'].astype(bool)
    groups=np.array([(int(re.search(r'(\d+)\.lvm$',k,re.I)[1])-1)//10 for k in ids])
    speed=np.array([int(re.search(r'/(\d+)\s*Hz/',k,re.I)[1]) for k in ids])
    te=groups==i;va=groups==(i+1)%5
    tr=np.zeros_like(te)
    # From the three remaining groups, sample eight normal files per speed.
    for hz in (10,20,30,40):
        pool=np.flatnonzero(~(te|va|y)&(speed==hz))
        assert len(pool)==30
        tr[pool[np.linspace(0,29,8,dtype=int)]]=True
    assert not np.any((tr&te)|(tr&va)|(va&te)|(tr&y))
    sel=np.r_[np.flatnonzero(tr),np.flatnonzero(va),np.flatnonzero(te)]
    b=x[sel].reshape(-1,4,8)
    f=5*int(tr.sum());assert f==160
    labels=np.repeat(y[sel[tr.sum():]],5)
    meta=dict(train=ids[tr].tolist(),validation=ids[va].tolist(),test=ids[te].tolist(),sample=list(range(f)))
    return b,f,np.arange(len(labels))%5,np.ones_like(labels),labels,5*int(va.sum()),meta

def split(ds,i):
    # x contains training, validation and test rows in that order. The age,
    # scoring mask and labels start at the first validation row, not at x[0].
    if ds=='USP':return grm(i)
    if ds=='IMS2':
        with np.load(s.FEAT/'ims.npz') as z:
            x=z['x'];ids=z['ids'].tolist()
        assert x.shape==(984,4) and ids==sorted(set(ids)) and i==0
        # Records 1-98 train the model; 99-148 calibrate the baselines.
        # Monitor 149-984 in order, scoring only 149-296 and 837-984.
        rec=np.arange(99,985)
        return x[...,None],98,np.r_[0:50,0:836],((rec>=149)&(rec<=296))|(rec>=837),rec>=837,50,dict(train=ids[:98],test=ids[148:],validation=ids[98:148])
    # CMHS: hold out a valve state, but use cooler condition for labels.
    tr,xx,y,k,age,val,meta=s.folds(ds,i)
    assert all(not set(meta[u]).intersection(meta[v]) for u,v in [('train','test'),('train','validation'),('test','validation')])
    return np.vstack([tr,xx])[...,None],len(tr),age,k,y,val,meta
@lru_cache(None)
def load(ds,i):return split(ds,i)[:-1]

def standardize(x, mean, sd):
    """Standardize each channel component once, then reduce only the component axis."""
    assert (sd > 0).all() and np.isfinite(x).all()
    return np.abs((x - mean) / sd).max(axis=-1)


def quantize(u, Q=5):
    """Nearest integer, ties to even. The CPU benchmark also calls this function."""
    assert 2 <= Q <= 255
    return (1 + np.rint((Q - 1) * u)).astype('u1')


def normalize_and_quantize(z, gamma=2.5, Q=5):
    """Compute continuous inputs u once; quantize those same values for B1-G."""
    assert gamma > 0
    u = 0.5 + np.arctan(z / gamma) / np.pi
    return u, quantize(u, Q)


def preprocess(x, f, *, gamma=2.5, Q=5):
    """Shared pipeline for IMS, GRM and CMHS. No dataset-specific branches.

    x: records x channels x components (IMS: 1 RMS, GRM: 8 band shares
    by default, CMHS: 1 per-second mean). Only the first f rows are training.
    Returns continuous inputs u, absolute deviations z and B1-G codes q.
    """
    assert x.ndim == 3 and 0 < f <= len(x)
    train = x[:f]
    # Fit one population mean and SD per channel and component. The maximum
    # over a single component is just its absolute z-score (IMS and CMHS).
    z = standardize(x, train.mean(axis=0), train.std(axis=0, ddof=0))
    u, q = normalize_and_quantize(z, gamma, Q)
    return u, z, q

def data(ds,i,size):
    if ds=='UCI14' and size:
        tr,xx,y,k,age,val,_=s.folds(ds,i,percent=size)
        return np.vstack([tr,xx[val:]])[...,None],len(tr),age[val:],k[val:],y[val:]
    x,f,aa,kk,yy,v=load(ds,i)
    if ds=='IMS2':
        if not size:return np.vstack([x[:f],x[f+v:]]),f,aa[v:],kk[v:],yy[v:]
        F=size
        # In the IMS training-size study, the longest fit ends at 197.
        # Start the common evaluation interval at 198 for all fit sizes.
        rec=np.arange(F+1,len(x)+1)
        mask=((rec>=198)&(rec<=296))|(rec>=837) if size else kk
        return x,F,np.arange(len(rec)),mask,rec>=837
    ids=np.arange(f)
    if size and size!=f:
        if ds=='USP':
            names=split(ds,i)[-1]['train']
            speed=np.array([int(re.search(r'/(\d+)\s*Hz/',k,re.I)[1]) for k in names])
            files=[]
            assert len(speed)==32 and f==160 and size%20==0
            for hz in (10,20,30,40):
                take=np.flatnonzero(speed==hz)
                assert len(take)==8
                files.extend(take[np.linspace(0,7,size//20,dtype=int)])
            ids=(np.array(files)[:,None]*5+np.arange(5)).ravel()
        else:ids=np.linspace(0,f-1,size,dtype=int)
    assert len(set(ids))==(size or f) and max(ids)<f
    return np.vstack([x[ids],x[f+v:]]),len(ids),aa[v:],kk[v:],yy[v:]
