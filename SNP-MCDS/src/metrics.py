import re, os
import numpy as np
from estimators import models, forest
from pathlib import Path
FEAT=Path(os.environ['SNP_FEATURES'])
NAMES = ['SNP-MCDS']+[n for n,_ in models(4)]
MET = 'accuracy precision recall specificity ROC_AUC AP'.split()
COUNT = 'TN FP FN TP normal false fault hit'.split()
def folds(ds,i,percent=15):
    """Keep files/cycles intact. Never use test labels to identify training records."""
    if ds.startswith('UCI'):
        with np.load(FEAT/'uci.npz') as z:
            x,p=z['x'][:,:,:int(ds[3:])],z['profiles']
        ids=np.arange(1,len(p)+1)
        stable=p[:,4]==0
        y=p[:,0]!=100                   # assess cooler condition only
        group=p[:,1]                    # hold out one valve state
        levels=[73,80,90,100]
        test=group==levels[i]
        val=stable&(group==levels[(i+1)%4])
        train=stable&~(test|val|y)
    assert not ((train&test)|(train&val)|(test&val)|(train&y)).any()
    assert set(group[train]).isdisjoint(group[test|val])
    n,dim=x.shape[1:]
    ref=x[train].reshape(-1,dim)
    size=len(ref)*percent//100
    assert 0<percent<=100 and size*100==len(ref)*percent
    sample=np.linspace(0,len(ref)-1,size,dtype=int)
    assert np.all(np.bincount(sample//n)==n*percent//100)
    held=np.r_[np.flatnonzero(val),np.flatnonzero(test)]
    meta=dict(train=ids[train],validation=ids[val],test=ids[test],sample=sample)
    return (ref[sample],x[held].reshape(-1,dim),np.repeat(y[held],n),
            np.repeat(stable[held],n),np.tile(np.arange(n),len(held)),int(val.sum()*n),
            {k:v.tolist() for k,v in meta.items()})

def triplet(hit,age):
    # Never carry a run across files, even if two files have the same label.
    return hit&np.roll(hit,1)&np.roll(hit,2)&(age>=2)

def membership(q,f):
    seen=np.zeros((q.shape[1],101),bool)
    j=np.arange(q.shape[1])
    seen[j,q[:f]]=True
    return (~seen[j,q[f:]]).sum(1).astype(float),seen

def area(y,s):
    # Tied scores receive half credit in ROC-AUC. AP uses precision at each
    # distinct score threshold with a weight equal to its recall increment.
    pos=s[y].astype(float)
    neg=np.sort(s[~y])
    auc=(np.searchsorted(neg,pos,'left')+np.searchsorted(neg,pos,'right')).mean()/(2*len(neg))
    p=np.sort(-pos)
    ap=(np.searchsorted(p,p,'right')/np.searchsorted(np.sort(-s),p,'right')).mean()
    return float(auc),float(ap)

def utility(y,w,auc,ap):
    tp=int((w&y).sum())
    fp=int(w.sum())-tp
    p=int(y.sum())
    sensitivity=tp/p
    specificity=1-fp/(len(y)-p)
    precision=tp/(tp+fp) if tp+fp else 0.
    obj=((tp+len(y)-p-fp)/len(y)+precision+sensitivity+specificity+auc+ap)/6
    return obj,(sensitivity+specificity)/2,auc

def primary_key(values,parameter,default):
    return tuple(round(v,13) for v in values)+(-abs(parameter-default),)

def evaluate(s,y,w,age,mask,ims):
    # Compute alarms on the entire sequence. Mask only at the scoring stage.
    yy=y[mask];ww=w[mask]
    tn,fp,fn,tp=np.bincount(2*yy.astype(int)+ww.astype(int),minlength=4)
    auc,ap=area(yy,s[mask])
    rec=dict(TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp),ROC_AUC=auc,AP=ap)
    if not ims:
        first=np.flatnonzero(age==0)
        keep=mask[first]
        case_y=y[first][keep]
        case_w=np.logical_or.reduceat(w,first)[keep]
        rec.update(normal=int((~case_y).sum()),false=int((case_w&~case_y).sum()),
                   fault=int(case_y.sum()),hit=int((case_w&case_y).sum()))
    else:
        rec.update({k:None for k in COUNT[4:]})
    return rec

def pool(values):
    c={key:sum(row[key] for row in values) if values[0][key] is not None else None for key in COUNT}
    tn,fp,fn,tp=[c[k] for k in COUNT[:4]]
    return dict(accuracy=(tn+tp)/(tn+fp+fn+tp),precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn),specificity=tn/(tn+fp),
                ROC_AUC=float(np.mean([r['ROC_AUC'] for r in values])),
                AP=float(np.mean([r['AP'] for r in values])),**c)
