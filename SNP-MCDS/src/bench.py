import os,sys,gc,inspect,random,csv,tracemalloc,statistics,platform
from time import perf_counter_ns as clock
from pathlib import Path
from collections import defaultdict
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
D=Path(os.environ['SNP_RESULTS'])
R=Path(os.environ['SNP_MAIN'])
import sim_counts as net, dataflow as a
s=a.s
import estimators as e
assert __debug__
names=['SNP-MCDS','AE','PCA+MD','FCM','OCSVM','IF','kNN','K-means','LOF']
def read(f):
    with f.open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
def save(f,rows):
    with (D/f).open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
# Run just the relevant constructor, not a simultaneous allocation of all eight models.
def make(j,d):
    if j==1:return e.NumpyAutoencoder(hidden=2,epochs=2500,learning_rate=.01,seed=e.SEED,dim=d)
    if j==2:return e.PCAMahalanobis(components=2)
    if j==3:return e.FuzzyCMeans(clusters=2,fuzziness=2.,seed=e.SEED)
    if j==4:return e.OneClassSVMRBF(nu=.05,gamma=.25)
    if j==5:return e.IsolationForestNumpy(trees=100,sample_size=128,seed=e.SEED)
    if j==6:return e.KNNDistance(neighbors=5)
    if j==7:return e.KMeansDistance(clusters=3,seed=e.SEED)
    if j==8:return e.LOFDistance(neighbors=20)
def score(m,j,x,ds):
    if ds=='IMS2':return m.score(x)
    if j==5:return s.forest(m,x)
    return np.concatenate([m.score(x[i:i+256]) for i in range(0,len(x),256)])
def cutoff(m,j,x,v,y,ds):
    # IMS uses only the 50 validation scores. No training quantile is needed.
    if ds=='IMS2':return float(np.quantile(score(m,j,v,ds),.99,method='higher'))
    ref=m.training_score() if hasattr(m,'training_score') else score(m,j,x,ds)
    vs=score(m,j,v,ds)
    probs=[.8,.85,.9,.925,.95,.975,.99,1] if ds=='USP' else [.8,.85,.9,.925,.95,.975,.98,.99,.995,.9975,.999,1]
    area=s.area(y,vs)
    grid={p:float(np.quantile(ref,p,method='higher')) for p in probs}
    return grid[max(probs,key=lambda p:s.primary_key(s.utility(y,vs>grid[p],*area),p,.99))]
# Preserve the original simulator including its full event queue. Split the input
# scheduling loop and step loop at the phase boundary solely to place timers.
def instrument():
    src=inspect.getsource(net.run)
    for old,new in [
        ("    for ix,row in enumerate(rows):","    begin=clock()\n    for ix in range(fit):\n        row=rows[ix]"),
        ("    # Mark the phase",'''    sched=clock()-begin
    for ix in range(fit,len(rows)):
        row=rows[ix]
        for j,q in enumerate(row):
            todo[times[ix]].append((f'IN_{j}',g.vocab[j,q,1]))
    # Mark the phase'''),
        ("    for t in range(until+1):","    start=clock()\n    for t in range(until+1):\n        if t==times[fit]: train_ns=sched+clock()-start"),
        ("return dict(series=","return dict(train_ns=train_ns,series=")]:
        assert src.count(old)==1
        src=src.replace(old,new)
    ns={'defaultdict':defaultdict,'clock':clock}
    exec(src,ns)
    return ns['run']
run=instrument()
qcode = a.quantize  # Time only the quantization of already normalized inputs.
def execute(j,c,mem):
    ds,i,train,val,test,yv,age=c[:7]
    d=train.shape[1]
    f=len(train)
    gc.collect()
    if mem:tracemalloc.start(1)
    t0=clock()
    assert 1<=j<=8
    m=make(j,d)
    m.fit(train)
    t1=clock()
    cut=cutoff(m,j,train,val,yv,ds)
    t2=clock()
    fit=t1-t0
    cal=t2-t1
    scores=score(m,j,test,ds)
    flags=scores>cut
    total=clock()-t0
    if mem:
        peak=tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    else:peak=None
    times=(fit,cal,total-fit-cal,total)
    assert min(times)>=0
    return times,peak,cut,scores,flags
