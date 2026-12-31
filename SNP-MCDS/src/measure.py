"""A18 protocol, B1-G graph, eight baselines; no writing to the source package."""
from pathlib import Path
import os,sys,random,hashlib,csv,json,platform,time,gc,tracemalloc
from time import perf_counter_ns as clock
D=Path(os.environ['SNP_RESULTS'])
R=Path(os.environ['SNP_MAIN'])
threads=('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS')
for t in threads:os.environ[t]='1'
import dataflow,metrics,study as b
from types import SimpleNamespace
ref=SimpleNamespace(a=dataflow,m=metrics,prepare=dataflow.split)
import bench
np=b.np
names=['B1-G']+bench.names[1:9]
def prepare(ds,i):
    name=b.names[ds]
    x,f,age,mask,y,nv,meta=ref.prepare(ds,i)
    u,_,q=ref.a.preprocess(x,f)
    assert np.array_equal(q,bench.qcode(u))
    r=next(row for row in b.read(R/'splits.csv') if row['dataset']==name and int(row['fold'])==i+1)
    assert hashlib.sha256(u.tobytes()).hexdigest()==r['normalized_sha256']
    with np.load(R/f'{name}_F{i+1}_predictions.npz') as z:
        assert list(z['methods'])==['B1-G']+ref.m.NAMES[1:]
        assert all(np.array_equal(z[k],v[nv:]) for k,v in [('age',age),('mask',mask),('y',y)])
        scores,flags=z['scores'],z['warnings']
    return (ds,i,u[:f],u[f:f+nv],u[f+nv:],y[:nv],age[nv:],scores,flags,mask[nv:],y[nv:])
