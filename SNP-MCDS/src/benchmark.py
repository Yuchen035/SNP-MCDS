"""Section 6, 9 Python methods. Run from normalized features; per-fold checks off the clock."""
import argparse,csv,gc,sys,os,time,tracemalloc,platform,json,random,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
ap=argparse.ArgumentParser()
ap.add_argument('--run',type=Path,required=True)
ap.add_argument('--src',type=Path,required=True)
ap.add_argument('--datasets',nargs='+',default=['IMS','GRM','CMHS'])
ap.add_argument('--out',type=Path,default=here/'measured')
ap.add_argument('--rounds',type=int,default=7)
args=ap.parse_args()
root,dest=args.run,args.out
os.environ.update(SNP_RUN=str(root),SNP_FEATURES=str(root/'features'),SNP_MAIN=str(root/'main'),SNP_RESULTS=str(dest))
sys.path.insert(0,str(args.src))
import measure as m, optimized as snp
np,bench=m.np,m.bench
lengths={'IMS':836,'GRM':5,'CMHS':60}
BATCH=32
def predict(est,j,te,cut,ds):
    # Only temporary scores of the current batch. Calibration stays unchanged.
    flags=np.empty(len(te), dtype=np.bool_)
    for start in range(0,len(te),BATCH):
        x=te[start:start+BATCH]
        scores=bench.s.forest(est,x) if j==5 and ds!='IMS' else est.score(x)
        np.greater(scores,cut,out=flags[start:start+len(x)])
        del scores
    return flags

def trial(c,j,ds,mem):
    dsid,fold,tr,val,te,yv,age,_,flags,*_=c
    gc.collect()
    if mem:tracemalloc.start(1)
    start=time.perf_counter_ns()
    if j:
        est=bench.make(j,tr.shape[1])
        est.fit(tr)
        cut=bench.cutoff(est,j,tr,val,yv,dsid)
        w=predict(est,j,te,cut,ds)
    else:
        w=snp.simulate(tr,te,lengths[ds],batch=BATCH,quantize=bench.qcode)
    dt=time.perf_counter_ns()-start
    peak=None
    if mem:
        peak=tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    if j:
        assert np.isclose(cut,cuts[ds,fold+1,m.metrics.NAMES[j]],rtol=1e-9,atol=1e-12)
    assert w.dtype==np.bool_ and w.nbytes==len(te)
    assert np.array_equal(w,flags[j]),(ds,fold,j,np.count_nonzero(w!=flags[j]))
    return dict(dataset=ds,fold=fold+1,method=bench.names[j],records=len(te),warnings=int(w.sum()),output_bytes=w.nbytes,block_size=BATCH,
                differences=0,ns='' if mem else dt,peak_bytes=peak)
if __name__=='__main__':
    assert __debug__ and args.rounds>=1
    dest.mkdir(exist_ok=True,parents=True)
    cuts={(r['dataset'],int(r['fold']),r['method']):float(r['threshold']) for r in bench.read(root/'main/thresholds.csv')}
    info=dict(system=platform.platform(),cpu=platform.processor(),python=sys.version,numpy=np.__version__,threads={e:os.environ[e] for e in m.threads},started=time.strftime('%Y-%m-%d %H:%M:%S'))
    print(info,flush=True)
    info['hashes']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(snp.__file__),Path(m.__file__),Path(bench.__file__),Path(bench.e.__file__),Path(bench.a.__file__)]}
    info.update(block_size=BATCH,rounds=args.rounds,seed=20260909)
    (dest/'system.json').write_text(json.dumps(info,indent=2))
    data={d:[] for d in args.datasets}
    for ds,i in m.ref.a.p.jobs:
        name=m.b.names[ds]
        if name not in data: continue
        c=m.prepare(ds,i)
        assert np.array_equal(c[6],np.arange(len(c[4]))%lengths[name])
        data[name].append(c)
    rng=random.Random(20260909)
    path=dest/'trials.csv'
    with path.open('x',newline='',encoding='utf-8-sig') as stream:
        writer=None
        for ds,folds in data.items():
            for rep in ['warmup','memory',*range(1,args.rounds+1)]:
                order=list(range(9));rng.shuffle(order)
                for j in order:
                    for c in folds:
                        rec=trial(c,j,ds,rep=='memory')
                        rec['rep']=rep
                        if not writer:
                            writer=csv.DictWriter(stream,list(rec))
                            writer.writeheader()
                        writer.writerow(rec)
                        stream.flush()
                    if ds=='CMHS' or j==order[-1]:print(rep,ds,bench.names[j],time.strftime('%H:%M:%S'),flush=True)
    info['finished']=time.strftime('%Y-%m-%d %H:%M:%S')
    (dest/'system.json').write_text(json.dumps(info,indent=2))
