# Sensitivity study: vary one parameter at a time within each dataset fold.
# The reference run checks both the MISS counts and the warnings in Figure 10.
from extract import BANDS
from pathlib import Path
import sys,json,numpy as np
import os,csv,re,itertools
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

prior=Path(os.environ['SNP_RUN'])
dst=prior/'sensitivity'
main=prior/'main'
ps=prior/'network'
import dataflow as a, metrics as m, original_network as net, sim_counts
names={'IMS2':'IMS','USP':'GRM','UCI14':'CMHS'}
F={'IMS2':98,'USP':160,'UCI14':15} # CMHS fit axis is a percentage of eligible training seconds.
levels={'gamma':[1.5,2,2.25,2.5,2.75,3,4],'Q':[3,5,7,9,11],'K':[1,2,3,4,5],'T':[2,3,4,5,6],'bands':list(BANDS)}
sizes={'IMS2':[49,98,148,197],'USP':[80,120,160],'UCI14':[5,10,15]}
base={'gamma':2.5,'Q':5,'K':3,'T':3,'bands':8}
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(p,rows):
    with (dst/p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def graph(d,Q,K,T):
    # K delayed paths align the last K intensities (including the current
    # one). COINCIDENCE contributes one spike if their sum reaches T.
    g=net.Graph('B1-G',d,Q,lag=7)
    for n in ['MISS','COINCIDENCE','OUT']:g.node(n)
    for j in range(1,d+1):g.rule('MISS',j,j,min(2,j),'h')
    for j in range(1,K+1):
        n=g.node(f'SHIFT_{j}')
        g.connect('MISS',n,'h',j)
        for v in (1,2):g.rule(n,v,v,v,'i')
        g.connect(n,'COINCIDENCE','i')
    for j in range(1,max(T,2*K)+1):
        if j<T:g.rule('COINCIDENCE',j,j)
        else:g.rule('COINCIDENCE',j,j,1,'x')
    g.connect('COINCIDENCE','OUT','x')
    # Keep the direct delay fixed: the current intensity still passes through
    # SHIFT_1 on the cumulative path, regardless of the window length.
    g.connect('MISS','OUT','h',3)
    g.rule('OUT',1,1)
    for j in (2,3):g.rule('OUT',j,j,1,'v')
    g.connect('OUT','ENV','v')
    routes={}
    for i in range(d):
        for j in range(1,Q+1):
            n=g.node(f'CELL_{i}_{j}');g.maps[i,j]=n,2
            g.rule(n,4,2);g.rule(n,3,1);g.rule(n,1,1,1,'m')
            g.connect(n,'MISS','m');routes[i,j]=(n,f'q{j}',0,2,1)
    net.front(g,routes)
    for i in range(d):g.vocab[i,-1,1]=0
    return g.finish()
@lru_cache(None)
def grm(i,f,bands):
    # Reuse the file split when changing frequency resolution. Each selected
    # file contributes five windows, with equal training counts per speed.
    with np.load(m.FEAT/'spectra.npz') as z:
        order={s:j for j,s in enumerate(z['ids'])}
        meta=a.split('USP',i)[-1]
        speed=np.array([int(re.search(r'/(\d+)\s*Hz/',s,re.I)[1]) for s in meta['train']])
        tr=meta['train']
        if f!=160:
            sel=np.concatenate([np.flatnonzero(speed==v)[np.linspace(0,7,f//20,dtype=int)] for v in (10,20,30,40)])
            tr=[tr[j] for j in sel]
        assert len(tr)*5==f and not set(tr)&set(meta['test'])
        x=z['b'+str(bands)][[order[s] for s in tr+meta['test']]].reshape(-1,4,bands)
    return x
def simulate(q,f,age,Q,K,T):
    # age is zero at each sequence start. Leave enough empty steps for the
    # previous sequence to leave the K-record window without clearing memory.
    d=q.shape[1]
    g=graph(d,Q,K,T)
    gap=max(3,K-1)
    ix=1+np.arange(len(age))+gap*(np.cumsum(age==0)-1)
    stream=np.full((int(ix[-1]+gap+1),d),-1,dtype=int)
    stream[ix]=q[f:]
    z=sim_counts.run(g,np.vstack([q[:f],stream]).tolist(),f)
    obs=np.asarray(z['series'][f:]);k=obs[ix,0];w=obs[ix,2].astype(bool)
    assert not np.delete(obs,ix,axis=0).any()
    assert all(z['final'][cell]==2*int(code in q[:f,j]) for (j,code),(cell,_) in g.maps.items())
    assert np.array_equal(k,m.membership(q,f)[0])
    # Independently check the simulated warning. The age mask prevents
    # np.roll from importing intensities from the preceding sequence.
    h=np.minimum(k,2);acc=sum(np.roll(h,j)*(age>=j) for j in range(K))
    assert np.array_equal(w,(h>=2)|((h==1)&(acc>=T)))
    return k,w
def run(job):
    ds,i,axis,value=job
    name=names[ds];key=f'{name}_F{i+1}'
    gamma,Q,K,T,b=[value if field==axis else base[field] for field in base]
    x,f,age,mask,y=a.data(ds,i,value if axis=='fit' else None)
    if axis=='bands':x=grm(i,f,b)
    u,z,q=a.preprocess(x,f,gamma=gamma,Q=Q)
    assert np.array_equal(q,a.quantize(u,Q))
    k,w=simulate(q,f,age,Q,K,T)
    with np.load(main/(key+'_predictions.npz')) as r:
        old=r['warnings'][0];oldk=r['scores'][0]
        if axis!='fit':
            assert np.array_equal(y,r['y']) and np.array_equal(mask,r['mask']) and np.array_equal(age,r['age'])
    if axis=='ref' or (axis=='fit' and value==F[ds]):
        assert np.array_equal(k[-len(oldk):],oldk) and np.array_equal(w[-len(old):],old)
        if axis=='ref':
            assert np.array_equal(q,a.preprocess(x,f)[2])
            p=[r for r in read(ps/(name+'_network.csv')) if r['batch'].startswith(f'{name}_{i+1}_')]
            assert np.array_equal(k,[int(r['MISS_k']) for r in p]) and np.array_equal(w,[int(r['OUT_warning']) for r in p])
    if axis in ['K','T']:assert np.array_equal(k,oldk)
    im=ds=='IMS2'
    if im and axis=='fit':
        # Compare alarms from record 198 onward, but score only the common
        # labelled subset (99 early records and 148 late records).
        keep=np.arange(f+1,985)>=198
        diff=int((w[keep]!=old[49:]).sum())
        assert mask.sum()==247
    else:diff=int((w!=old).sum())
    info=a.episodes(w,f if axis=="fit" else 148) if im else {}
    rec=dict(ds=name,fold=i+1,axis=axis,value=value,fit=f,n=len(k),scored=int(mask.sum()),changed=diff,
             alarms=int(w.sum()),first=info.get('first'),sustained=info.get('sustained'),segments=info.get('segments'),periods=info.get('periods'),
             **m.evaluate(k,y,w,age,mask,im))
    np.savez_compressed(dst/'runs'/f'{key}_{axis}_{value}.npz',MISS=k,OUT=w,y=y,mask=mask,age=age)
    return rec
def runjobs(jobs,file):
    with ProcessPoolExecutor(int(os.environ['SNP_WORKERS'])) as ex:
        rows=[]
        for z in ex.map(run,jobs):
            rows.append(z)
            if len(rows)%10==0 or len(rows)==len(jobs): print(len(rows),'/',len(jobs),z['ds'],z['axis'],flush=True)
    save(file,rows)
if __name__=='__main__':
    assert __debug__
    (dst/'runs').mkdir(exist_ok=True)
    runjobs([(d,i,'ref',0) for d,i in a.p.jobs],'reference.csv')
    print('All default MISS/OUT outputs match network',flush=True)
    jobs=[]
    for axis,vals in list(levels.items())+[('fit',[])]:
        for d,i in a.p.jobs:
            if axis=='bands' and d!='USP':continue
            for v in (sizes[d] if axis=='fit' else vals):
                if axis=='fit' or v!=base[axis]:jobs.append((d,i,axis,v))
    runjobs(jobs,'experiments.csv')
