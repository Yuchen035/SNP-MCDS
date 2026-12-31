import os,sys,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import study as b
dst=b.prior/'perturb'
a,np=b.a,b.np
mags=[0,1,2,3,4,5,6,8]

def save(file,rows):
    with (dst/file).open('w',encoding='utf-8-sig',newline='') as fp:
        writer=csv.DictWriter(fp,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def run(job):
    ds,i=job
    name=b.names[ds]
    key=f'{name}_F{i+1}'
    x,f,age,mask,y=a.data(ds,i,None)
    assert f==([2241,2241,2160,2160][i] if ds=='UCI14' else b.F[ds]) and np.all(x>=0)
    _,z,q=a.preprocess(x,f)
    # Preserve the intervention site: RMS/second-wise mean before standardizing,
    # or the reduced GRM deviation after standardizing. Never standardize z again.
    x=z if name=='GRM' else x[...,0]
    k,w=b.simulate(q,f,age,5,3,3)
    p=[r for r in b.read(b.ps/(name+'_network.csv')) if r['batch'].startswith(f'{name}_{i+1}_')]
    assert np.array_equal(k,[int(r['MISS_k']) for r in p])
    assert np.array_equal(w,[int(r['OUT_warning']) for r in p])
    normal=mask & ~y
    st=np.flatnonzero(normal & (age%3==0))
    st=st[st+2<len(age)]
    st=st[normal[st+2] & (age[st+2]==age[st]+2)]
    idx=st[:,None]+np.arange(3)
    assert normal[idx].all() and np.all(np.diff(st)>=3)
    assert (age[idx]==age[st,None]+np.arange(3)).all()
    n,d=len(st),x.shape[1]
    # This SD sets the size of the injected offset; it is not a second z-score.
    mu,sd=x[:f].mean(0),x[:f].std(0)
    # Two preceding scores suffice. At boundaries, a known training vector
    # gives zero MISS, hence zero activity on either B1-G branch.
    seq=st[:,None]+np.arange(-2,3)
    pad=age[st,None]+np.arange(-2,3)<0
    context=q[f:][seq].copy()
    context[pad]=q[0]
    ids={}
    refs=np.full((len(mags),2,d,n),-1,np.int32)
    for j in range(d):
        raw=x[f:,j][idx]
        for l,mag in enumerate(mags):
            for side,sign in enumerate([-1,1]):
                shifted=raw+sign*mag*sd[j]
                # All three features are nonnegative. GRM is a maximum
                # absolute standardized deviation, NOT an energy fraction.
                ok=(shifted>=0).all(1)
                assert np.isfinite(shifted).all()
                if not ok.any():continue
                target=shifted[ok] if name=='GRM' else a.standardize(shifted[ok,...,None],mu[j],sd[j])
                code=a.normalize_and_quantize(target)[1]
                expected=z[f:,j][idx][ok]+sign*mag*sd[j] if name=='GRM' else np.abs((raw[ok]-mu[j])/sd[j]+sign*mag)
                assert np.array_equal(code,a.normalize_and_quantize(expected)[1])
                pat=context[ok].copy()
                pat[:,2:,j]=code
                # Group only byte-identical encoded contexts in the same fold.
                u,rev=np.unique(np.ascontiguousarray(pat).reshape(-1,5*d).view(f'V{5*d}').ravel(),return_inverse=True)
                lookup=np.array([ids.setdefault(t.tobytes(),len(ids)) for t in u])
                refs[l,side,j,ok]=lookup[rev.ravel()]
    assert (refs[:,1]>=0).all()
    pat=np.frombuffer(b''.join(ids),dtype=np.uint8).reshape(-1,5,d)
    print(key,'windows',n,'distinct histories',len(pat),flush=True)
    miss=np.empty((len(pat),5),np.uint8)
    out=np.empty((len(pat),5),bool)
    for start in range(0,len(pat),2000):
        sl=slice(start,start+2000)
        block=pat[sl]
        mm,oo=b.simulate(np.vstack([q[:f],block.reshape(-1,d)]),f,np.tile(np.arange(5),len(block)),5,3,3)
        miss[sl]=mm.reshape(-1,5)
        out[sl]=oo.reshape(-1,5)
    for j in range(d):
        assert np.array_equal(miss[refs[0,0,j],2:],k[idx])
        assert np.array_equal(out[refs[0,0,j],2:],w[idx])
    np.savez_compressed(dst/'runs'/(key+'.npz'),mags=mags,st=st,refs=refs,pat=pat,miss=miss,out=out,
                        age=age,normal=normal,base_k=k,base_w=w,sd=sd,mu=mu,train=q[:f],raw=x[f:][idx])
    return dict(ds=name,fold=i+1,network_matches=len(k),normal=int(normal.sum()),triplets=n,channels=d,
                pairs=n*d,distinct_inputs=len(pat),already_warned_last=int(w[idx[:,2]].sum()))
if __name__=='__main__':
    assert __debug__
    (dst/'runs').mkdir(exist_ok=True)
    # Honor the requested worker limit; retain the original three-process ceiling.
    workers = min(3, int(os.environ['SNP_WORKERS']))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        save('checks.csv',list(pool.map(run,a.p.jobs)))
    import offsets
