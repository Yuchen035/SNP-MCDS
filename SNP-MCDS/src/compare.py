import numpy as np,os,sys,json,csv,hashlib
from pathlib import Path
import dataflow as a,metrics as m
dst=Path(os.environ['SNP_MAIN'])
dst.mkdir()
ps=Path(os.environ['SNP_RUN'])/'network'
names={'IMS2':'IMS','USP':'GRM','UCI14':'CMHS'}
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(p,rr):
    with (dst/p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,rr[0].keys());w.writeheader();w.writerows(rr)
prepare=a.split
def run():
    assert __debug__
    folds=[];cal=[];eps=[];splits=[]
    for ds,name in names.items():
        raw=read(ps/(name+'_network.csv'))
        for d,i in a.p.jobs:
            if ds!=d:continue
            prefix=f'{name}_F{i+1}'
            x,f,ages,mask,y,nv,meta=prepare(ds,i)
            u,_,q=a.preprocess(x,f)
            assert np.isfinite(u).all()
            k0=f+nv
            ims=ds=='IMS2'
            age,keep,yy=ages[nv:],mask[nv:],y[nv:]
            rows=[r for r in raw if r['batch'].startswith(f'{name}_{i+1}_')]
            assert len(rows)==len(age)
            assert np.array_equal([int(r['input_step']) for r in rows],f+3+np.arange(len(age))+3*(np.cumsum(age==0)-1))
            k=np.array([int(r['MISS_k']) for r in rows])
            w=np.array([int(r['OUT_warning']) for r in rows],bool)
            assert np.array_equal(m.membership(np.vstack([q[:f],q[k0:]]),f)[0],k)
            data={'B1-G':(k,w)}
            splits.append(dict(dataset=name,fold=i+1,training=f,validation=nv,monitor=len(age),evaluation=int(keep.sum()),normalized_sha256=hashlib.sha256(u.tobytes()).hexdigest(),network_input_match=True))
            (dst/(prefix+'_split.json')).write_text(json.dumps(meta,ensure_ascii=False),encoding='utf8')
            probs=[.8,.85,.9,.925,.95,.975,.99,1] if ds=='USP' else [.8,.85,.9,.925,.95,.975,.98,.99,.995,.9975,.999,1]
            print(prefix,'fit',f,nv,len(age),flush=True)
            for label,model in m.models(x.shape[1]):
                model.fit(u[:f])
                if ims:
                    # Calibrate on validation only, then score the chronological test set.
                    vs=model.score(u[f:k0])
                    assert np.isfinite(vs).all()
                    p=.99;th=float(np.quantile(vs,p,method='higher'))
                    test_scores=model.score(u[k0:])
                else:
                    if label=='Isolation Forest':s=m.forest(model,u)
                    else:s=np.concatenate([model.score(u[j:j+256]) for j in range(0,len(u),256)])
                    assert np.isfinite(s).all()
                    ref=model.training_score() if hasattr(model,'training_score') else s[:f]
                    grid={v:float(np.quantile(ref,v,method='higher')) for v in probs}
                    sv,vy=s[f:k0],y[:nv]
                    area=m.area(vy,sv)
                    p=max(probs,key=lambda v:m.primary_key(m.utility(vy,sv>grid[v],*area),v,.99))
                    th=grid[p]
                    test_scores=s[k0:]
                assert np.isfinite(test_scores).all()
                data[label]=(test_scores,test_scores>th)
                cal.append(dict(dataset=name,fold=i+1,method=label,quantile=p,threshold=th))
            assert len(data)==9
            for method,(score,warn) in data.items():
                folds.append(dict(dataset=name,fold=i+1,method=method,**m.evaluate(score,yy,warn,age,keep,ims)))
                if ims:eps.append(dict(method=method,**a.episodes(warn,k0)))
            np.savez_compressed(dst/(prefix+'_predictions.npz'),age=age,mask=keep,y=yy,methods=list(data),scores=np.stack([s for s,w in data.values()]),warnings=np.stack([w for s,w in data.values()]))
            print(prefix,'done',flush=True)
    assert len(cal)==80 and len(folds)==90
    save('thresholds.csv',cal);save('folds.csv',folds);save('splits.csv',splits);save('IMS_episodes.csv',eps)
    final=[]
    for name in names.values():
        rr=[dict(dataset=name,method=method,**m.pool([r for r in folds if r['dataset']==name and r['method']==method])) for method in ['B1-G']+m.NAMES[1:]]
        for row in rr:
            for j in m.MET:
                row[j+'_rank']=1+sum(v[j]>row[j]+1e-12 for v in rr)
                row[j+'_ties']=sum(abs(v[j]-row[j])<=1e-12 for v in rr)
        final.extend(rr)
    save('nine_methods.csv',final)
if __name__=='__main__':run()
