from models import *
import time
def getdata():
    for ds,i in g.a.p.jobs:
        x,f,age,mask,y=g.a.data(ds,i,None)
        q=g.a.preprocess(x,f)[2]
        ix=1+np.arange(len(age))+3*(np.cumsum(age==0)-1)
        stream=np.full((int(ix[-1]+4),q.shape[1]),-1,dtype=int)
        stream[ix]=q[f:]
        rows=np.vstack([q[:f],stream]).tolist()
        k=m.membership(q,f)[0].astype(int)
        name=g.names[ds]
        prefix=f'{name}_F{i+1}'
        with np.load(main/(prefix+'_predictions.npz')) as z:
            assert np.array_equal(z['age'],age) and np.array_equal(z['y'],y) and np.array_equal(z['mask'],mask)
        yield name,i+1,prefix,rows,f,q,ix,age,mask,y,k
def simulate(data,variants):
    name,i,prefix,rows,f,q,ix,age,mask,y,k=data
    d=q.shape[1]
    assigned=np.zeros(len(rows)-f,bool);assigned[ix]=True
    with np.load(main/(prefix+'_predictions.npz')) as z:
        rawref=z['scores'][0];flagref=z['warnings'][0]
    for v in variants:
        gr=build(d,v)
        if v=='union':
            # Every channel sees the same union of normal codes: broadcast a list
            # of the distinct training codes across all channels, padding by repetition.
            unique=np.unique(q[:f])
            assert len(unique)<=f
            train=np.repeat(np.resize(unique,f)[:,None],d,axis=1)
            use=train.tolist()+rows[f:]
            target=(~np.isin(q[f:],unique)).sum(1)
        else:
            train=q[:f];use=rows;target=k
        z=sim_counts.run(gr,use,f)
        obs=np.asarray(z['series'][f:],int)
        assert all(z['final'][cell]==2*int(code in train[:,j]) for (j,code),(cell,_) in gr.maps.items())
        raw=obs[:,0];gap=obs[~assigned,2]
        assert np.array_equal(raw[ix],target) and not raw[~assigned].any()
        assert np.array_equal(obs[:,2],expected(raw,v))
        # A B1 episode can end with a pulse in the first blank slot: the
        # last two intensities still contribute to the three-record sum.
        # Check positions, not only totals, before selecting real records.
        if v=='B1':
            ends = ix[np.r_[age[1:]==0,True]]
            h = np.minimum(raw,2)
            trailing = ends[(h[ends-1]+h[ends])>=3]+1
            assert np.array_equal(np.flatnonzero((~assigned)&(obs[:,2]>0)),trailing)
        else:
            assert not gap.any()
        s=raw[ix];w=obs[ix,2].astype(bool)
        if v in ('full','relay','uncapped'):
            assert np.array_equal(rawref,s) and np.array_equal(flagref,w)
        if v=='full':
            pp=[z for z in read(ps/(name+'_network.csv')) if z['batch'].startswith(f'{name}_{i}_')]
            assert np.array_equal(s,[int(r['MISS_k']) for r in pp]) and np.array_equal(w,[int(r['OUT_warning']) for r in pp])
        metrics=m.evaluate(s,y,w,age,mask,name=='IMS')
        report=dict(ds=name,fold=i,variant=v,n=len(k),scored=int(mask.sum()),alarms=int(w.sum()),extra_blank=int(gap.sum()),
                 changed=int(sum(w!=flagref)),changed_scored=int(sum(mask&(w!=flagref))),first_fn=int(sum(mask&y&~w&(age==0))),
                 second_fn=int(sum(mask&y&~w&(age==1))),added_fp=int(sum(mask&~y&w&~flagref)),removed_fp=int(sum(mask&~y&~w&flagref)),
                 miss_edge_spikes=int(np.minimum(s,{'binary':1,'uncapped':d}.get(v,2)).sum()),
                 transmitted=int(z['stats']['spikes_on_edges']),**metrics)
        if name=='IMS':print(v,g.a.episodes(w,148),flush=True)
        yield report,s,w
def run(stage):
    assert __debug__ and stage in ('check','ablate')
    variants=['full'] if stage=='check' else modes[1:]
    folds=[];eps=[];log=[]
    for data in getdata():
        name,i,prefix,rows,f,q,ix,age,mask,y,k=data
        scores=[];flags=[]
        for r,s,w in simulate(data,variants):
            folds.append(r);scores.append(s);flags.append(w)
            if name=='IMS':eps.append(dict(variant=r['variant'],**g.a.episodes(w,148)))
            if stage=='ablate':
                full=np.load(dst/(prefix+'_check.npz'))
                assert np.array_equal(full['scores'][0],k)
                full.close()
        np.savez_compressed(dst/f'{prefix}_{stage}.npz',scores=np.stack(scores),warnings=np.stack(flags),variants=variants,y=y,mask=mask,age=age)
        print(stage,prefix,len(k),int(mask.sum()),flush=True)
    save(stage+'_folds.csv',folds);save(stage+'_IMS.csv',eps)
    assert sum(r['n'] for r in folds)==135136*len(variants)
    assert sum(r['scored'] for r in folds)==89236*len(variants)
    print('done',stage)
from models import *
def main_run():
    assert __debug__
    log=read(dst/'check_folds.csv')+read(dst/'ablate_folds.csv')
    ims=read(dst/'check_IMS.csv')+read(dst/'ablate_IMS.csv')
    save('IMS.csv',ims)
    folds=[];result=[]
    for name,n in [('IMS',1),('GRM',5),('CMHS',4)]:
        for v in modes:
            rr=[r for r in log if r['variant']==v and r['ds']==name]
            assert len(rr)==n
            pool=[]
            for r in rr:
                stage='check' if v=='full' else 'ablate'
                with np.load(dst/f"{name}_F{r['fold']}_{stage}.npz") as z:
                    j=list(z['variants']).index(v)
                    s=z['scores'][j];w=z['warnings'][j];age=z['age'];y=z['y'];mask=z['mask']
                    yy=y[mask];ww=w[mask];ss=s[mask]
                    conf=np.bincount(2*yy+ww,minlength=4)
                    assert [int(r[c]) for c in m.COUNT[:4]]==list(conf)
                    tp=fp=auc=ap=0
                    for k in sorted(set(ss),reverse=True):
                        label=yy[ss==k];pos=int(label.sum());neg=len(label)-pos
                        auc+=(tp+pos/2)*neg;tp+=pos;fp+=neg
                        ap+=pos*tp/(tp+fp)
                    assert abs(float(r['AP'])-ap/tp)<1e-12 and abs(float(r['ROC_AUC'])-auc/tp/fp)<1e-12
                z={k:(int(r[k]) if r[k] else None) for k in m.COUNT}
                z.update({k:float(r[k]) for k in ['ROC_AUC','AP']})
                pool.append(z)
                folds.append(dict(ds=name,variant=v,fold=r['fold'],**m.pool([z])))
            a=m.pool(pool)
            if v in ['full','relay','uncapped']:
                ref=next(z for z in read(main/'nine_methods.csv') if z['dataset']==name and z['method']=='B1-G')
                assert all(a[k]==float(ref[k]) for k in m.MET)
            c={k:sum(int(z[k]) for z in rr) for k in list(rr[0])[3:15]}
            print(name,v,*[round(a[k],7) if a[k] is not None else "undefined" for k in m.MET],a['FP'],a['FN'],a['false'],a['hit'],c['changed'],c['changed_scored'],c['extra_blank'],c['miss_edge_spikes'],c['transmitted'])
            result.append(dict(dataset=name,variant=v,**a,**c))
    save('folds.csv',folds);save('summary.csv',result)
from models import *
def details():
    assert __debug__
    changes=[];mem=[]
    for ds,i in g.a.p.jobs:
        x,f,age,mask,y=g.a.data(ds,i,None)
        q=g.a.preprocess(x,f)[2]
        ix=1+np.arange(len(age))+3*(np.cumsum(age==0)-1)
        stream=np.full((int(ix[-1]+4),q.shape[1]),-1,dtype=int)
        stream[ix]=q[f:]
        rows=np.vstack([q[:f],stream]).tolist()
        k=m.membership(q,f)[0].astype(int)
        name=g.names[ds];key=f'{name}_F{i+1}'
        ids=g.a.split(ds,i)[-1]['test']
        with np.load(dst/(key+'_check.npz')) as z:
            full=z['warnings'][0]
        with np.load(dst/(key+'_ablate.npz')) as z:
            for idx,v in enumerate(z['variants']):
                w=z['warnings'][idx];s=z['scores'][idx]
                if v!='union':assert np.array_equal(s,k)
                else:assert np.array_equal(s,(~np.isin(q[f:],np.unique(q[:f]))).sum(1))
                h=np.minimum(s,{'binary':1,'uncapped':len(q[0])}.get(v,2))
                H=h+(age>=1)*np.roll(h,1)+(age>=2)*np.roll(h,2)
                pred={'B1':H>=3,'current':h>=2,'any':h>0}.get(v,(h>=2)|((h==1)&(H>=3)))
                assert np.array_equal(w,pred)
                for t in np.flatnonzero(w!=full):
                    uid=ids[t if name=='IMS' else t//(5 if name=='GRM' else 60)]
                    changes.append(dict(dataset=name,fold=i+1,variant=v,source=uid,position=int(t+149 if name=='IMS' else age[t]+1),scored=int(mask[t]),label=int(y[t]) if mask[t] else '',full_MISS_history=' '.join(str(x) for x in k[t-min(age[t],2):t+1]),variant_MISS=int(s[t]),full_OUT=int(full[t]),variant_OUT=int(w[t])))
        for j in range(q.shape[1]):
            mem.append(dict(dataset=name,fold=i+1,channel=j+1,codes=' '.join(map(str,np.unique(q[:f,j]))),union=' '.join(map(str,np.unique(q[:f])))))
    save('differences.csv',changes);save('training_codes.csv',mem)
    print('Decision changes:',len(changes))
    for v in ['current','B1','binary']:
        print(v,Counter((r['dataset'],r['source']) for r in changes if r['scored'] and r['dataset']=='CMHS' and r['variant']==v).most_common(3))
if __name__=='__main__':
    selftest()
    run('check')
    run('ablate')
    main_run()
    details()
