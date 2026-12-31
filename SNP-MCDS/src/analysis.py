"""Generate the supplementary batch audit, IMS trace, Fig. 11 and secondary analyses."""
import csv,json,numpy as np,figure11
from study import main,prior,ps,read,m,a,names
def write(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
audit=[];allcycles=[];control=[];splits=[]
for ds,name in names.items():
    trace=read(ps/(name+'_network.csv'))
    for d,i in a.p.jobs:
        if d!=ds:continue
        key=f'{name}_F{i+1}'
        with np.load(main/(key+'_predictions.npz')) as z:
            age,mask,y,methods,s,w=[z[j] for j in ['age','mask','y','methods','scores','warnings']]
        with np.load(prior/'sensitivity/runs'/(key+'_ref_0.npz')) as z:
            k,flag=z['MISS'],z['OUT']
        x,f,_,_,_,nv,meta=a.split(ds,i)
        splits.append(dict(dataset=name,fold=i+1,training=f,validation=nv,monitored=len(y),normal=int(sum(mask&~y)),abnormal=int(sum(mask&y))))
        h=np.minimum(k,2)
        acc=sum(np.roll(h,j)*(age>=j) for j in range(3))
        pred=h+(acc>=3)>=2
        for j,t in enumerate(range(0,len(k),7200)):
            batch=f'{name}_{i+1}_{j}'
            r=[v for v in trace if v['batch']==batch]
            sl=slice(t,t+7200)
            raw=np.array([int(v['MISS_k']) for v in r])
            warn=np.array([int(v['OUT_warning']) for v in r])
            assert len(raw)==len(k[sl])
            audit.append(dict(batch=batch,records=len(raw),scored=int(mask[sl].sum()),MISS_max=int(raw.max()),
                MISS_differences=int(sum(raw!=k[sl])),OUT_warnings=int(warn.sum()),OUT_differences=int(sum(warn!=flag[sl])),rule_differences=int(sum(warn!=pred[sl]))))
        ctrl=m.triplet(k>0,age)
        control.append(dict(dataset=name,fold=i+1,**m.evaluate(k,y,ctrl,age,mask,ds=='IMS2')))
        if name=='CMHS':
            for method,score,warning in zip(methods,s,w):
                allcycles.append(dict(method=method,**m.evaluate(score,y,warning,age,np.ones_like(mask),False)))
        if name=='IMS':
            records=[];episodes=[]
            q=a.preprocess(x,f)[2]
            for t,source in enumerate(meta['test']):
                records.append(dict(position=t+149,source=source,code=' '.join(map(str,q[f+nv+t])),k=k[t],strength=h[t],cumulative=acc[t],
                    received=trace[t]['OUT_received'],step=trace[t]['OUT_emit_step'],**{v+'_warning':int(b[t]) for v,b in zip(methods,w)}))
            for method,warning in zip(methods,w):
                r=a.episodes(warning,f+nv)
                pos=r['first']
                episodes.append(dict(method=method,**r,time=meta['test'][pos-149] if pos else '',
                    continuity=r['warned']/(985-pos) if pos else '',middle=int(warning[148:-148].sum())))
            write(main/'IMS2_F1_records.csv',records)
            write(main/'ims.csv',episodes)
            figure11.build(main)
assert len(audit)==25 and sum(v['records'] for v in audit)==135136
assert not any(v[j] for v in audit for j in v if j.endswith('differences'))
write(ps/'audit.csv',audit)
write(main/'A7.csv',splits)
write(main/'CMHS_all.csv',[dict(method=j,**m.pool([v for v in allcycles if v['method']==j])) for j in methods])
write(main/'triple.csv',[dict(dataset=j,**m.pool([v for v in control if v['dataset']==j])) for j in names.values()])
