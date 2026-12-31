# Combine the reference runs and one-parameter sweeps produced by study.py.
from study import *
from collections import Counter
def summary():
    assert __debug__
    tab=read(dst/'reference.csv')+read(dst/'experiments.csv')
    assert len(tab)==281
    result=[]
    for ds,name in names.items():
        for axis,vals in list(levels.items())+[('fit',sizes[ds])]:
            if axis=='bands' and name!='GRM':continue
            for v in vals:
                default=F[ds] if axis=='fit' else base[axis]
                # The fit-size sweep has its own default run because IMS
                # uses a common scoring interval across training sizes.
                mode,key=('ref',0) if v==default and axis!='fit' else (axis,v)
                rr=[r for r in tab if r['ds']==name and r['axis']==mode and float(r['value'])==key]
                assert len(rr)=={'IMS':1,'GRM':5,'CMHS':4}[name]
                pool=[]
                for r in rr:
                    z={k:int(r[k]) if r[k] else None for k in m.COUNT}
                    z.update({k:float(r[k]) for k in ['ROC_AUC','AP']})
                    pool.append(z)
                # Pool confusion counts for the four threshold metrics;
                # average ROC-AUC and AP across folds without pooling scores.
                data=m.pool(pool)
                if v==default and not (name=='IMS' and axis=='fit'):
                    ref=next(z for z in read(main/'nine_methods.csv') if z['dataset']==name and z['method']=='B1-G')
                    assert all(float(ref[k])==data[k] for k in m.MET)
                row=dict(ds=name,axis=axis,value=v,default=int(v==default),**data,
                         **{k:sum(int(r[k]) for r in rr) for k in ['n','scored','alarms','changed']},
                         **{k:rr[0][k] for k in ['first','sustained','segments','periods']})
                result.append(row)
                print(name,axis,v,'FP/FN',data['FP'],data['FN'],'acc',round(data['accuracy'],6),'prec',round(data['precision'] or 0,6),'rec',round(data['recall'],6),'AUC/AP',round(data['ROC_AUC'],6),round(data['AP'],6),'events',row['first'],row['sustained'],row['segments'],'diff',row['changed'])
    save('summary.csv',result)
if __name__=='__main__':summary()
