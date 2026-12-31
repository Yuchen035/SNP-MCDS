# Expand the distinct histories simulated in perturb.py back to the original
# windows before counting new warnings. Equal encodings can occur many times.
from perturb import np,b,dst,save,mags
from collections import Counter
import itertools
rows=[]
for line in b.read(dst/'checks.csv'):
    ds,i=line['ds'],int(line['fold'])
    with np.load(dst/'runs'/f'{ds}_F{i}.npz') as v:
        refs,out,miss,st,w,sd=[v[t] for t in ['refs','out','miss','st','base_w','sd']]
    base=w[st[:,None]+np.arange(3)]
    channels=np.load(b.prior/'features/uci.npz')['channels'][:14] if ds=='CMHS' else ['Ch1','Ch2','Ch3','Ch4']
    for l,mag in enumerate(mags):
        for j,channel in enumerate(channels):
            # The negative offset can violate nonnegativity. Use its valid
            # windows for both signs in paired comparisons; positive_all
            # also includes the windows excluded from those pairs.
            valid=refs[l,0,j]>=0
            for side,sign in enumerate([-1,1]):
                for group in (['paired','positive_all'] if side else ['paired']):
                    ok=valid if group=='paired' else np.ones(len(st),bool)
                    r=refs[l,side,j,ok]
                    assert (r>=0).all()
                    # A warning is new only if the matching baseline was
                    # silent at the last record (sel) or throughout (allsel).
                    sel=~base[ok,2]
                    allsel=~base[ok].any(1)
                    # Skip the two preceding records used only for context.
                    result=out[r,2:]
                    rows.append(dict(ds=ds,fold=i,channel=channel,sd=sd[j],scope=group,sigma=mag,direction=sign,
                        candidates=len(st),within_bounds=int(ok.sum()),eligible_last=int(sel.sum()),
                        new_last=int(result[sel,2].sum()),eligible_any=int(allsel.sum()),
                        new_any=int(result[allsel].any(1).sum()),unseen_last=int((miss[r[sel],4]>0).sum())))
save('detail.csv',rows)
def agg(keys):
    # Pool counts before dividing, since eligible window counts vary by fold.
    result=[]
    key=lambda r:tuple(r[k] for k in keys)
    for k,g in itertools.groupby(sorted(rows,key=key),key):
        group=list(g)
        r=dict(zip(keys,k))
        for h in list(rows[0])[7:]:r[h]=sum(row[h] for row in group)
        for suffix in ('last','any'):
            den=r['eligible_'+suffix]
            r['rate_'+suffix]=r['new_'+suffix]/den if den else ''
        result.append(r)
    return result
out=agg(['ds','scope','sigma','direction'])
save('summary.csv',out)
save('channels.csv',agg(['ds','scope','sigma','direction','channel']))
for ds in ['IMS','GRM','CMHS']:
    print(ds,'sigma valid eligible negative positive positive_all')
    for m in mags:
        r,s,t=[r for r in out if r['ds']==ds and r['sigma']==m]
        assert r['eligible_last']==s['eligible_last']
        print(m,r['within_bounds'],r['eligible_last'],r['new_last'],s['new_last'],t['new_last'],'/',t['eligible_last'])
