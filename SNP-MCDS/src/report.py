"""Validate per-fold results, rank without rounding, aggregate seven rounds."""
from pathlib import Path
import csv,json,hashlib,statistics,sys
root=Path(sys.argv[1])
def read(path):
    with (root/path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(path,rows):
    with (root/path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
data=read('trials.csv')
env=json.loads((root/'system.json').read_text())
assert all(r['output_bytes']==r['records'] and r['block_size']=='32' and r['differences']=='0' for r in data)
assert len(set((r['dataset'],r['method'],r['rep'],r['fold']) for r in data))==len(data)
summary=[];rounds=[]
for ds,n,nf in [('IMS',836,1),('GRM',2000,5),('CMHS',132300,4)]:
    rows=[r for r in data if r['dataset']==ds]
    reps=[rep for rep in ['warmup','memory',*map(str,range(1,8))] if sum(r['rep']==rep for r in rows)==nf*9]
    print(ds,len(rows),reps)
    if 'memory' not in reps:continue
    group=[]
    for d,m in dict.fromkeys((r["dataset"],r["method"]) for r in data):
        if d!=ds:continue
        t=[];counts=None
        for rep in reps:
            rr=sorted([r for r in rows if r['method']==m and r['rep']==rep],key=lambda x:int(x['fold']))
            assert [int(r['fold']) for r in rr]==list(range(1,nf+1))
            assert sum(int(r['records']) for r in rr)==n
            ct=[int(r['warnings']) for r in rr]
            assert counts==None or counts==ct
            counts=ct
            if rep=='memory':
                peak=max(int(r['peak_bytes']) for r in rr)
            elif rep.isdigit():
                dt=sum(int(r['ns']) for r in rr)
                t.append(dt)
                rounds.append(dict(dataset=ds,method=m,round=rep,total_ms=dt/1e6))
        group.append(dict(dataset=ds,method=m,median_ms=statistics.median(t)/1e6 if t else None,time_rank=None,
            peak_KiB=peak/1024,memory_rank=None,min_ms=min(t)/1e6 if t else None,max_ms=max(t)/1e6 if t else None,records=n,warnings=sum(counts),rounds=len(t),differences=0))
    assert len(group)==9
    for r in group:
        for k,col in [('time_rank','median_ms'),('memory_rank','peak_KiB')]:
            if r[col] is not None:r[k]=1+sum(a[col]<r[col] for a in group)
        print(r['method'],r['median_ms'],r['time_rank'],round(r['peak_KiB'],4),r['memory_rank'])
    summary+=group
if len(data)==810:
    assert 'finished' in env and len(summary)==27 and len(rounds)==189
    for r in rounds:
        r['rank']=1+sum(u['total_ms']<r['total_ms'] for u in rounds if u['dataset']==r['dataset'] and u['round']==r['round'])
    write('summary.csv',summary)
    write('rounds.csv',rounds)
    print('SNP-MCDS:',[r['rank'] for r in rounds if r['method']=='SNP-MCDS'])

