# Table A17 compares the graph and a direct check on identical quantized
# inputs. Table A18 uses a different starting point (normalized features).
import sys,os,csv,gc,time,statistics,tracemalloc,json
from pathlib import Path
import study as b,original_sim,controls
from types import SimpleNamespace
D=Path(os.environ['SNP_RESULTS'])
R=Path(os.environ['SNP_MAIN'])
r=SimpleNamespace(a=b.a,m=b.m,prepare=b.a.split)
np=b.np
def run(rows,f,mode,graph,off=()):
 # Both implementations return the record trace and the final per-channel
 # memory. The triple control requires three consecutive nonzero counts.
 if not graph:
  if mode=='triple':return original_sim.oracle(rows,f)
  seen=[set(a) for a in zip(*rows[:f])]
  out=[(0,0,0)]*f
  x=y=0
  for row in rows[f:]:
   # A row of -1 denotes an empty step. x and y hold the two past intensities.
   k=0 if row[0]==-1 else sum(q not in seen[j] for j,q in enumerate(row))
   h=min(2,k)
   out.append((k,int(k>0),int(h>=2 or h==1 and h+x+y>=3)))
   x,y=y,h
  return out,seen
 d=len(rows[0])
 g=b.graph(d,5,3,3) if mode=='full' else controls.separate(d,5,teacher=False)
 if off:
  g.arcs['MISS','h']=[(n,0 if n in off else t) for n,t in g.arcs['MISS','h']]
  g.edges=[(a,n,c,0 if a=='MISS' and n in off else t) for a,n,c,t in g.edges]
 rr=b.sim_counts.run(g,rows,f,log=False)
 # Decode the stored spikes so the two representations can be compared.
 seen=[set() for _ in rows[0]]
 for (j,v),(cell,_) in g.maps.items():
  state=rr['final'][cell]
  assert state in (0,2)
  if state:seen[j].add(v)
 return rr['series'],seen
res={}
for ds,name in b.names.items():
 folds=[]
 for dd,i in r.a.p.jobs:
  if ds!=dd:continue
  x,f,age,mask,y,nv,meta=r.prepare(ds,i)
  q=r.a.preprocess(x,f)[2]
  with np.load(R/f'{name}_F{i+1}_predictions.npz') as z:
   s=z['scores'][0];w=z['warnings'][0]
  if name=='IMS':print('IMS',q[:2],q[544:548])
  folds.append((f,q[:f],q[f+nv:],age[nv:],s,w))
 res[name]={}
 for mode in ['full','triple']:
  sets=[]
  for f,tr,te,age,s,w in folds:
   # ix maps real test records to stream positions, skipping boundary gaps.
   ix=np.arange(len(age))+3*(np.cumsum(age==0)-1)
   if mode=='full':
    ix+=1
    stream=np.full((ix[-1]+4,tr.shape[1]),-1)
   else:stream=np.tile(tr[0],(ix[-1]+1,1))
   stream[ix]=te
   rows=np.vstack([tr,stream]).tolist()
   exp=run(rows,f,mode,False)
   obs=np.array(exp[0][f:])
   assert np.array_equal(obs[ix,0],s)
   if mode=='full':assert np.array_equal(obs[ix,2],w)
   else:assert np.array_equal(obs[ix,2],r.m.triplet(s>0,age))
   sets.append((rows,f,exp,ix))
  result={}
  # Round 0 warms up both paths; rounds 1-7 time them in alternating order.
  # Only round 8 traces allocations, taking the largest peak across folds.
  for j in range(9):
   mem=j==8
   for g in ([0,1] if j%2==0 else [1,0]):
    peak=total=0
    for rows,f,exp,ix in sets:
     gc.collect()
     if mem:tracemalloc.start(1)
     start=time.perf_counter_ns()
     out=run(rows,f,mode,g)
     total+=time.perf_counter_ns()-start
     if mem:
      peak=max(peak,tracemalloc.get_traced_memory()[1])
      tracemalloc.stop()
     assert out==exp
     del out
    record=result.setdefault(g,dict(ms=[]))
    if mem:record.update(peak=peak/1048576,median=statistics.median(record['ms']))
    elif j:record['ms'].append(total/1e6)
   print(name,mode,j,flush=True)
  res[name][mode]=result
  if mode=='full':
   dd=[]
   # Remove delays on the direct path, the three relays, or both. Count
   # changed scores, changed decisions and warnings outside record slots.
   for off in [('OUT',),('SHIFT_1','SHIFT_2','SHIFT_3'),('OUT','SHIFT_1','SHIFT_2','SHIFT_3')]:
    changes=np.zeros(3,dtype=int)
    for rows,f,exp,ix in sets:
     padded=rows[:f]+[[-1]*len(rows[0])]*4+rows[f:]
     out=run(padded,f,mode,True,off)
     a=np.asarray(out[0][f:]);e=np.asarray(exp[0][f:])
     changes+=[np.count_nonzero(a[ix+4,0]!=e[ix,0]),np.count_nonzero(a[ix+4,2]!=e[ix,2]),np.delete(a[:,2],ix+4).sum()]
    dd.append(changes.tolist())
   res[name]['delay']=dd
  (D/'extra.json').write_text(json.dumps(res,indent=1))
