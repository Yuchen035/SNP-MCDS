"""Controlled B1-G ablation graphs. One relay chain per delayed edge, with no sharing."""
from pathlib import Path
import os,sys,csv,numpy as np,json,itertools
from collections import defaultdict,Counter
import study as g,sim_counts
from study import main,ps,m
dst=g.prior/'ablation'
modes=['full','B1','current','union','binary','uncapped','relay','any']
def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(path,rows):
    with (dst/path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def build(d,v):
    assert v in modes

    if v in ['full','union']:return g.graph(d,5,3,3)
    gr=g.net.Graph(v,d,5,lag=7)
    gr.node('MISS');gr.node('OUT')
    c={'binary':1,'uncapped':d}.get(v,2)
    for k in range(1,d+1):gr.rule('MISS',k,k,min(k,c),'h')
    def delayed(target,delay):
        start='MISS'
        if v=='relay':
            for idx in range(delay):
                mid=gr.node(f'RELAY_{target}_{idx+1}')
                gr.connect(start,mid,'h')
                for n in [1,2]:gr.rule(mid,n,n,n,'h')
                start=mid
            delay=0
        gr.connect(start,target,'h',delay)
    if v!='B1':delayed('OUT',3)
    history=v not in ('current','any')
    if history:
        gr.node('COINCIDENCE')
        for i in [1,2,3]:
            shift=gr.node(f'SHIFT_{i}')
            delayed(shift,i)
            for k in range(1,c+1):gr.rule(shift,k,k,k,'i')
            gr.connect(shift,'COINCIDENCE','i')
        for k in range(1,3*c+1):
            if k<3:gr.rule('COINCIDENCE',k,k)
            else:gr.rule('COINCIDENCE',k,k,1,'x')
        gr.connect('COINCIDENCE','OUT','x')
    if v=='B1':gr.rule('OUT',1,1,1,'v')
    for k in range(1,1 if v=='B1' else c+int(history)+1):
        if k==1 and v!='any':gr.rule('OUT',1,1)
        else:gr.rule('OUT',k,k,1,'v')
    gr.connect('OUT','ENV','v')
    full=g.graph(d,5,3,3)
    for n,k in full.init.items():
        if n.startswith(('IN_','CELL_')):gr.node(n,k)
    for e in full.edges:
        if e[0].startswith(('IN_','CELL_')):gr.connect(*e)
    for r in full.rules:
        if r.src.startswith(('IN_','CELL_')):gr.rule(r.src,r.lo,r.consume,r.produce,r.channel)
    gr.vocab=full.vocab.copy();gr.maps=full.maps.copy();gr.marker=full.marker
    return gr.finish()
def expected(k,v):
    # Include blank steps to distinguish real outputs from trailing responses.
    h=np.minimum(k,{'binary':1,'uncapped':100}.get(v,2))
    S=np.convolve(h,[1,1,1])[:len(h)]
    if v=='B1':return S>=3
    if v=='current':return k>=2
    if v=='any':return k>=1
    return (h>=2)|((h>0)&(S>=3))
def selftest():
    log=[];res=[]
    for d in (4,14):
        seq=np.array(list(itertools.product(range(d+1),repeat=3)))
        counts=np.pad(seq,((0,0),(0,3))).ravel()
        x=np.where(np.arange(d)<counts[:,None],5,3)
        x[np.arange(len(x))%6>=3]=-1
        rows=[[3]*d,[-1]*d]+x.tolist()
        for v in modes:
            gr=build(d,v)
            (dst/f'{v}_{d}.json').write_text(json.dumps(gr.export()),encoding='utf8')
            z=sim_counts.run(gr,rows,1)
            raw=np.asarray(z['series'][2:])
            assert np.array_equal(raw[:,0],counts)
            assert np.array_equal(raw[:,2],expected(counts,v))
            if v in ['relay','uncapped']:assert np.array_equal(raw[:,2],expected(counts,'full'))
            res.append(dict(variant=v,**gr.info()))
            log.append(dict(d=d,variant=v,triples=len(seq),mismatches=0))
    save('resources.csv',res);save('tests.csv',log)
    print('Passed all 125 + 3375 triples per variant. The training code in this synthetic check is 3 in every channel.')
if __name__=='__main__':
    assert __debug__
    selftest()
