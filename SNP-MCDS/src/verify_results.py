"""Read reference numbers only AFTER production of all results."""
import math,json,hashlib,csv,os
from pathlib import Path
from study import read,m
root=Path(__file__).resolve().parents[1]
ref=root/'checks'
run=Path(os.environ['SNP_RUN'])
def same(x,y):
    if x==y:return True
    try:return math.isclose(float(x),float(y),rel_tol=1e-10,abs_tol=1e-12)
    except ValueError:return False
report=[]
for src in sorted(ref.glob('*/*.csv')):
    rel=src.relative_to(ref)
    base,actual=read(src),read(run/rel)
    assert base and len(base)==len(actual),rel
    diffs=0
    for i,(a,b) in enumerate(zip(base,actual),1):
        assert a.keys()==b.keys(),rel
        for k,v in a.items():
            if v==b[k]:continue
            assert same(v,b[k]),(rel,i,k,v,b[k])
            diffs+=1
    report.append(dict(file=rel.as_posix(),rows=len(base),float_differences_within_tolerance=diffs))
    print('PASS',rel,len(base),'rows;',diffs,'numeric differences within tolerance')
assert len(report)==15
import figure11
figure = (run/'main/Figure11.svg').read_bytes()
assert figure == figure11.svg(figure11.plot_rows(run/'main')).encode('utf-8')
assert figure == (run/'main/Figure10.svg').read_bytes()  # Legacy index alias.
records=read(run/'main/IMS2_F1_records.csv')
assert [(r['position'],r['step']) for r in records if r['B1-G_warning']=='1'][0]==('550','509')
assert records[0]['step']=='108' and records[401]['code']=='5 3 4 3'
assert [(r['training'],r['validation'],r['monitor'],r['evaluation']) for r in read(run/'main/splits.csv') if r['dataset']=='IMS']==[('98','50','836','296')]
assert next(r['position'] for r in records if int(r['k']))=='539'
assert all(int(r['received'])==int(r['strength'])+(int(r['cumulative'])>=3) for r in records)
main=read(run/'main/nine_methods.csv')
ranks=[(int(z[k+'_rank']),int(z[k+'_ties'])) for z in main if z['method']=='B1-G' for k in m.MET]
assert [ranks.count((1,1)),sum(v==1 and n>1 for v,n in ranks),sum(v==3 for v,n in ranks)]==[6,10,2]
allcy=read(run/'main/CMHS_all.csv')[0]
assert [round(float(allcy[k]),4) for k in m.MET]==[.9944,.9919,.9997,.9839,.9984,.9984]
assert [round(float(z['recall']),4) for z in read(run/'main/triple.csv')]==[1,.6,.9667]
for dataset,count in [('IMS',836),('GRM',2000),('CMHS',132300)]:
    source=run/'network'/(dataset+'_network.csv')
    h=hashlib.sha256()
    with source.open(encoding='utf-8-sig') as f:
        n=0
        for z in csv.DictReader(f):
            h.update(bytes([int(z[k]) for k in ('MISS_k','OUT_received','OUT_warning','env_increment')]))
            n+=1
    assert n==count and h.hexdigest()==json.loads((ref/'network_digests.json').read_text())[dataset]
    print('PASS network',dataset,n)
extra=json.loads((run/'cost/extra.json').read_text())
for key,expected in json.loads((ref/'delays.json').read_text()).items():
    assert extra[key]['delay']==expected,key
    for mode in ('full','triple'):
        for z in extra[key][mode].values():
            assert len(z['ms'])==7 and min(z['ms'])>0 and z['peak']>0
cost=run/'cost'
logs=read(cost/'trials.csv')
assert len(logs)==810 and all(int(z['differences'])==0 for z in logs)
assert len(read(cost/'rounds.csv'))==189 and len(read(cost/'summary.csv'))==27
assert all(float(z['median_ms'])>0 and float(z['peak_KiB'])>0 for z in read(cost/'summary.csv'))
(run/'verification.json').write_text(json.dumps(dict(status='PASS',comparisons=report,checked_records=135136,benchmark_rows=len(logs)),indent=2),encoding='utf8')
print('PASS: 135136 records; rankings 6 outright / 10 tied first / 2 third. A17/A18 values are measurements, not equality targets.')
