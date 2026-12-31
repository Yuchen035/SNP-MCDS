"""Reconstruct the labelled network from the 23 instructions; check against the supplied lists.
Run with Python 3.9+ in normal mode: python verify.py. No third-party package required.
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent
def rows(name):
    with (BASE/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

program = rows("program.csv")
ids = (["r"+str(i) for i in range(8)] + ["L"+str(i) for i in range(21)]
       + ["halt","in","c1","c2"])
edgefile = [(a["source"],a["target"],int(a["channel"]),int(a["delay"])) for a in rows("edges.csv")]
rulefile = [(a["node"],a["guard"],int(a["minimum"]),int(a["consume"]),int(a["emit"]),int(a["channel"])) for a in rows("rules.csv")]
assert __debug__, "Assertions required"
assert Counter(x["opcode"] for x in program)=={"S":13,"A":9,"H":1}
assert [x["label"] for x in program if "L21" in (x["positive_or_next"],x["zero"])] == ["L17"]
assert [x["label"] for x in program] == ids[8:29]+["L21","halt"]
def build(fuse=True,relay=False):
    # Reconstruct the edges and rules from the program, independently of
    # the CSV lists against which the 33-neuron construction is checked.
    edges = {("ENV","in",1,0),("in","c1",1,0),("in","c2",2,0),("in","L0",3,1),
             ("c1","in",1,0),("c1","r1",1,0),("c2","in",1,0),("c2","r2",1,0),
             ("r0","ENV",3,0),("halt","r0",1,0)}
    rules = []
    def rule(a,k,c,p,ch,periodic=False):
        rules.append((a,"4n+" if periodic else "exact",k,c,p,ch))
    for b in [(8,4,4,1),(4,4,4,1),(5,4,4,2),(7,5,4,3),(6,6,0,0)]:rule("in",*b)
    for a in ["c1","c2"]:rule(a,4,4,4,1)
    for a in ids[:8]:
        rule(a,7,7,1,1,True)
        rule(a,3,3,1,2)
    rule("r0",6,5,1,3,True)
    rule("r0",5,4,0,0,True)
    rule("r0",1,1,1,3)
    for x in program:
        a,op,r,j,k=x["label"],x["opcode"],"r"+x["register"],x["positive_or_next"],x["zero"]
        if fuse and a=="L21":continue
        rule(a,1,1,0,0)
        rule(a,3,3,0,0)
        rule(a,4,4,dict(S=3,A=4,H=2)[op],1)
        if op=="H":continue
        if fuse and a=="L17":
            # Only L17 reaches L21. A single firing increments both r2 and
            # r3 and sends control directly to L18 in the fused construction.
            assert (r,j)==("r2","L21") and (program[21]["register"],program[21]["positive_or_next"])==("3","L18")
            edges.add((a,"r3",1,0))
            j="L18"
        edges.update([(a,r,1,0),(a,j,1,1)])
        if op=="S":edges.update([(a,k,1,1),(r,j,1,0),(r,k,2,0)])
    if relay:
        # Replace each unit delay with two zero-delay edges and a relay
        # that forwards the same number of spikes on the following step.
        for i,(a,b,label,d) in enumerate(sorted(edges)):
            if not d:continue
            c="z"+str(i)
            p=next(t[4] for t in rules if t[0]==a and label==t[5])
            edges.remove((a,b,label,d))
            edges.update([(a,c,label,0),(c,b,1,0)])
            rule(c,p,p,p,1)
    assert not any(a==b for a,b,_,_ in edges)
    assert len({(a,b) for a,b,_,_ in edges})==len(edges)
    assert {a[0] for a in rules}=={a[0] for a in edges}-{"ENV"}
    return sorted(edges),sorted(rules)

def exercise(fuse=True,relay=False):
    edges,rules = build(fuse,relay)
    if fuse and not relay:
        assert edges==sorted(edgefile) and rules==sorted(rulefile)
        assert {a[0] for a in rules}==set(ids)
    bynode=defaultdict(list)
    out=defaultdict(list)
    for n,g,m,c,p,h in rules:bynode[n].append((g,m,c,p,h))
    for a,b,h,d in edges:out[a,h].append((b,d))
    peak=[0,0]
    def step(state,due,external=0):
        # Test every guard on the step-entry state. Only after all rules
        # have fired do arrivals become part of the next configuration.
        nxt=Counter(state)
        future=[]
        delivery=due[:]
        if external: delivery.append(("in",external))
        for a,v in state.items():
            if not v:continue
            valid=[(c,p,h) for g,m,c,p,h in bynode[a] if v==m or (g=="4n+" and v>m and (v-m)%4==0)]
            assert len(valid)<=1
            if not valid:continue
            c,p,h=valid[0]
            nxt[a]-=c
            if p:
                for b,d in out[a,h]:
                    (future if d else delivery).append((b,p))
        for b,p in delivery:nxt[b]+=p
        peak[0]=max(peak[0],len(future))
        peak[1]=max(peak[1],sum(p for _,p in future))
        assert all(v>=0 for v in nxt.values())
        emitted=nxt.pop("ENV",0)
        return +nxt,future,emitted
    for x in range(1,17):
        # The two input intervals must initialize r1 and r2 with four
        # spikes per unit and leave L0 ready to start the program.
        for y in range(1,17):
            stim={0:8,x:1,x+y:2}
            s,d=Counter(),[]
            for t in range(x+y+3):
                s,d,o=step(s,d,stim.get(t,0))
                assert not o
            assert not d and s==Counter(r1=4*x,r2=4*y,L0=4),(x,y,s,d)
    trials=0
    for ix,ins in enumerate(program[:-1]):
        if fuse and ix==21:continue
        for n in range(16):
            vals=[(n+2*j+3)%16 for j in range(8)]
            r=int(ins["register"])
            vals[r]=n
            s=Counter({"r"+str(i):4*v for i,v in enumerate(vals) if v})
            s[ins["label"]]=4
            j=ins["positive_or_next"]
            if ins["opcode"]=="A":
                vals[r]+=1
                if fuse and ix==17:
                    vals[3]+=1
                    j=program[21]["positive_or_next"]
            elif n:vals[r]-=1
            else:j=ins["zero"]
            s,d,o=step(s,[])
            assert not o
            s,d,o=step(s,d)
            assert not d and not o and s[j]==4
            assert [s[a] for a in ids[:8]]==[4*v for v in vals]
            residue={a:v for a,v in s.items() if a not in ids[:8] and a!=j}
            assert all((a.startswith("L") or a=="halt") and v in (1,3) for a,v in residue.items())
            # Hold back the successor to isolate the forgetting rules:
            # no residual instruction spikes should survive one more step.
            s.pop(j)
            clean,d,o=step(s,[])
            assert not d and not o and all(a in ids[:8] for a in clean)
            trials+=1
    for n in range(1,65):
        # FIN encodes a positive result in the interval between two outputs.
        s,d=Counter(r0=4*n,halt=4),[]
        spikes=[]
        for t in range(1,n+4):
            s,d,o=step(s,d)
            if o:spikes.append((t,o))
        assert not s and not d and spikes==[(2,1),(n+2,1)]
    print(len(bynode),"nodes;",len(rules),"rules;",len(edges),"edges including both interfaces;",trials,"transitions; peak",peak)
    print("delays",Counter(e[3] for e in edges),"channels",Counter(e[2] for e in edges),"max in",Counter(e[1] for e in edges).most_common(1),"forgetting",sum(not a[4] for a in rules))
    # Two trace witnesses selected to exercise the merged block and positive FIN.
    # They are correctness examples, not a random sample or a runtime benchmark.
    completed=0
    for x,answer,known_steps in [(323,1,31023),(2159,2,381741)]:
        for y in (1,):
            visits=merges=0
            s,d=Counter(),[]
            stim={0:8,x:1,x+y:2}
            for t in range(x+y+3):
                s,d,o=step(s,d,stim.get(t,0))
                assert not o
            registers=[0,x,y,0,0,0,0,0]
            pc="L0"
            for _ in range(known_steps+1):
                assert not d and s[pc]==4
                assert [s[n] for n in ids[:8]]==[4*k for k in registers]
                assert all(u in ids[:8] or u==pc or (u in ids[8:30]+["L21"] and v in (1,3)) for u,v in s.items())
                if pc=="halt":
                    n=registers[0]
                    assert n==answer and merges==1 and visits==known_steps-int(fuse)
                    events=[]
                    for j in range(1,n+4):
                        s,d,o=step(s,d)
                        if o:events.append((j,o))
                    assert not d and events==[(2,1),(n+2,1)]
                    assert not any(t in s for t in ids[8:]+["L21"])
                    t0=x+y+2+2*visits
                    output=[t0+dt for dt,p in events]
                    print("Trace",x,y,"steps",visits,"output times",output,"result",output[1]-output[0])
                    completed+=1
                    break
                if pc=='L17':merges+=1
                visits+=1
                for _ in range(2 if fuse and pc=="L17" else 1):
                    line=program[int(pc[1:])]
                    a=int(line["register"])
                    pc=line["positive_or_next"]
                    if line["opcode"]=="A":registers[a]+=1
                    elif registers[a]:registers[a]-=1
                    else:pc=line["zero"]
                for j in range(2):
                    s,d,o=step(s,d)
                    assert not o
                assert s[pc]==4 and not d and [s[n] for n in ids[:8]]==[4*k for k in registers]
    assert completed==2
    assert peak==([0,0] if relay else [2,6])
    print("PASS: 256 input pairs, 64 positive FIN cases, instruction tests and two end-to-end traces")
if __name__=="__main__":
    exercise(True)
    exercise(False)
    exercise(True,True)
    print("PASS: each network also checked on 256 input pairs and 64 positive outputs.")
