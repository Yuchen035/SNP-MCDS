"""Figure 10: step-by-step simulation, with readout for evaluation only."""
import csv, os, itertools
from pathlib import Path
import numpy as np
import dataflow as a
from optimized import simulate,input_step
folder=Path(os.environ['SNP_RUN'])/'network'
names={'IMS2':'IMS','USP':'GRM','UCI14':'CMHS'}
header=['batch','record_in_batch','input_step','MISS_step_end','MISS_k','OUT_receive_step_end','OUT_received','OUT_emit_step','OUT_warning','env_increment']

def trace(train,test,length):
    f,d=train.shape
    n=len(test)
    log={}
    flags=simulate(train,test,length,quantize=a.quantize,audit=log)
    for i in range(n):
        t=input_step(f,i,length)
        k=log[t+2][0]
        received=log[t+6][1]
        w=int(flags[i])
        assert 0<=k<=d and received in range(4) and w==int(received>=2)
        yield t,t+2,k,t+6,received,t+7,w,int(log[t+7][2])

def main():
    folder.mkdir()
    r=np.array(list(itertools.product(range(3),repeat=3))).ravel()
    test=np.where(np.arange(4)<r[:,None],.99,.51)
    obs=list(trace(np.full((4,4),.51),test,3))
    for i,abc in enumerate(itertools.product(range(3),repeat=3)):
        for j,v in enumerate(abc):
            row=obs[3*i+j]
            assert row[2]==v and row[6]==row[7]==int(v==2 or (v==1 and sum(abc[:j+1])>=3))
    with (folder/'test27.csv').open('x',newline='') as file:
        w=csv.writer(file);w.writerow(header[2:]);w.writerows(obs)
    for ds,name in names.items():
        with (folder/(name+'_network.csv')).open('x',newline='') as file:
            w=csv.writer(file);w.writerow(header)
            for d,i in a.p.jobs:
                if d!=ds:continue
                x,f,age,_,_,nv,_=a.split(ds,i)
                u,_,q=a.preprocess(x,f)
                if not np.isin(q,[1,2,3,4,5]).all():
                    raise ValueError("Figure 10 requires integer codes from 1 to 5.")
                L={'IMS':836,'GRM':5,'CMHS':60}[name]
                assert np.array_equal(age[nv:],np.arange(len(age)-nv)%L)
                # File groups are for export only; the state is maintained for the entire fold.
                for j,row in enumerate(trace(u[:f],u[f+nv:],L)):
                    assert row[-2]==row[-1]
                    w.writerow([f'{name}_{i+1}_{j//7200}',1+j%7200,*row])
                print(name,i+1,j+1,flush=True)
if __name__=='__main__':main()
