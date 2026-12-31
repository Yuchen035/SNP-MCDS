"""Run in a new directory from verified raw data; never overwrite a run."""
from pathlib import Path
from datetime import datetime
import argparse,os,sys,subprocess
root=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['all','main','studies','cost','verify','theory'])
    p.add_argument('--raw',type=Path,default=root/'raw')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--run',type=Path,help='existing results directory for studies, cost or verify')
    args=p.parse_args()
    if not __debug__ or args.workers<1:p.error('Enable assertions and set workers >= 1')
    stages={'all':['main','studies','cost','verify']}.get(args.stage,[args.stage])
    run=(args.run or root/'results'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    os.environ.update(SNP_RUN=str(run),SNP_MAIN=str(run/'main'),SNP_RESULTS=str(run/'cost'),
        SNP_FEATURES=str(run/'features'),
        SNP_RAW=str(args.raw.resolve()),SNP_WORKERS=str(args.workers),PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1')
    for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[v]='1'
    def call(filename,*params):
        print('>>>',filename,datetime.now(),flush=True)
        subprocess.run([sys.executable,'-B','-X','utf8','-u',root/filename,*params],cwd=root,check=True)
    if 'main' in stages or 'theory' in stages:
        call('theory/verify.py')
    if 'main' in stages:
        call('preflight.py','--raw',os.environ['SNP_RAW'])
        run.mkdir(parents=True)
        print('Results:',run,flush=True)
        for name in ('extract','network','compare'):call('src/'+name+'.py')
    elif 'theory' not in stages and not (run/'main/nine_methods.csv').exists():
        p.error('Use --run PATH with completed main output')
    if 'studies' in stages:
        for folder in ['sensitivity','ablation','perturb']: (run/folder).mkdir()
        for name in ('study','summarize','ablate','perturb','analysis'):call('src/'+name+'.py')
    if 'cost' in stages:
        (run/'cost').mkdir()
        call('src/benchmark.py','--run',run,'--src',root/'src','--out',run/'cost')
        call('src/report.py',run/'cost')
        call('src/extra.py')
    if 'verify' in stages:call('src/verify_results.py')
    print('Completed:',args.stage,datetime.now())
if __name__=='__main__':main()
