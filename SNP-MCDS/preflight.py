"""Read-only preflight for the SNP-MCDS archive. Python 3.11+. No downloads."""
from pathlib import Path
import argparse, csv, hashlib, importlib, os, platform, shutil, subprocess, sys

def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent,help='extracted SNP-MCDS directory')
    parser.add_argument('--ims-only',action='store_true',help='check only the data needed by IMS')
    parser.add_argument('--features',type=Path,help='check cached file presence instead of raw digests')
    parser.add_argument('--raw',type=Path,help='raw data directory, default: ROOT/raw')
    args=parser.parse_args()
    root=args.root.resolve()
    raw=(args.raw or Path(os.environ.get("SNP_RAW",root/"raw"))).resolve()
    problems=[]
    def check(ok,title,details=''):
        print('OK  ' if ok else 'FAIL',title,details)
        if not ok:problems.append(title)
    print('Package:',root)
    print('Data:',args.features or raw)
    if not (root/'SHA256SUMS').is_file():
        print('FAIL: use --root to name the extracted folder containing reproduce.py.')
        return 2
    bad=[]
    for line in (root/'SHA256SUMS').read_text('utf8').splitlines():
        h,f=line.split('  ',1)
        p=root/f
        if not p.is_file() or digest(p)!=h:bad.append(f)
    check(not bad,'manifest',', '.join(bad[:3]))
    check(__debug__,'Python assertions enabled')
    print('Python:',sys.version.split()[0],platform.machine(),sys.executable)
    if sys.version_info[:2]!=(3,14):print('NOTE: reference version is CPython 3.14.3.')
    try:
        np=importlib.import_module('numpy')
        check(np.__version__=='2.4.4','numpy==2.4.4',np.__version__)
    except ImportError:
        check(False,'NumPy','Run python -m pip install -r requirements.txt')
    if bad:return 1
    from src.paper_names import FEATURE
    for ds in (['ims'] if args.ims_only else ['ims','usp','uci']):
        if args.features:
            path=args.features/(ds+'.npz')
            check(path.is_file(),FEATURE[ds]+' cache (presence only)',str(path))
            continue
        d=(raw/'2nd_test') if ds=='ims' else raw
        with (root/'checks'/(ds+'_sha256.csv')).open(encoding='utf-8-sig') as f:
            ref=list(csv.DictReader(f))
        missing=[];diff=[]
        for row in ref:
            p=d/row['source']
            if not p.is_file():missing.append(p.name)
            elif digest(p)!=row['sha256']:diff.append(p.name)
        extra=list({p.name for p in d.glob('2004.*')}-{r['source'] for r in ref}) if ds=='ims' else []
        detail=f'{len(ref)} expected, missing={len(missing)}, modified={len(diff)}, extra={len(extra)}'
        if missing or diff or extra:detail+=f'; first: {d/(missing+diff+extra)[0]}'
        check(not(missing or diff or extra),FEATURE[ds],detail)
        if ds=='ims' and (missing or diff or extra):
            print('See REVIEWER_SETUP.md section 2: python fetch_ims.py --download or --from-path. Existing files are never replaced.')
    if problems:
        print('Fix before running:',', '.join(problems))
        return 1
    print('Preflight passed. This does not replace a live simulation or a full run.')
    return 0
if __name__=='__main__':sys.exit(main())
