"""Import the IMS run used in this study. No downloads unless --download is requested."""
from pathlib import Path
import argparse, csv, hashlib, os, shutil, subprocess, sys, tempfile, zipfile, struct, zlib

ROOT = Path(__file__).resolve().parent
MIRROR = "https://www.kaggle.com/datasets/vinayak123tyagi/bearing-dataset"
URL = "https://api.kaggle.com/v1/datasets/download/vinayak123tyagi/bearing-dataset?datasetVersionNumber=1"
FIRST, LAST = 622680170, 767527980  # contiguous ZIP members: 2nd_test/2nd_test/*
SEGMENT_SHA = "422fd948232ab52880ad8326493d98e4837734d9cf94488a0640e95e600713a0"
LIMIT = 1024*1024

def manifest():
    with (ROOT/'checks/ims_sha256.csv').open(encoding='utf-8-sig') as f:
        expected={r['source']:r['sha256'] for r in csv.DictReader(f)}
    if len(expected)!=984 or any(len(k)!=19 or not k.startswith('2004.') or not k.replace('.','').isdigit() for k in expected):
        raise ValueError('Unexpected IMS manifest. Check the package SHA256SUMS or extract a clean copy.')
    return expected

def verify(data,name,expected):
    if hashlib.sha256(data).hexdigest()!=expected[name]:
        raise ValueError('IMS SHA-256 mismatch: '+name+'; preserve the original bytes and line endings.')

def save(dest,name,data,expected):
    verify(data,name,expected)
    with (dest/name).open('xb') as f:f.write(data)

def check(directory,expected):
    if not directory.is_dir():raise ValueError('Not a directory: '+str(directory))
    files={p.name for p in directory.glob('2004.*')}
    if files!=set(expected):
        raise ValueError(f'Expected 984 timestamped files directly under {directory}. Missing: {len(set(expected)-files)}, extra: {len(files-set(expected))}.')
    for name in expected:
        with (directory/name).open('rb') as f:verify(f.read(LIMIT+1),name,expected)

def manual(path,dest,expected):
    if path.is_dir():
        for name in expected:
            with (path/name).open('rb') as f:save(dest,name,f.read(LIMIT+1),expected)
        return
    if not zipfile.is_zipfile(path):raise ValueError('Use the mirror ZIP or the extracted folder of timestamped files.')
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            name=info.filename.rsplit('/',1)[-1]
            if name not in expected:continue
            if info.file_size>LIMIT:raise ValueError('Oversized archive entry: '+name)
            with z.open(info) as f:save(dest,name,f.read(LIMIT),expected)

def download(segment,dest,expected):
    # Only the public compressed members, not the other two runs. This fixed region
    # is valid ONLY for the exact v1 archive; reject any change before decoding.
    curl=shutil.which('curl.exe' if os.name=='nt' else 'curl')
    if not curl:raise ValueError('curl is required for --download; use --from-path instead.')
    size=LAST-FIRST+1
    print('Downloading the IMS subset (145 MB) from',MIRROR,flush=True)
    res=subprocess.run([curl,'-q','--proto','=https','--proto-redir','=https','--fail','--silent','--show-error',
                        '--location','--max-redirs','5','--retry','2','--connect-timeout','30','--max-time','600',
                        '--range',f'{FIRST}-{LAST}','--max-filesize',str(size),'--output',str(segment),
                        '--write-out','%{http_code}',URL],stdout=subprocess.PIPE)
    if res.returncode or res.stdout.strip()!=b'206' or segment.stat().st_size!=size:
        raise ValueError('Mirror did not return the expected partial data. Download the ZIP in your browser and use --from-path.')
    with segment.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=SEGMENT_SHA:
            raise ValueError('Archive layout changed. Use --from-path with the full ZIP to check individual files.')
        f.seek(0)
        for name in expected:
            sig,_,flags,method,_,_,_,packed,plain,nlen,xlen=struct.unpack('<4s5H3I2H',f.read(30))
            entry=f.read(nlen).decode('ascii')
            extra=f.read(xlen)
            if packed==plain==0xffffffff:
                tag,length,plain,packed=struct.unpack('<HHQQ',extra)
                if (tag,length)!=(1,16):raise ValueError('Unexpected ZIP64 size field.')
            if (sig!=b'PK\x03\x04' or flags!=0 or method!=8 or entry!='2nd_test/2nd_test/'+name or
                    packed>LIMIT or plain>LIMIT):
                raise ValueError('Unexpected ZIP member: '+name)
            data=zlib.decompress(f.read(packed),-15)
            if len(data)!=plain:raise ValueError('Unexpected size: '+name)
            save(dest,name,data,expected)
        if f.tell()!=size:raise ValueError('Unexpected bytes after the last member.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--download',action='store_true',help='request the v1 subset from the public Kaggle mirror')
    group.add_argument('--from-path',type=Path,help='full mirror ZIP or folder containing the 984 original files')
    group.add_argument('--check',action='store_true',help='only verify the local IMS files')
    p.add_argument('--raw',type=Path,default=Path(os.getenv('SNP_RAW',ROOT/'raw')))
    opt=p.parse_args()
    expected=manifest()
    root=opt.raw.resolve()
    target=root/'2nd_test'
    if opt.check or target.exists() or target.is_symlink():
        print('Checking existing directory only. No data will be replaced.')
        check(target,expected)
    else:
        root.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='ims_import_',dir=root) as temp:
            folder=Path(temp)/'2nd_test'
            folder.mkdir()
            if opt.download:download(Path(temp)/'v1.part',folder,expected)
            else:manual(opt.from_path.resolve(),folder,expected)
            check(folder,expected)
            if target.exists() or target.is_symlink():raise FileExistsError(target)
            folder.rename(target)
    print('PASS IMS: 984/984 SHA-256 checks matched:',target)

if __name__=='__main__':
    try:main()
    except (OSError,ValueError,zipfile.BadZipFile,struct.error,zlib.error) as e:
        print('IMS import failed:',e,file=sys.stderr)
        print('See REVIEWER_SETUP.md, section 2. Use a new --raw directory if an existing copy is incomplete.',file=sys.stderr)
        sys.exit(1)
