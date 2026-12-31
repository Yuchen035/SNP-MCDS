"""Read only the published signals. Paths are supplied by the person running the study."""
from pathlib import Path
import csv, json, hashlib, io, re, zipfile
import argparse
import numpy as np

ROOT = Path(__file__).resolve().parent

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def ims(folder):
    # File names encode acquisition times. Preserve gaps; never synthesize missing records.
    signals = sorted(folder.glob('2004.*'))
    assert len(signals) == 984, 'Use the extracted IMS 2nd_test directory'
    vectors, manifest = [], []
    for path in signals:
        contents = path.read_bytes()
        signal = np.loadtxt(io.BytesIO(contents))
        assert signal.shape == (20480, 4)
        vectors.append(np.sqrt(np.mean(signal**2, axis=0)))
        manifest.append((path.name, hashlib.sha256(contents).hexdigest()))
    return dict(x=np.asarray(vectors), ids=[p.name for p in signals]), manifest

BANDS=(2,3,4,5,6,7,8,9,10,12,16,24,32)
def channel_fractions(samples):
    size=6144
    x=samples[:5*size].reshape(5,size,4)
    hann=np.hanning(size)
    fr=np.fft.rfft((x-x.mean(axis=1,keepdims=True))*hann[None,:,None],axis=1)
    e=(fr.real**2+fr.imag**2)/(size*(hann**2).sum())
    e[:,0]=0
    e[:,1:-1]*=2
    out=[]
    for b in BANDS:
        cut=(np.arange(1,b)*(size//2)+b-1)//b
        parts=[z.sum(1) for z in np.split(e,cut,axis=1)]
        out.append(np.stack(parts,axis=2)/sum(parts)[:,:,None])
    return np.concatenate(out,axis=2)
def usp(paths):
    signals = {}
    # Pin the two published archives. The fault folder inside Bearing.zip
    # is named "Defeito Rolamento"; source membership supplies the label.
    labels = {}
    checks = ['5c8c48af4d5a565dfdb388f9d9b958b5','8282a24b61e926789add7659bb8fb6f1']
    for label,path in enumerate(paths):
        with path.open('rb') as src:
            assert hashlib.file_digest(src,'md5').hexdigest()==checks[label]
        with zipfile.ZipFile(path) as z:
            for key in z.namelist():
                if not key.lower().endswith('.lvm') or '__MACOSX' in key:
                    continue
                data = z.read(key)
                start = data.index(b'X_Value\tTime\tTrigger')
                end = data.index(b'\n', start)
                assert data[start:end].split(b'\t')[3:7] == [
                    b'Accel Coupled H', b'Accel Coupled V', b'Accel Uncoupled H', b'Accel Uncoupled V']
                x = np.loadtxt(io.BytesIO(data[end+1:]), delimiter='\t', usecols=(3,4,5,6))
                assert x.shape == (36000,4) and key not in signals
                signals[key] = channel_fractions(x)
                labels[key] = label
    ids = sorted(signals)
    assert len(ids)==400 and sum(k.startswith('Baseline/') for k in ids)==200
    assert sum(labels.values())==200
    return dict(x=np.stack([signals[k] for k in ids]), ids=ids, labels=[labels[k] for k in ids]), [
        (name,sha(path)) for path,name in zip(paths,['Baseline.zip','Bearing.zip'])]

def uci(path):
    channels = ['TS1','TS2','TS3','TS4','PS1','PS2','PS3','PS4','PS5','PS6',
                'EPS1','FS1','FS2','VS1','CE','CP','SE']
    signals = []
    with zipfile.ZipFile(path) as z:
        for name in channels:
            x = np.loadtxt(z.open(name+'.txt'))
            assert x.shape[0]==2205
            # Align sensor rates to one-second resolution within each 60 s cycle.
            signals.append(x.reshape(2205,60,-1).mean(axis=2))
        profiles = np.loadtxt(z.open('profile.txt'),dtype=int)
        assert profiles.shape==(2205,5)
    return dict(x=np.stack(signals,axis=2), profiles=profiles, channels=channels), [('hydraulic.zip',sha(path))]

if __name__=='__main__':
    import os
    raw=Path(os.environ['SNP_RAW'])
    dst=Path(os.environ['SNP_FEATURES'])
    dst.mkdir()
    for ds,read in [('ims',lambda:ims(raw/'2nd_test')),('usp',lambda:usp([raw/'Baseline.zip',raw/'Bearing.zip'])),('uci',lambda:uci(raw/'hydraulic.zip'))]:
        data,manifest=read()
        if ds=='usp':
            b=np.split(data['x'],np.cumsum(BANDS)[:-1],axis=-1)
            assert all(np.allclose(z.sum(-1),1) for z in b)
            np.savez_compressed(dst/'spectra.npz',ids=data['ids'],labels=data['labels'],**{f'b{n}':v for n,v in zip(BANDS,b)})
            data['x']=b[BANDS.index(8)].copy()
        np.savez_compressed(dst/(ds+'.npz'),**data)
        (dst/(ds+'.json')).write_text(json.dumps(manifest),encoding='utf8')
        print(ds,data['x'].shape,flush=True)
