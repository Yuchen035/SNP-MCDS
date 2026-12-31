"""Check preprocessing alone using raw-feature caches from a main run."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='run containing features/')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run without -O so that checks are active')
    root = Path(__file__).resolve().parent
    os.environ['SNP_FEATURES'] = str((args.run / 'features').resolve())
    sys.path.insert(0, str(root / 'src'))
    import dataflow as a

    with (root / 'checks/main/splits.csv').open(encoding='utf-8-sig') as fp:
        reference = list(csv.DictReader(fp))
    names = {'IMS2': 'IMS', 'USP': 'GRM', 'UCI14': 'CMHS'}
    for (ds, i), row in zip(a.p.jobs, reference, strict=True):
        x, f, age, mask, _, nv, _ = a.split(ds, i)
        name = names[ds]
        assert name == row['dataset'] and int(row['fold']) == i + 1
        assert x.ndim == 3 and x.shape[2] == (8 if name == 'GRM' else 1)
        counts = f, nv, len(age) - nv, mask[nv:].sum()
        assert counts == tuple(int(row[key]) for key in ('training','validation','monitor','evaluation'))
        u, z, q = a.preprocess(x, f)
        assert z.shape == u.shape == q.shape == x.shape[:2]
        assert hashlib.sha256(u.tobytes()).hexdigest() == row['normalized_sha256']
        assert set(np.unique(q)) <= {3, 4, 5}

        # Changing every held-out record must not affect any training output.
        altered = x.copy()
        altered[f:] = 0
        for before, after in zip((u,z,q), a.preprocess(altered, f), strict=True):
            assert np.array_equal(before[:f], after[:f])
        print('PASS', name, i + 1, 'input', x.shape, 'codes', np.unique(q).tolist())
    print('PASS: all 10 splits; normalized hashes and training isolation')


if __name__ == '__main__':
    main()
