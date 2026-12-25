"""Lossless frequency table of six signs per posterior sample.

Run with Python 3 and h5py beside both LVK GWTC-6.0 combined PE releases.
Zenodo 24406113, Creative Commons Attribution 4.0.
"""
import hashlib
import math
from collections import Counter
from pathlib import Path
import h5py

FIELDS = ('chi_eff', 'spin_1z', 'spin_2z', 'chi_eff_infinity',
          'spin_1z_infinity', 'spin_2z_infinity')


def symbol(x):
    if not math.isfinite(x):
        return 'x'
    return 'm' if x < 0 else 'p' if x > 0 else 'z'


def pack():
    lines = []
    for event, total in [('GW250813_021200', 5), ('GW250818_020858', 4)]:
        path = f'IGWN-GWTC6p0-31a88669f_20-{event}-combined_PEDataRelease.hdf5'
        with h5py.File(path, 'r') as f:
            names = sorted(k for k in f if k.startswith('C00:'))
            assert len(names) == total
            for name in names:
                d = f[name]['posterior_samples']
                assert not any('weight' in x for x in d.dtype.names)
                rows = d[()]
                assert all(x in d.dtype.names for x in FIELDS)
                counts = Counter(''.join(symbol(row[x]) for x in FIELDS)
                                 for row in rows)
                assert sum(counts.values()) == len(rows)
                lines.append(f'@ {event} {name} {len(rows)}')
                lines.extend(f'{k} {counts[k]}' for k in sorted(counts))
    out = ('\n'.join(lines) + '\n').encode('ascii')
    Path('signs.txt').write_bytes(out)
    print(len(out), hashlib.sha256(out).hexdigest())


if __name__ == '__main__':
    pack()
