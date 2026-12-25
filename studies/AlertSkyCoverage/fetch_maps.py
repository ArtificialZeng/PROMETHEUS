"""Download and verify the seven source files and one sky-map archive.

Run in a scratch directory with source-sha256.txt. Existing files are checked,
never replaced. Python 3.12 standard library only.
"""
import hashlib
from pathlib import Path
import tempfile
import shutil
import urllib.request

BASE = 'https://gracedb.ligo.org/api/v2/superevents/S250830bp/files/'
ARCHIVE = 'https://zenodo.org/api/records/24406113/files/IGWN-GWTC6p0-31a88669f_20-Archived_Skymaps.tar.gz/content'

def check(path, expected):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise ValueError(f'Unexpected file digest for {path.name}')

def fetch():
    for line in Path('source-sha256.txt').read_text(encoding='ascii').splitlines():
        digest, name = line.split()
        if Path(name).name != name or not name.endswith(('.xml,0', '.fits,0', '.tar.gz')):
            raise ValueError('Unexpected filename')
        path = Path(name)
        if not path.exists():
            url = ARCHIVE if name == 'sky.tar.gz' else BASE + name
            with tempfile.TemporaryDirectory(dir='.') as tmp:
                scratch = Path(tmp) / name
                with urllib.request.urlopen(url, timeout=180) as src, scratch.open('xb') as f:
                    shutil.copyfileobj(src, f)
                check(scratch, digest)
                path.hardlink_to(scratch)
        check(path, digest)
        print('OK', name)

if __name__ == '__main__':
    fetch()
