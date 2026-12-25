"""Download and verify the 16 notices, 16 alert maps and GWTC-6.0 archive.

Run in a scratch directory with source-sha256.txt. Existing files are checked,
never replaced. Python 3.12 standard library only.
"""
import hashlib
from pathlib import Path
import tempfile
import shutil
import urllib.request

BASE = 'https://gracedb.ligo.org/api/v2/superevents/'
ARCHIVE = 'https://zenodo.org/api/records/24406113/files/IGWN-GWTC6p0-31a88669f_20-Archived_Skymaps.tar.gz/content'

import csv
import xml.etree.ElementTree as ET


def pairs():
    with Path('cohort.tsv').open(encoding='ascii') as f:
        rows = csv.DictReader(f, delimiter=chr(9))
        return [(r['event'], r['superevent']) for r in rows if r['amplfi'] == 'Y']


def notices(sid):
    return [f'{sid}-{i}-Preliminary.xml,0' for i in (1, 2)]


def alert_url(name):
    sid, suffix = name.split('-', 1)
    remote = name if name.endswith('.xml,0') else suffix
    return BASE + sid + '/files/' + remote


def parse_xml(name):
    tree = ET.parse(name)
    stamp = tree.findtext('.//Who/Date')
    link = tree.find('.//Param[@name="skymap_fits"]').attrib['value']
    return stamp, link.split('/')[-1]


def check(path, expected):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise ValueError(f'Unexpected file digest for {path.name}')

def fetch():
    for line in Path('source-sha256.txt').read_text(encoding='ascii').splitlines():
        digest, name = line.split()
        if Path(name).name != name or not name.endswith(('.xml,0', '.fits,0', '.fits,1', '.tar.gz')):
            raise ValueError('Unexpected filename')
        path = Path(name)
        if not path.exists():
            url = ARCHIVE if name == 'sky.tar.gz' else alert_url(name)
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
