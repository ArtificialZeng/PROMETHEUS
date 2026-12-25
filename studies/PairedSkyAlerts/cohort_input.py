"""Build the two-area packet and the alert timeline from versioned sky maps."""
from pathlib import Path
import gzip,hashlib,tarfile
import extract_bands as g
from sources import pairs, notices, parse_xml

with g.TAR.open('rb') as f:
    assert hashlib.file_digest(f,'md5').hexdigest()=='56bc9f8997fea760cff2ad287266ae0d'
obs=pairs()
assert len(obs)==8 and all(s!='S250830bp' for _,s in obs)
ps={event:{} for event,_ in obs}
with tarfile.open(g.TAR) as src:
    for member in src:
        if not member.isfile() or '-C00_' not in member.name:continue
        event=member.name.split('31a88669f_20-')[-1].split('-')[0]
        if event not in ps:continue
        label=member.name.split('-C00_')[1].split('_Skymap_')[0]
        if label not in g.LABELS:continue
        assert label not in ps[event]
        ps[event][label]=g.pack(g.load(gzip.decompress(src.extractfile(member).read())))
out=['id stage units alert XPHM XPNR SEOB RIFT']
meta=['id event sid issuedUTC_A file_A issuedUTC_B file_B']
for i,(event,sid) in enumerate(obs,1):
    assert set(ps[event])==set(g.LABELS)
    files=notices(sid)
    assert len(files)==2
    ((ta,a),(tb,b))=map(parse_xml,files)
    assert a.startswith('amplfi.multiorder.fits,') and b.startswith('bayestar.multiorder.fits,') and ta<tb
    meta.append(f'{i} {event} {sid} {ta} {a} {tb} {b}')
    for stage,name in zip('AB',[a,b]):
        sky=g.load(Path(sid+'-'+name).read_bytes())
        tiles,n=g.label_intervals(sky)
        units=[0]*n
        for l,h,j in tiles: units[j]+=h-l
        assert sum(units)==g.N and min(units)>0
        columns=[g.masses(tiles,n,post) for post in [g.pack(sky)]+[ps[event][k]for k in g.LABELS]]
        assert all(abs(sum(c)-g.SCALE)<=n for c in columns)
        for row in zip(units,*columns):
            out.append(f'{i} {stage} '+' '.join(str(v) for v in row))
data=('\n'.join(out)+'\n').encode('ascii')
Path('GW04.txt').write_bytes(data)
Path('notices.txt').write_text('\n'.join(meta)+'\n')
print(len(out)-1,'bands',len(data),'bytes',hashlib.sha256(data).hexdigest())
