"""Pack disjoint density bands of the S250830bp alerts for a cross-map comparison.

Requirements: Python 3.12, astropy 8.0.3. Use the three versioned GraceDB
FITS files in ALERT and the GWTC-6.0 archive named sky.tar.gz. Keep the
original NUNIQ HEALPix pixels. No coordinate projection or pixel centres.
"""
import gzip, hashlib, io, math, tarfile
from pathlib import Path
from astropy.io import fits

EVENT = 'GW250830_102418'
ALERT = ['amplfi.multiorder.fits,0', 'bayestar.multiorder.fits,0', 'Bilby.multiorder.fits,0']
LABELS = ['IMRPhenomXPHM_SpinTaylor_Bilby', 'IMRPhenomXPNR_Bilby', 'SEOBNRv5PHM_Bilby', 'SEOBNRv5PHM_RIFT']
TAR = Path('sky.tar.gz')
CAPS = [1,2,3,4,5,6,8,11,16,24,32,64,128]
ORDER = 12
N = 12 * 4**ORDER
SCALE = 10**12

def load(buf):
    with fits.open(io.BytesIO(buf)) as h:
        ext=h[1]
        assert ext.header['ORDERING']=='NUNIQ' and ext.header['COORDSYS']=='C'
        assert ext.columns['PROBDENSITY'].unit=='sr-1'
        rows=[]
        for u,v in zip(ext.data['UNIQ'].tolist(),ext.data['PROBDENSITY'].tolist()):
            assert math.isfinite(v) and v>=0 and u>=4
            order=(u.bit_length()-3)//2
            assert 0<= order <= ORDER
            ix=u-4*4**order
            w=4**(ORDER-order)
            rows.append((ix*w,(ix+1)*w,v))
        rows.sort()
        assert rows[0][0]==0 and rows[-1][1]==N
        assert all(a[1]==b[0] for a,b in zip(rows,rows[1:]))
        assert abs(math.fsum((b-a)*v for a,b,v in rows)*(4*math.pi/N)-1)<1e-5
        return rows

def label_intervals(alert):
    counts={}
    for lo,hi,p in alert:
        counts[p]=counts.get(p,0)+hi-lo
    # Keep both boundaries of each density tie containing an area of interest.
    caps=[math.floor(x*N*math.pi/(4*180**2)) for x in CAPS]
    pdesc=sorted(counts,reverse=True)
    split={0,len(pdesc)}
    used=0
    for i,p in enumerate(pdesc):
        if any(used<=cap<used+counts[p] for cap in caps):
            split.update([i,i+1])
        used+=counts[p]
    assert used==N
    s=sorted(split)
    which={p:j for j,(a,b) in enumerate(zip(s,s[1:])) for p in pdesc[a:b]}
    return [(lo,hi,which[p]) for lo,hi,p in alert],len(s)-1

def pack(values):
    # The FITS densities are binary floats. Scale to a common denominator
    # before summation. Round only the final normalized mass per band.
    frac=[v.as_integer_ratio() for _,_,v in values]
    q=max(b for a,b in frac)
    return [(lo,hi,a*(q//b)) for (lo,hi,_),(a,b) in zip(values,frac)]

def masses(tiles,n,post):
    sums=[0]*n
    i=j=0
    while i<len(tiles) and j<len(post):
        a,b,k=tiles[i]
        c,d,z=post[j]
        w=min(b,d)-max(a,c)
        assert w>0
        sums[k]+=w*z
        if b<=d:i+=1
        if d<=b:j+=1
    assert i==len(tiles) and j==len(post)
    total=sum(sums)
    assert total==sum((d-c)*z for c,d,z in post)
    return [(2*x*SCALE+total)//(2*total) for x in sums]

def main():
    with TAR.open('rb') as f:
        assert hashlib.file_digest(f,'md5').hexdigest()=='56bc9f8997fea760cff2ad287266ae0d'
    maps={}
    with tarfile.open(TAR) as tf:
        for member in tf:
            if EVENT not in member.name or not member.isfile():continue
            label=member.name.split(EVENT+'-C00_')[1].split('_Skymap_')[0]
            assert label in LABELS and label not in maps
            maps[label]=pack(load(gzip.decompress(tf.extractfile(member).read())))
    assert set(maps)==set(LABELS)
    out=['stage units alert XPHM XPNR SEOB RIFT']
    for stage,src in zip('ABC',ALERT):
        sky=load(Path(src).read_bytes())
        tiles,n=label_intervals(sky)
        units=[0]*n
        for a,b,k in tiles:units[k]+=b-a
        assert sum(units)==N and min(units)>0
        columns=[masses(tiles,n,post) for post in [pack(sky)]+[maps[k]for k in LABELS]]
        assert all(abs(sum(c)-SCALE)<=n for c in columns)
        for row in zip(units,*columns):
            out.append(stage+' '+' '.join(str(v) for v in row))
    data=('\n'.join(out)+'\n').encode('ascii')
    Path('GW03.txt').write_bytes(data)
    print(len(out)-1,'bands',len(data),'bytes',hashlib.sha256(data).hexdigest())
if __name__=='__main__':main()
