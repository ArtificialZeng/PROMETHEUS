import os
for e in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[e]='1'
import numpy as np, json,glob,itertools
from pathlib import Path
out=Path('results')
def valley(k,cell):
    B=np.linalg.inv(cell).T[:2]
    both=[]
    for s in [1,-1]:
        both.append(np.min([np.linalg.norm((k[:,:2]-s/3+np.array(t))@B,axis=1) for t in itertools.product([-1,0,1],repeat=2)],axis=0))
    dk=both[1]-both[0]
    return np.sign(dk)*(abs(dk)>1.e-7)
def corrected(a,c):
    H=a['H'].copy()
    for i,M in enumerate(c['delta']):
        l=len(M);sl=slice(i*l,i*l+l)
        H[sl,sl]+=a['occ'][sl,None]*M
    return H
def evaluate(a,H):
    hk=(H+H.conj().T)/2
    E,U=np.linalg.eigh(hk)
    v=np.repeat(valley(a['k'],a['cell']),len(E)//len(a['k']))
    drive=np.stack([(a['dx']+s*1j*a['dy']).conj()/np.sqrt(2) for s in [1,-1]],axis=1)
    d=U.conj().T@drive
    weight=(abs(d)**2).sum(axis=1)
    freq=E[0]+np.arange(0,.351,.0005)
    res=dict(Emin=E[0],asym=np.max(abs(H-H.conj().T)))
    for width in [5,10,30,60,100]:
        eta=width/1000
        spec=eta/((freq[:,None]-E)**2+eta**2)@weight
        w=freq[np.argmax(spec)]
        response=U@(d/(w-E[:,None]+1j*eta))
        I=abs(response)**2
        pol=v@I/I.sum(axis=0)
        res[str(width)]=dict(peak=w,contrast=pol.tolist(),leak=np.max((1-abs(pol))/2),tied=(1-abs(v))@I[:,0]/I[:,0].sum())
    return res
def analyze():
    full={}
    for f in sorted(out.glob('*_B*.npz')):
        if f.stem.endswith('_dq'):continue
        a=np.load(f)
        cf=out/(f.stem+'_dq.npz')
        if not cf.exists():continue
        c=np.load(cf)
        if 'quaderr' not in c:continue
        H=corrected(a,c)
        r=full[f.stem]={'raw':evaluate(a,a['H']),'ipa':evaluate(a,np.diag(a['E0'])),'grid':evaluate(a,H),'quaderr':float(c['quaderr'])}
        if f.stem=='WSe2_6_360_8_28_B20_22_2_2' and (out/'cross.npz').exists():r['cross_diff']=np.max(abs(np.load(out/'cross.npz')['H']-H))
        print(f.stem, 'raw,corrected Emin',*(round(r[n]['Emin'],5) for n in ['raw','grid']),'peak',r['grid']['30']['peak'],'cross',r.get('cross_diff'),flush=True)
        for n in ['raw','grid','ipa']:
            print(n, [round(r[n][j]['leak'],6) for j in ['5','10','30','60','100']],r[n]['30']['contrast'],flush=True)
    (out/'optics.json').write_text(json.dumps(full,indent=2))
if __name__=='__main__':analyze()
