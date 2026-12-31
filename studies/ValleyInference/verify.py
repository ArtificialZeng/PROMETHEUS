"""Fast audit of saved data. Does not run GPAW or claim experimental validation."""
from continuous import *
from population import forward,constants,matrix,quantum
from latch import branches
def load(tag):return json.loads((out/(tag+'.json')).read_text())
checks=[]
def ck(label,ok):
    assert ok,label
    print('PASS',label,flush=True);checks.append(label)
def audit():
    tags=list(out.glob('*_soc.npz'));ck('9 SCF/SOC outputs',len(tags)==9)
    for f in tags:
        a=np.load(f);data=load(f.stem[:-4])
        assert data['ne']==26 and len(a['k'])==data['n']**2
        assert np.linalg.norm(a['k'][a['ik']]-[1/3,1/3,0])<1e-6
        if 'R_soc' in f.stem:assert np.linalg.norm(data['forces'],axis=1).max()<.01
    ck('K mesh, electron count, both relaxed forces',True)
    opt=load('optics');ck('7 BSE calculations',len(opt)==7)
    for key,row in opt.items():
        a=np.load(out/(key+'.npz'))
        c=np.load(out/(key+'_dq.npz'))
        H=corrected(a,c)
        assert abs(H-H.conj().T).max()<.005
        assert abs(c['quaderr'])<2e-8
        assert abs(np.linalg.eigvalsh((H+H.conj().T)/2)[0]-row['grid']['Emin'])<1e-9
        assert np.prod(row['grid']['30']['contrast'])<0
        if 'cross_diff' in row:assert np.max(abs(H-np.load(out/'cross.npz')['H']))<1.e-8
    ck('spectra, quadrature, antisymmetric helicity, direct full rebuild',True)
    ck('negative uncorrected root retained',opt[REF]['raw']['Emin']<0 and opt[REF]['grid']['Emin']>0)
    sc=load('scatt');ck('rank update vs direct',max(abs(s['woodbury']) for s in sc.values())<1.e-10)
    ck('integral and endpoint identity',all(s['algebra']<1.e-10 and s['contour'][-1]<1.e-7 for s in sc.values()))
    for key in opt:
        R=np.load(out/('spectrum_'+key+'.npz'))['r']
        T=np.eye(2)-R
        loss=np.eye(2)-T.swapaxes(-1,-2).conj()@T-R.swapaxes(-1,-2).conj()@R
        assert np.linalg.eigvalsh(loss).min()>-1.e-9
    ck('passivity for sampled two-port spectra',True)
    c=constants()
    ck('embedding and retention',c['embedding']<5e-14 and c['K1']<22.984 and c['K2']<12.837)
    ck('dephasing null test & transverse counterexample',max(a[2] for a in quantum()[:3])<2.e-10 and quantum()[3][2]>.01)
    P=load('population')
    ck('14-bit exhaustive and particle scaling',P['exhaust'][-1]['max_rms']<.091 and P['exact']['1024']['rich']<1.e-6)
    for N in [12,32,64]:
        gen=matrix(N);assert np.max(abs(gen.sum(axis=0)))<1e-12
        p=np.arange(N+1)/N
        assert np.max(abs(p@gen-(c['u']*(1-p)-c['v']*p+c['s']*p*(1-p))))<1e-12
    ck('birth/death generator and programmed drift',True)
    tr=np.load(out/'trace.npz')
    ref=np.empty(len(tr['ideal']));p=.5
    for i,x in enumerate(tr['x'].tolist()):
        r=.76*(2*p-1);p=(1+(r+.4*x)/(1+.4*x*r))/2;ref[i]=p
    ck('million-step independent posterior reconstruction',len(ref)==1000000 and abs(np.sqrt(np.mean((ref-tr['ideal']/256.)**2))-load('stream')['ideal']['rmse'])<1e-12)
    ck('24 independent repeats',np.array(load('repeats')).shape==(24,2,4))
    for n in [32,64]:
        i=np.arange(n//2+1,n+1);b,d=branches(i/n)
        Q=n*(np.diag(b[:-1],1)+np.diag(d[1:],-1)-np.diag(b+d))
        t=np.linalg.solve(-Q,np.ones(len(Q)))
        case=load('latch')['0.0']['N'][str(n)]
        assert abs(t[case['r']-1-n//2]/case['mean']-1)<1e-9
    ck('mean hitting time independent linear system',True)
    ck('absorbing endpoint quadrature refinement',abs(load('sampled')['sigma0.01_q12']/load('sampled')['sigma0.01_q48']-1)<1e-6)
    for q,k in zip(killed(),matrices()):
        assert np.max(k[:,0]-q[:,0])<1e-11
        assert np.min(np.diff(np.flip(np.cumsum(q[:,::-1],axis=1),axis=1),axis=0))>-1.e-11
    ck('continuous absorption dominates endpoint-only absorption and kernels are ordered',True)
    js=load('joint');r=np.array(js['-0.005']['margins']).min(axis=0)
    ck('five-model monotone margin',len(js['-0.005']['tags'])==5 and np.all(np.diff(r)>=0) and r.min()>0)
    risk0=risk(r,killed(),1.e5)
    ck('killed chain million-time upper estimate',abs(risk0/js['-0.005']['bound100k']-1)<1e-8 and risk0<4.2e-6)
    c=np.load(out/'certificate.npz')
    Y,rhs,w,m,dual,A,mix=[c[j] for j in ['Y','rhs','w','m','dual','A','mix']]
    avg=A.T@mix
    ck('absorption convex mixture',mix.min()>=0 and abs(mix.sum()-1)<1.e-10 and np.max(abs(avg-c['agg']))<1.e-10)
    ck('absorption primal feasibility',np.max(Y@np.r_[np.maximum(0,w),np.maximum(0,-w)]-rhs)<1e-8 and np.sum(w[m>0]**2/m[m>0])<=.000100001)
    lb=(rhs@dual/max(1,np.max(Y.T@dual/np.tile(np.sqrt(avg),2)))/.01)**2
    ck('absorption dual bound',dual.max()<1.e-10 and lb>986400 and lb<=(A@m).max()<986530)
    ck('nominal readout primal/dual',all(abs(v['l1']-v['dual'])<1.e-4 for v in load('reader').values()))
    ts=np.arange(-180,181,5)/1000
    xz=[grid(Sheet(out/(t+'.npz')),ts,True) for t in js['-0.005']['tags']]
    X=np.vstack([v[0] for v in xz]);z=np.concatenate([v[2] for v in xz])
    for L in [67.544,100,200,1000]:
        v=js['budget'+str(L)];a=np.array(v['dual'])
        assert a.min()>=-1e-14 and abs(a.sum()-1)<1e-10
        a,b=np.split(a,2);a=b-a
        lower=z@a-L*np.max(abs(X.T@a))
        ar=np.zeros(len(ts))
        for tone,wt in zip(v['tones'],v['w']):ar[np.argmin(abs(ts-tone))]=wt
        assert abs(ar).sum()<=L+1e-7 and abs(lower-np.max(abs(X@ar-z)))<1.e-6
    ck('joint minimax dual certificates reconstructed',True)
    print(len(checks),'checks passed')
if __name__=='__main__':audit()
