"""Two-helicity input-output response. Fixed BSE kernel, holes at two K points.
Outputs absolute energy in eV for calculations, detuning for plots.
"""
from optics import *
from numpy.polynomial.legendre import leggauss
bohr=.5291772105638411
Ha=27.211386024367243
hbarc=1973.269804
class Sheet:
    def __init__(self,f,density=1.e12):
        a=np.load(f); c=np.load(out/(f.stem+'_dq.npz'))
        H=corrected(a,c)
        self.H=(H+H.T.conj())/2
        self.E,self.U=np.linalg.eigh(self.H)
        self.E0=a['E0']
        A=np.linalg.norm(np.cross(*a['cell'][:2]))
        nk=len(a['k'])
        self.ec=ec=1.70 if 'WSe2' in f.stem else 2.0
        self.area=A*nk
        self.z=density*1.e-16*nk*A
        assert 0<self.z<1
        self.pref=2*np.pi*ec/hbarc*Ha*bohr**3/self.area
        self.W=np.sqrt(self.pref/2)*np.stack([(a['dx']+s*1j*a['dy']).conj() for s in [1,-1]],axis=1)
        self.du=self.U.conj().T@self.W
        self.sub=[]
        for t in [1,-1]:
            k=np.linalg.norm(a['k']-[t/3,t/3,0],axis=1)
            assert k.min()<1e-7
            i=k.argmin()*a['nv']*a['nc']+(a['nv']-1)*a['nc']
            self.sub.extend(range(i,i+int(a['nc'])))
        self.Ur=self.U[self.sub]
        self.center=evaluate(a,H)['30']['peak']
    def empty(self,p):
        return self.z*np.repeat(np.stack([p,1-p],axis=-1),len(self.sub)//2,axis=-1)
    def sumrule(self,p):
        return (np.sum(abs(self.W)**2,axis=0)[None,:]-self.empty(p)@abs(self.W[self.sub])**2)*np.pi
    def direct(self,p,w,eta):
        F=np.ones(len(self.E))
        F[self.sub]-=self.empty(p)
        B=np.sqrt(F)[:,None]
        H=(self.H-np.diag(self.E0))*B*B.T+np.diag(self.E0)
        W=self.W*B
        return W.conj().T@np.linalg.solve(1j*H+(eta-1j*w)*np.eye(len(H))+W@W.T.conj(),W)
    def response(self,p,w,eta):
        # Congruence with inverse sqrt(F) then Woodbury in the hole subspace.
        Z=1/(eta+1j*(self.E[None,:]-w[:,None]))
        C=np.column_stack([self.du,self.Ur.T.conj()])
        M=(Z@((C.conj()[:,:,None]*C[:,None,:]).reshape(len(C),-1))).reshape(len(w),C.shape[1],C.shape[1])
        hole=self.empty(p)
        J=(eta+1j*(self.E0[self.sub][None,None,:]-w[:,None,None]))*(hole/(1-hole))[None,:,:]
        T=np.linalg.solve(np.eye(hole.shape[1])+J[:,:,:,None]*M[:,None,2:,2:],J[:,:,:,None]*M[:,None,2:,:2])
        K=M[:,None,:2,:2]-M[:,None,:2,2:]@T
        return np.linalg.solve(np.eye(2)+K,K)
def diff(a):return (a[...,0,0]-a[...,1,1]).real
def test_sheet(f,dens=1.e12,save=False):
    a=Sheet(f,dens)
    p=np.linspace(0,1,41)
    sr=a.sumrule(p);target=sr[:,0]-sr[:,1]
    area=target[-1]-target[0]
    residual=np.max(abs((target-target[0])/area-p))
    check=np.max(abs(a.response(np.array([.37]),np.array([a.center+.011]),.03)[0,0]-a.direct(.37,a.center+.011,.03)))
    d=dict(h=a.z,Eref=a.center,area=area,algebra=residual,woodbury=check)
    # Single harmonically broadened pole / signed linear quadrature, exact infinite range.
    # Hard window average and broadband finite-band homogeneous width stress.
    curves={}
    for width in [0,.10,.25,.5]:
        j={}
        for eta in [.01,.03,.06,.10]:
            for n in ([240,480] if width and eta==.03 else [480]):
                if width:
                    x,w=leggauss(n);w/=2
                else:x,w=np.zeros(1),np.ones(1)
                R=a.response(p,a.center+x*width,eta)
                y=w@diff(R)
                if n==240: low=y.copy(); continue
                slope=y[-1]-y[0]
                if eta==.03:ref=y
                rec=(y-y[0])/slope
                j[str(eta)]=dict(slope=slope,nonlinear=np.max(abs(rec-p)),recovered=(2*width*slope/area if width else None),
                   data=y.tolist(),shot_1pct=1.e4/slope**2)
                if eta==.03 and width:j[str(eta)]['quad']=np.max(abs(low-y))/abs(slope)
        for row in j.values():
            row['frozen_calibration_error']=np.max(abs((np.array(row['data'])-ref[0])/(ref[-1]-ref[0])-p))
        curves[str(width)]=j
    # matrix high-frequency limit by contour: integrate along real frequencies via upper semicircle
    # test the FULL self-consistent response, no fitted shift or finite-window calibration.
    x,wt=leggauss(48)
    theta=(x+1)*np.pi/2
    test=[]
    for R0 in [1.e3,1.e6,1.e9]:
        radius=R0*np.exp(1j*theta)
        y=a.response(p,a.center+radius,.03)
        area_c=-np.einsum('w,w,wpii->pi',wt,1j*np.pi/2*radius,y).real
        test.append(float(np.max(abs(area_c-sr))/abs(area)))
    d.update(contour=test,curves=curves)
    if save:
        grid=np.linspace(-.45,.45,601)
        r=a.response(np.array([0.,.25,.5,.75,1.]),a.center+grid,.03)
        np.savez_compressed(out/('spectrum_'+f.stem+'.npz'),axis=grid,r=r)
    print(f.stem,round(a.z,4),round(area,6),check,test[-1],flush=True)
    for k,j in curves.items():
        print(k,*[round(j['0.03'][key],7) for key in ['slope','nonlinear','shot_1pct']],round(j['0.06']['frozen_calibration_error'],4),flush=True)
    return d
if __name__=='__main__':
    runs={}
    for stem in json.loads((out/'optics.json').read_text()):
        f=out/(stem+'.npz')
        runs[stem]=test_sheet(f,save=True)
    (out/'scatt.json').write_text(json.dumps(runs,indent=2))
