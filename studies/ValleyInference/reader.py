"""A fixed optical quadrature over discrete tones.
Use real interference signals with absolute-weight photon allocation.
"""
from scatt import *
from scipy.optimize import linprog
def data(sh,tones,etas,shifts,ps):
    out=[]
    t=(tones[None,:]+shifts[:,None]).ravel()
    for eta in etas:
        R=sh.response(ps,sh.center+t,eta)
        y=diff(R).T.reshape(len(ps),len(shifts),len(tones))
        loss=(2*(R[...,0,0].real+R[...,1,1].real)-2*(abs(R)**2).sum(axis=(2,3)))/2
        loss=loss.T.reshape(y.shape)
        out.append([y,loss])
    z=np.array(out)
    return z[:,0].reshape(-1,len(tones)),z[:,1].reshape(-1,len(tones)),np.tile(np.repeat(ps-.5,len(shifts)),len(etas))
def grid(sh,tones,train):
    if train:
        return data(sh,tones,np.linspace(.02,.06,5),np.linspace(-.008,.008,5),np.linspace(0,1,11))
    return data(sh,tones,np.linspace(.021,.059,12),np.linspace(-.0075,.0075,9),np.linspace(0,1,41))
def optimize(sh,err=.01):
    tones=np.arange(-180,181,5)/1000
    X,A,y=grid(sh,tones,True)
    c=np.ones(2*len(tones))
    B=np.hstack((X,-X))
    mat=np.vstack([B,-B]);rhs=np.r_[y,-y]+err
    opt=linprog(c,mat,rhs,method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not opt.success:raise RuntimeError(str(opt.message))
    w=opt.x[:len(tones)]-opt.x[len(tones):]
    keep=abs(w)>1e-7
    ts=tones[keep];ws=w[keep]
    w1=np.sum(abs(ws))
    dual=opt.ineqlin.marginals
    d0=rhs@dual/max(1.,(mat.T@dual).max())
    V,L,z=grid(sh,ts,False)
    pred=V@ws
    mx=np.max(abs(pred-z))
    res=dict(tones=ts.tolist(),w=ws.tolist(),shots=(w1/.01)**2,train=np.max(abs(X@w-y)),test=mx,
      loss=float(np.max(L@(abs(ws)/w1))),dual=d0,l1=w1,center=sh.center)
    # held-out absolute error of single resonant probe at reference width
    T,_,_=grid(sh,np.array([0.]),False)
    single=diff(sh.response(np.array([0.,1.]),np.array([sh.center]),.03))[0]
    res['single_test']=float(np.max(abs((T[:,0]-single[0])/(single[1]-single[0])-z)))
    res['single_shots']=float(1.e4/(single[1]-single[0])**2)
    # trial materials at constant line width and detuning
    p=np.linspace(0,1,1001)
    res['trial']={}
    for eta,det in [(.03,0.),(.047,.005),(.059,-.0075),(.09,.012)]:
        R=sh.response(p,sh.center+ts+det,eta)
        y=.5+ws@diff(R)
        s=diff(sh.response(p,np.array([sh.center+det]),eta))[0]
        res['trial'][str(eta)]=dict(det=det,balanced=y.tolist(),single=((s-single[0])/(single[1]-single[0])).tolist())
    return res
if __name__=='__main__':
    runs={}
    for stem in json.loads((out/'optics.json').read_text()):
        if '_6_' in stem and 'WSe2_6_' not in stem: continue
        sh=Sheet(out/(stem+'.npz'))
        r=optimize(sh)
        runs[stem]=r
        print(stem,len(r['w']),{k:round(v,7) for k,v in r.items() if k not in ['trial','w','tones']},flush=True)
    (out/'reader.json').write_text(json.dumps(runs,indent=2))
