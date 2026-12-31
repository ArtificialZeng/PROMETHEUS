"""Autonomous embedding, exact finite N laws, adversarial words, quantum check."""
import os
for n in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[n]='1'
from pathlib import Path
import numpy as np,json
from scipy.linalg import expm,logm
from scipy.optimize import brentq
D=Path('results')
A=np.diag([.7,.3])@np.array([[.88,.12],[.12,.88]])
G=logm(A)
u,v,s=G[0,1],G[1,0],G[:,0].sum()-G[:,1].sum()
def program(e=.03,d=.03):
    g=s/(1-2*e)
    return u-(1-d)*g*e,v-d*g*(1-e),g
def forward(p,x=1):
    y=.12+.76*p
    return np.where(x>0,.7*y/(.3+.4*y),.3*y/(.7-.4*y))
def constants():
    c=2*np.sqrt(u*v)
    h=s-u-v
    H=(u+s-v+np.sqrt((u+s-v)**2+4*u*v))/(2*u)
    B=(1+H)**2/4
    t=np.log(B)/(h+c)
    I,J=[np.expm1(j*h*t)/(j*h)+np.exp(j*h*t)/(j*c) for j in [1,2]]
    Q=u+s/4
    th={str(f):brentq(lambda e:program(e,e)[1]-f,0,.49) for f in [0,.01,.02,.05]}
    abg=program()
    lam=np.linspace(0,1,1001)
    alg=expm(np.array([[s-v,u],[v,-u]]))
    z=alg@np.array([lam,1-lam])
    diff=np.max(abs(z[0]/z.sum(axis=0)-forward(lam)))
    return dict(u=u,v=v,s=s,H=H,c=c,h=h,B=B,I1=I,I2=J,Q=Q,K1=Q*(H-1)*I,K2=Q*J,Lmax=np.exp(h*t),
                threshold=th,prog=abg,back=(abg[1]-.01)/abg[2],embedding=diff)
def rates(p,e=.03,d=.03,x=1,drift=0.):
    t=p if x==1 else 1-p
    a,b,g=program(e,d)
    f=e+(1-2*e)*t
    up=(1-t)*(a+(1-d)*g*f+drift)
    dn=t*(b+d*g*f+drift)
    return (up,dn) if x==1 else (dn,up)
def matrix(N,x=1,**kwargs):
    p=np.arange(N+1)/N
    up,dn=rates(p,x=x,**kwargs)
    return N*(np.diag(up[:-1],-1)+np.diag(dn[1:],1)-np.diag(up+dn))
def ensemble(N,X,d=.03):
    K=expm(matrix(N,d=d))
    assert K.min()>-1e-10 and np.max(abs(K.sum(axis=0)-1))<1e-10
    p=np.arange(N+1)/N
    mu=np.eye(N+1)[N//2].copy()
    ref=.5
    m=[]
    for x in X:
        mu=(K@mu) if x>0 else (K@mu[::-1])[::-1]
        ref=float(forward(ref,x))
        m.append([ref,p@mu,((p-ref)**2)@mu,(np.abs(p-ref)>.1)@mu])
    return np.array(m)
def exact():
    rng=np.random.default_rng(421)
    seq=np.r_[np.ones(256),np.tile([1,-1],128),np.tile([-1,-1,1,1],64),rng.choice([-1,1],4096)]
    stats={}
    prev=None
    for N in [16,32,64,128,256,512,1024]:
        z=ensemble(N,seq)
        bias=z[:,1]-z[:,0]
        vals=dict(bias=np.max(abs(bias)),rms_max=np.sqrt(np.max(z[:,2])),
                  rms=np.sqrt(z[:,2].mean()),max_tail=z[:,3].max(),mix_rms=np.sqrt(z[768:,2].mean()),
                  mix_signal=np.std(z[768:,1]),mix_target=np.std(z[768:,0]))
        if prev is not None: vals['rich']=np.max(abs(2*bias-prev))
        stats[N]=vals
        print(N,vals,flush=True)
        prev=bias
    return stats
def exhaust(N=64,steps=14):
    P=expm(matrix(N))
    p=np.arange(N+1)/N
    mu=np.eye(N+1)[:,N//2,None]
    r=np.array([.5])
    worst=[]
    for j in range(steps):
        mu=np.column_stack([(P@mu[::-1])[::-1],P@mu])
        r=np.r_[forward(r,-1),forward(r,1)]
        err=(p[:,None]-r)
        sq=np.sum(mu*err**2,axis=0)
        i=int(np.argmax(sq))
        worst.append(dict(t=j+1,max_rms=np.sqrt(sq[i]),max_abs_bias=np.max(abs(p@mu-r)),witness=format(i,'0%db'%(j+1))[::-1]))
    return worst
def quantum(N=3):
    # Lindblad channels with sources j and targets i, including the j=i case.
    # Column-major vectorization, arbitrary entangled pure initial vector.
    I=np.eye(2**N)
    Z=np.diag([-1.,1.])
    def loc(op,i):
        out=np.array([[1.]])
        for j in range(N):out=np.kron(out,op if j==i else np.eye(2))
        return out
    def dis(J):
        A=J.conj().T@J
        return np.kron(J.conj(),J)-.5*(np.kron(I,A)+np.kron(A.T,I))
    def ham(H):return -1j*(np.kron(I,H)-np.kron(H.T,I))
    H=sum((i+.2)*loc(Z,i) for i in range(N))+2.17*loc(Z,0)@loc(Z,2)
    X=loc(np.array([[0.,1.],[1.,0.]]),1)
    deph=dis(sum(loc(Z,i)*(i+.1) for i in range(N)))+sum(dis(loc(Z,i)) for i in range(N))
    rng=np.random.default_rng(91)
    psi=rng.normal(size=len(I))+1j*rng.normal(size=len(I))
    rho=np.outer(psi,psi.conj())/(psi.conj()@psi)
    R=np.eye(N+1)[[i.bit_count() for i in range(len(I))]].T
    e=d=.03
    a,b,g=program()
    seq=[1,-1,1,1,-1,-1]*8
    ret=[]
    for noise,transverse in [(0.,0.),(1.,0.),(100.,0.),(0.,.15),(1.,.15),(100.,.15)]:
        P={}
        for x in [1,-1]:
            L=ham(H+transverse*X)+noise*deph
            rise=np.array([[0.,0.],[1.,0.]])
            if x==-1:rise=rise.T
            for i in range(N):
                for flip,c,r in [(rise,a,1-d),(rise.T,b,d)]:
                    F=loc(flip,i)
                    L+=c*dis(F)
                    for j in range(N):
                        for Pi,weight in [(rise@rise.T,1-e),(rise.T@rise,e)]:
                            L+=(g*r*weight/N)*dis(F@loc(Pi,j))
            P[x]=expm(L),expm(matrix(N,x))
        w=rho.ravel(order='F');mu=R@rho.diagonal().real
        err=[]
        for x in seq:
            w=P[x][0]@w;mu=P[x][1]@mu
            err.append(np.max(abs(R@w.reshape(I.shape,order='F').diagonal()-mu)))
        ret.append([noise,transverse,max(err)])
    return ret
if __name__=='__main__':
    c=constants();q=quantum()
    print(c,q,flush=True)
    r=dict(constants=c,quantum=q,exhaust=exhaust(),exact=exact())
    (D/'population.json').write_text(json.dumps(r,indent=2))
