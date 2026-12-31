"""Continuous detuning and linewidth envelope by tensor Chebyshev interpolation
and Bernstein convex hull. Analytic truncation bound, no directed rounding."""
from sign import *
from scipy.special import comb
def enclosure(sh,tone=-.005,n=10,N=256):
    h=N//2
    p=np.arange(N+1)/N
    x=np.cos(np.pi*(np.arange(n)+.5)/n)
    b=(x[:,None]+1)/2
    j=np.arange(n)
    C=comb(n-1,j)*b**j*(1-b)**(n-1-j)
    L=np.linalg.inv(C)
    margin=[]
    e=2*(.008/(2*.02))**n+4*n*(.005/(2*.02))**n
    for center in [.025,.035,.045,.055]:
        D=[]
        for width in center+.005*x:
            R=sh.response(p,sh.center+tone+.008*x,width)
            D.append(diff(R))
        coef=np.einsum('ai,bj,ijk->abk',L,L,np.array(D),optimize=True)
        d=np.minimum(-coef[:,:,h+1:],coef[:,:,:h][:,:,::-1])
        margin.append(d.min(axis=(0,1)))
    # Additional numerical allowance is NOT a rigorous floating-point enclosure.
    r=np.min(margin,axis=0)-e-1e-7
    return np.minimum.accumulate(r[::-1])[::-1],float(e),np.linalg.cond(C)
def limits(r,K,m):
    ms=[50000,54000,60000,90000,100000,200000]
    return {M:risk(r,K,M,m=m) for M in ms}
def report():
    sh=Sheet(out/(REF+'.npz'))
    K=matrices()
    data={}
    for n in [9,10,12]:
        r,e,cond=enclosure(sh,n=n)
        print(n,e,cond,r[[0,51,104,127]],limits(r,K,8),flush=True)
        data[n]=dict(err=e,cond=cond,r=r.tolist(),limits=limits(r,K,8))
    data['dark']={str(d):float(risk(r,matrices(dark=d),100000)) for d in [.04,.06,.08,.10,.12,.16]}
    data['cycles']={str(m):float(risk(r,matrices(m=m),800000/m,m=m)) for m in [1,2,4,8,16,32,64]}
    print(data['dark'],data['cycles'],flush=True)
    return data
if __name__=='__main__':(out/'rectangle.json').write_text(json.dumps(report(),indent=2))
