"""Count every first passage within a hold. Compare the binomial endpoint-only test."""
from rectangle import *
from scipy.linalg import expm
def killed(N=256,m=8,dark=.04,start=233):
    h=N//2
    R=[]
    for f in [.97,.03]:
        b=dark+.97*f**2+.03*(1-f)**2;d=dark+.97*(1-f)**2+.03*f**2
        p=np.arange(h,N+1)
        up=(N-p)*b;dn=p*d;up[0]=dn[0]=0.
        Q=np.diag(up[:-1],1)+np.diag(dn[1:],-1)-np.diag(up+dn)
        K=expm(Q/m)
        assert K.min()>=-1e-13 and abs(K.sum(axis=1)-1).max()<1e-11
        R.append(K/K.sum(axis=1,keepdims=True))
    return R
def threshold(r,K,m,target):
    a,b=0,10**8
    while b-a>1:
        mid=(a+b)//2
        if risk(r,K,mid,m=m)<target:b=mid
        else:a=mid
    return b
def compute():
    r=np.array(json.loads((out/'rectangle.json').read_text())['12']['r'])
    y={}
    for m in [1,2,4,8,16,32,64]:
        K=killed(m=m)
        y[m]=dict(fixed=risk(r,K,800000/m,m=m),m_1pct=m*threshold(r,K,m,.01),m_micro=m*threshold(r,K,m,1.e-6),m_100k=risk(r,K,1.e5,m=m))
    print(y,flush=True)
    y['dark']={str(d):risk(r,killed(dark=d),1e5) for d in [.04,.06,.08,.10,.12,.16]}
    print(y['dark'])
    k=killed()
    y['margin']={str(d):risk(r-d,k,1e5) for d in [0,.0001,.0005,.001,.002,.003,.005,.01]}
    print(y['margin'])
    return y
if __name__=='__main__':(out/'continuous.json').write_text(json.dumps(compute(),indent=2))
