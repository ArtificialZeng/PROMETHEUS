"""A robust one-tone latch using the sign only. No hidden noiseless reference.
Risk compares arbitrary time-varying linewidth and detuning on finite grid.
"""
from transfer import *
from scipy.stats import binom
from scipy.special import ndtr
def margins(sh,tone,N,stage):
    h=N//2
    p=np.arange(N+1)/N
    # design, numerical validation and out-of-domain
    if stage=='design':eta=np.linspace(.02,.06,5);det=np.linspace(-.008,.008,5)
    if stage=='fine':eta=np.linspace(.02,.06,17);det=np.linspace(-.008,.008,17)
    if stage=='stress':eta=np.linspace(.02,.09,15);det=np.linspace(-.012,.012,13)
    lo=[];loss=[]
    for x in eta:
        R=sh.response(p,sh.center+tone+det,x)
        y=diff(R)
        loss.append((R[...,0,0].real+R[...,1,1].real-(abs(R)**2).sum(axis=(2,3))).max())
        lo.append(np.minimum(-y[:,h+1:],y[:,:h][:,::-1]).min(axis=0))
    val=np.min(lo,axis=0)
    return np.minimum.accumulate(val[::-1])[::-1],max(loss)
def matrices(N=256,m=8,dark=.04):
    h=N//2
    R=[]
    for f in [.97,.03]:
        b=dark+.97*f*f+.03*(1-f)**2;d=dark+.97*(1-f)**2+.03*f*f
        phi=-np.expm1(-(b+d)/m)/(b+d)
        K=np.zeros((h+1,h+1));K[0,0]=1.
        for k in range(h+1,N+1):
            dst=np.convolve(binom.pmf(np.arange(N-k+1),N-k,b*phi),binom.pmf(np.arange(k+1),k,1-d*phi))
            K[k-h,0]=dst[:h+1].sum()
            K[k-h,1:]=dst[h+1:]
        K/=K.sum(axis=1,keepdims=True)
        R.append(K)
    return R
def risk(r,K,M,m=8,start=233,steps=10**6):
    w=np.r_[0.,ndtr(-r*np.sqrt(M))][:,None]
    T=K[0]*(1-w)+K[1]*w
    return np.linalg.matrix_power(T,m*steps)[start-len(r),0]
def calc():
    sh=Sheet(out/(REF+'.npz'))
    t=np.arange(-180,181,5)/1000
    # Selection uses p>=.7 only. Subsequent risk bound covers all k>h.
    X,A,y=grid(sh,t,True)
    ok=abs(y)>.199
    score=(-X[ok]*np.sign(y[ok,None])).min(axis=0)
    tone=t[np.argmax(score)]
    results=dict(tone=tone,score=score.max(),N=256,m=8)
    K=matrices()
    for stage in ['design','fine','stress']:
        r,loss=margins(sh,tone,256,stage)
        probes=np.array([0,1e2,3e2,1e3,2e3,3e3,4e3,5e3,6e3,8e3,1e4,2e4,3e4,5e4,1e5,2e5,3e5,5e5,1e6])
        val=np.array([risk(r,K,M) for M in probes])
        def threshold(target):
            a,b=0,10**8
            while b-a>1:
                mid=(a+b)//2
                if risk(r,K,mid)<target:b=mid
                else:a=mid
            return b
        one,micro=threshold(.01),threshold(1e-6)
        print(stage,'M1%,M1e-6',one,micro,'A',loss,'risk',list(zip(probes.tolist(),val.round(10).tolist())),flush=True)
        results[stage]=dict(margin=r.tolist(),loss=loss,grid=probes.tolist(),risk=val.tolist(),one=one,micro=micro)
    return results
if __name__=='__main__':(out/'sign.json').write_text(json.dumps(calc(),indent=2))
