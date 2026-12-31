"""Independent read noise every 1/m. Positive convolution for a killed birth/death law at sampling instants."""
from population import *
from scipy.stats import binom
from scipy.special import roots_hermitenorm

def escape(pr,N=256,m=8,sigma=.01,order=24,dark=.04,start=233,sign=1):
    # Keep states strictly above half in oriented coordinates. Absorbing state is column 0.
    h=N//2
    K=np.zeros((h+1,h+1))
    K[0,0]=1.
    x,w=roots_hermitenorm(order)
    w/=np.sqrt(2*np.pi)
    for k in range(h+1,N+1):
        p=k/N
        mid=np.interp(p if sign==1 else 1-p,np.linspace(0,1,len(pr)),pr)
        if sign<0:mid=1-mid
        f=.03+.94*np.clip(mid+x*sigma,0,1)
        up=dark+.97*f**2+.03*(1-f)**2
        dn=dark+.97*(1-f)**2+.03*f**2
        mul=-np.expm1(-(up+dn)/m)/(up+dn)
        A=binom.pmf(np.arange(N-k+1)[None,:],N-k,(up*mul)[:,None])
        B=binom.pmf(np.arange(k+1)[None,:],k,(1-dn*mul)[:,None])
        dst=w@np.array([np.convolve(a,b) for a,b in zip(A,B)])
        K[k-h,0]=dst[:h+1].sum()
        K[k-h,1:]=dst[h+1:]
    assert np.max(abs(K.sum(axis=1)-1))<1e-12
    K/=K.sum(axis=1,keepdims=True)
    # used direct absorption probability to avoid subtractive cancellation
    state=np.linalg.matrix_power(K,m*10**6)
    return float(state[start-h,0])
def report():
    s=json.loads((D/'stream.json').read_text())
    reader=json.loads((D/'reader.json').read_text())[s['mat']]
    trial=reader['trial']
    report={}
    for kind in ['balanced','single']:
        for width in ['0.03','0.047','0.059','0.09']:
            pr=trial[width][kind]
            risk=[escape(pr,sign=sign) for sign in [1,-1]]
            report[kind+width]=risk
    single=json.loads((D/'baseline.json').read_text())[s['mat']]
    for width in ['0.03','0.047','0.059','0.09']:
        report['best'+width]=escape(single['trial'][width],sigma=single['sd_equal'])
        report['single_equal'+width]=escape(trial[width]['single'],sigma=.01*np.sqrt(reader['single_shots']/reader['shots']))
    pr=trial['0.047']['balanced']
    for sigma in [0,.01,.04,.1]:
        for order in [12,24,48]:
            report['sigma'+str(sigma)+'_q'+str(order)]=escape(pr,sigma=sigma,order=order)
    for d in [.04,.06,.08,.10,.12]:
        report['dark'+str(d)]=escape(pr,dark=d)
    for m in [1,2,4,8,16,32]:
        report['sample'+str(m)]=escape(pr,m=m)
    print(report)
    return report
if __name__=='__main__':(D/'sampled.json').write_text(json.dumps(report(),indent=2))
