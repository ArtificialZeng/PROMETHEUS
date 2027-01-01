"""Independent linear-program checks and tests on narrower pulse intervals."""
from cone import bracket,F,quad
from probe import dump
import numpy as np
from scipy.optimize import linprog
from scipy.special import expit
import csv
rr=list(csv.DictReader(open('results/jets.csv')))
mm=np.genfromtxt('results/margin_weights.csv',skip_header=1,delimiter=',',usecols=(3,4)).reshape(len(rr),128,2)
rows=[];x=np.arange(-4,5)/4
for j,row in enumerate(rr):
    margin,w=mm[j].T
    for scale in [4,1,.25]:
        vals=-np.mean(w[:,None]*(expit(margin[:,None]+x*scale)-expit(margin[:,None])),axis=0)
        if scale==4:
            y=np.array([float(row['z'+str(i)]) for i in range(-4,5)])
            assert abs(y-vals).max()<1e-13
            vals=y
        a,b,p,*_=bracket([F(str(float(v))) for v in vals])
        h=x*x/(1+np.sqrt(1-p*x))**2
        B=np.array([x*0+1,x,h]).T
        C=np.vstack([B,-B])
        ans=linprog([0,0,0,1],np.c_[C,-np.ones(len(C))],np.r_[vals,-vals],bounds=[(None,None)]*4,
          options={"primal_feasibility_tolerance":1.e-10,"dual_feasibility_tolerance":1.e-10})
        assert ans.success and abs(ans.fun-a)<1e-8
        rows.append(dict(run=row['run'],target=row['target'],scale=scale,dist=a,lp=ans.fun,theta=p,rel=a/abs(vals).max()))
dump('windows.csv',rows)
for scale in [4,1,.25]:
    print(scale,np.quantile([r['dist'] for r in rows if r['scale']==scale],[0,.5,1]))
print('lp maxerr',max(abs(r['dist']-r['lp']) for r in rows))
rng=np.random.default_rng(1091); tests=[]
for j,p in enumerate(np.linspace(-1,1,17)):
    v=2.1*x-.2+1.3*x*x/(1+np.sqrt(1-p*x))**2
    for noise in [0.,1.e-7,1.e-4]:
        y=v+rng.uniform(-noise,noise,len(v))
        a,b,q,*_=bracket([F(str(float(r))) for r in y])
        assert a<=noise+1e-14 and b<=noise+2e-12
        tests.append(dict(trial=j,theta=p,noise=noise,residual=b))
dump('positive.csv',tests);print(len(tests),'positive controls pass')
