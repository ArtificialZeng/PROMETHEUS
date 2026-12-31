from stream import *
def many():
    seed_count=24
    s=json.loads((D/'stream.json').read_text())
    ref=s['mat'];reader=json.loads((D/'reader.json').read_text())[ref]
    baseline=json.loads((D/'baseline.json').read_text())[ref]
    A=[]
    a,b,g=program()
    L=100000
    for trial in range(seed_count):
        rng=np.random.default_rng(119+trial)
        h=np.cumprod(np.where(rng.random(L)<.12,-1,1),dtype=np.int8)
        x=(h*np.where(rng.random(L)<.3,-1,1)).astype('int8')
        P=np.zeros(L);p=.5
        for i,t in enumerate(x.tolist()):
            m=.12+.76*p
            p=.7*m/(.3+.4*m) if t>0 else .3*m/(.7-.4*m)
            P[i]=p
        row=[]
        for name,sd,prof in [('multi',.01,reader['trial']['0.047']['balanced']),('single',baseline['sd_equal'],baseline['trial']['0.047'])]:
            pr=np.array(prof);y=np.zeros(L)
            C(256,L,2,8,pr.ctypes.data,sd,0.,0.,a,b,g,999+trial,x.ctypes.data,y.ctypes.data)
            row.append([np.sqrt(np.mean((y-P)**2)),np.sqrt(np.mean((y[:10000]-P[:10000])**2)),np.sqrt(np.mean((y[-10000:]-P[-10000:])**2)),
                        np.mean((np.sign(y-.5)*h+1)/2)])
        A.append(row)
    ar=np.array(A)
    print('means',ar.mean(axis=0),'sd',ar.std(axis=0,ddof=1),'paired-diff',np.diff(ar,axis=1).mean(axis=0),np.diff(ar,axis=1).std(axis=0,ddof=1))
    (D/'repeats.json').write_text(json.dumps(A,indent=2))
if __name__=='__main__':many()
