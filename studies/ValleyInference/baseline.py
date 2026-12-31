from reader import *
def single(sh,reader):
    tones=np.arange(-180,181,5)/1000
    X,A,y=grid(sh,tones,True)
    ans=[]
    for col in X.T:
        a=np.column_stack([col,np.ones(len(y))])
        b=np.vstack([a,-a])
        r=linprog([0,0,1],np.column_stack([b,-np.ones(len(b))]),np.r_[y,-y],bounds=[(None,None),(None,None),(0,None)],method='highs')
        ans.append(r.x)
    best=np.argmin(np.array(ans)[:,2])
    t=tones[[best]]; w,offset,err=ans[best]
    V,L,z=grid(sh,t,False)
    pred=V[:,0]*w+offset
    rec=dict(tone=float(t[0]),weight=w,offset=offset,train=err,test=np.max(abs(z-pred)),shots=1e4*w*w,
        sd_equal=.01*abs(w)/reader['l1'],trial={})
    for eta,data0 in reader['trial'].items():
        p=np.linspace(0,1,1001)
        R=sh.response(p,sh.center+t+data0['det'],float(eta))
        rec['trial'][eta]=(.5+offset+w*diff(R)[0]).tolist()
    return rec
if __name__=='__main__':
    data=json.loads((out/'reader.json').read_text())
    results={}
    for name,val in data.items():
        sh=Sheet(out/(name+'.npz'))
        ref=single(sh,val)
        print(name,{k:round(v,7) for k,v in ref.items() if k!='trial'},flush=True)
        results[name]=ref
    (out/'baseline.json').write_text(json.dumps(results,indent=2))
