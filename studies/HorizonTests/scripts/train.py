"""Fit real models. Inputs for the later experiments are saved separately."""
from pathlib import Path
import sysconfig, hashlib, json, sys
import numpy as np
from scipy.special import softmax,logsumexp
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_digits
import sklearn
D=Path("data");D.mkdir(exist_ok=True)
def sha(b):return hashlib.sha256(b).hexdigest()
def save(name,h,y,w,targets,meta):
    # last column is a constant multiplying the bias
    X=np.column_stack([h,np.ones(len(h))]);a=X@w
    nll=np.mean(logsumexp(a,axis=1)-a[np.arange(len(y)),y])
    meta.update(acc=float(np.mean(a.argmax(1)==y)),nll=float(nll),N=len(y),targets=targets)
    print(name,meta['acc'],meta['nll'],flush=True)
    np.savez_compressed(D/(name+".npz"),X=X,W=w,y=y,targets=targets)
    (D/(name+".json")).write_text(json.dumps(meta,indent=2)+'\n')
def digits(seed):
    X,y=load_digits(return_X_y=True); X=X/16.
    a,b=train_test_split(np.arange(len(X)),test_size=.30,random_state=seed,stratify=y)
    m=MLPClassifier((64,),activation='tanh',solver='lbfgs',alpha=.3,max_iter=800,random_state=seed,tol=1.e-6)
    m.fit(X[a],y[a])
    w=np.vstack((m.coefs_[-1],m.intercepts_[-1]))
    h=np.tanh(X[b]@m.coefs_[0]+m.intercepts_[0])
    assert np.max(abs(softmax(h@w[:-1]+w[-1],axis=1)-m.predict_proba(X[b])))<1e-12
    np.savez_compressed(D/("digits%d_base.npz"%seed),W0=m.coefs_[0],b0=m.intercepts_[0],test=b)
    save("digits%d"%seed,h,y[b],w,list(range(10)),dict(seed=seed,sklearn=sklearn.__version__,train=len(a),steps=int(m.n_iter_),dataset='UCI Optical Recognition subset, locally resplit'))
def language(seed,steps=2200):
    # Last-position causal attention block, predicting a character after 16 input characters.
    root=Path(sysconfig.get_path('stdlib'))
    train='textwrap calendar difflib statistics fractions heapq functools collections/__init__ dataclasses decimal enum copy bisect argparse pathlib string ast tokenize inspect typing'.split()
    test='pprint itertools_dummy graphlib reprlib contextlib numbers operator'.replace(' itertools_dummy','').split()
    hashes={}; literal=bytes([9,10]+list(range(32,127)))
    lut=np.full(256,len(literal),int);lut[list(literal)]=np.arange(len(literal))
    def corpus(names):
        blocks=[]
        for name in names:
            b=(root/(name+".py")).read_bytes()
            hashes[name]=sha(b);blocks.append(b)
        return lut[np.frombuffer(b"\n".join(blocks),np.uint8)]
    A=corpus(train);B=corpus(test);K=len(literal)+1;L=16;d=32
    rng=np.random.default_rng(seed)
    def rand(*shape):return rng.standard_normal(shape)*.15
    P=dict(emb=rand(K,d),pos=rand(L,d),q=rand(d,d),k=rand(d,d),v=rand(d,d),wd=rand(2*d,64),bd=np.zeros(64),wo=rand(64,K),bo=np.zeros(K))
    def batch(x,y,train=True):
        n=len(x)
        e=P['emb'][x]+P['pos']
        q=e[:,-1]@P['q'];k=e@P['k'];v=e@P['v']
        a=softmax((k*q[:,None,:]).sum(-1)/np.sqrt(d),axis=1)
        c=np.column_stack([e[:,-1],(a[:,:,None]*v).sum(1)])
        h=np.tanh(c@P['wd']+P['bd'])
        if not train:return h
        g=softmax(h@P['wo']+P['bo'],axis=1)
        g[np.arange(n),y]-=1;g/=n
        G={'wo':h.T@g,'bo':g.sum(0)}
        r=(g@P['wo'].T)*(1-h**2)
        G.update(wd=c.T@r,bd=r.sum(0))
        dh=r@P['wd'].T
        dv=dh[:,None,d:]*a[:,:,None]
        da=(dh[:,None,d:]*v).sum(-1)
        de=a*(da-(da*a).sum(1,keepdims=True))/np.sqrt(d)
        dk=de[:,:,None]*q[:,None,:];dq=(de[:,:,None]*k).sum(1)
        G.update(k=e.reshape(-1,d).T@dk.reshape(-1,d),v=e.reshape(-1,d).T@dv.reshape(-1,d),q=e[:,-1].T@dq)
        dd=dk@P['k'].T+dv@P['v'].T
        dd[:,-1]+=dq@P['q'].T+dh[:,:d]
        G.update(pos=dd.sum(0),emb=np.zeros_like(P['emb']))
        np.add.at(G['emb'],x,dd)
        return G
    m={k:0 for k in P};v={k:0 for k in P}
    for i in range(1,steps+1):
        ix=rng.integers(L,len(A),size=96);g=batch(A[ix[:,None]-np.arange(L,0,-1)],A[ix])
        for key in P:
            m[key]=.9*m[key]+.1*g[key];v[key]=.999*v[key]+.001*g[key]**2
            P[key]-=.004*m[key]/(1-.9**i)/(np.sqrt(v[key]/(1-.999**i))+1e-8)
    np.savez_compressed(D/("lm%d_base.npz"%seed),**P)
    # Do not distribute the original text. Keep features, labels and derived diagnostics.
    ix=np.random.default_rng(937).choice(np.arange(L,len(B)),4096,replace=False)
    h=np.vstack([batch(B[j[:,None]-np.arange(L,0,-1)],None,False) for j in np.array_split(ix,16)])
    w=np.vstack([P['wo'],P['bo']])
    counts=np.bincount(A,minlength=K)+1
    unigram=float(-np.mean(np.log(counts[B[ix]]/counts.sum())))
    save("lm%d"%seed,h,B[ix],w,[literal.index(ch) for ch in b" e\n_a"],dict(python=sys.version,seed=seed,sources=hashes,train_files=train,test_files=test,steps=steps,context=L,train_bytes=len(A),test_bytes=len(B),unigram_nll=unigram,n_params=sum(s.size for s in P.values())))
if __name__=='__main__':
    for seed in (11,23,37,53,71): digits(seed)
    for seed in (11,23,37):language(seed)
