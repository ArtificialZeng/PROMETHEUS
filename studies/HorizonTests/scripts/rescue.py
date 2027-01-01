from noise import unseen
from physical import fit
from probe import dump
import numpy as np
if __name__=='__main__':
    rows=[]
    for idx in (3,1,2):
        Y,ref=unseen(idx)
        for seed in range(200,212):
            noise=1e-6
            info=fit(Y+noise*np.random.default_rng(seed).normal(size=Y.shape),normalize='fast',reg=2*noise,ref=ref)
            rows.append(dict(index=idx,seed=seed,**info))
        print(idx,np.quantile([r['mass'] for r in rows[-12:]],[0,.5,1]),sum(r['ok'] for r in rows[-12:]),flush=True)
        dump('rescue.csv',rows)
