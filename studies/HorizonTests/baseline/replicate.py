from weak import weak, dump
import numpy as np
data=[]
for std in [1e-8,1e-6]:
    rows=[]
    for seed in range(100,132):
        a=weak(std,2,seed);b=weak(std,3,seed)
        rows.append(dict(std=std,seed=seed,R=a['Rrel'],M=a['Mrel'],r4=a['heldout'],r5=b['heldout'],wins=int(a['heldout']<b['heldout'])))
    print(std,[(q,float(np.median([x[q] for x in rows])),float(max(x[q] for x in rows))) for q in ['R','M']],sum(x['wins'] for x in rows),flush=True)
    data.extend(rows)
dump('repeats.csv',data)
