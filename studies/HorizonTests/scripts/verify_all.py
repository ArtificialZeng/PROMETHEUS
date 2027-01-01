import csv,numpy as np, json
from fractions import Fraction as F
from collections import Counter
from pathlib import Path
def read(p):return list(csv.DictReader(open('results/'+p+'.csv')))
def ar(r,k):return np.array([float(x[k]) for x in r])
def check(a,b):assert np.isclose(a,b,rtol=.0001,atol=1.e-14),(a,b)
def match(d,k1,k2):assert all(int(x[k1])>0 and int(x[k1])<=int(x[k2]) for x in d)
for f in Path('data').glob('*.json'):
    y=json.loads(f.read_text())
    M=np.load(f.with_suffix('.npz'))
    check(np.mean((M['X']@M['W']).argmax(1)==M['y']),y['acc'])
    print(f.stem,y['acc'],y['nll'])
a=read('jets');b=read('distances');c=read('scalar')
assert len(a)==len(b)==len(c)==65
assert min(ar(a,'slope'))>0 and max(ar(a,'V1'))<0
assert sum(ar(a,'V2V3positive'))==2
assert all(F(q['cleared']) and F(q['J'])!=F(5,3) for q in c)
match(c,'any_in_cell_lb12','lb12');match(b,'lower_trillionths','upper_trillionths')
check(min(ar(a,'defect')),.05697834);check(min(ar(c,'defect')),.06381348)
check(min(ar(b,'lower_trillionths'))*1e-12,.00438317);check(min(ar(c,'any_in_cell_lb12'))*1e-12,.000358843)
assert len(read('positive'))==51 and len(read('windows'))==195
assert max(ar(read('root_surfaces'),'err'))<6e-7 and len(read('root_surfaces'))==36
for t,target in zip((6,8,10,12),[(0,2,63),(5,13,47),(13,52,0),(54,11,0)]):
    values=Counter(x['T'+str(t)] for x in read('online'))
    assert tuple(values[k] for k in ('all','both','none'))==target
old=list(csv.DictReader(open('input/repeats.csv')))
n=read('noisetrials');r=read('rescue');h=read('holdout')
assert (len(n),len(r),len(h))==(132,36,32)
assert all(x['ok']=='1' and x['drops']=='0' for x in n+r+h)
for sigma in (1e-8,1e-6,1e-5):
    b=[x for x in n if int(x['history'])==0 and float(x['std'])==sigma]
    prev=[x for x in old if float(x['std'])==sigma]
    if prev: assert [x['seed'] for x in b]==[x['seed'] for x in prev]
    print(sigma,np.median(ar(prev,'M')) if prev else 'NA',np.median(ar(b,'mass')),np.median(ar(b,'rad')))
check(np.median(ar(h,'mass')),.0260211);check(max(ar(h,'mass')),.05387226)
print('All checks passed.')
for kind,target in [('many',[3,2,1]),('front',[2,1,0])]:
    seq=[r for r in read('sharpness') if r['kind']==kind]
    for k,power in zip(('level','radius','mass'),target):
        a,b=ar(seq,k)[-2:]
        assert abs(np.log2(a/b)-power)<.01
print("Scaling checks passed.")
e=read('enclosed')
assert len(e)==65 and min(ar(e,'absI_over_error'))>72
assert all(F(q['probability_error'])<F(1,2**24) and F(q['distance_lower'])>F(35717,10**8) for q in e)
print('Unrounded readout checks passed.')
