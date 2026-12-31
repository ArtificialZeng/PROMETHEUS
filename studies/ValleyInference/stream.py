from population import *
from ctypes import CDLL,c_int,c_double,c_void_p
from subprocess import run
run(['g++','-Wall','-O3','-std=c++17','-fPIC','-shared','stream.cpp','-o','libstream.so'],check=True)
C=CDLL('./libstream.so').run
C.argtypes=[c_int]*4+[c_void_p]+[c_double]*6+[c_int,c_void_p,c_void_p]
C.restype=None
def sequence(L=1000000):
    rng=np.random.default_rng(81621)
    truth=np.cumprod(np.where(rng.random(L)<.12,-1,1),dtype=np.int8)
    obs=(truth*np.where(rng.random(L)<.3,-1,1)).astype('int8')
    pred=np.zeros(L)
    p=.5
    for i,t in enumerate(obs.tolist()):
        m=.12+.76*p
        p=.7*m/(.3+.4*m) if t>0 else .3*m/(.7-.4*m)
        pred[i]=p
    return truth,obs,pred
def check(label,reader):
    N=256
    truth,x,ref=sequence()
    res=dict(ideal_accuracy=np.mean((ref>.5)==(truth>0)),signal=np.std(ref),mat=label,N=N)
    profile=np.linspace(0,1,1001)
    def test(name,mode=0,pr=profile,m=1,sd=0.,dark=0.,lag=0.,gain=1.,n=N,seed=850,steps=1000000):
        pr=np.ascontiguousarray(pr,dtype=np.float64)
        a,b,g=program()
        y=np.empty(steps)
        C(n,steps,mode,m,pr.ctypes.data,sd,dark,lag,a,b,g*gain,seed,x.ctypes.data,y.ctypes.data)
        err=y-ref[:steps]
        bins=err.reshape(20,-1)
        acc=(np.sign(y-.5)*truth[:steps]+1)/2
        stats=dict(rmse=np.sqrt(np.mean(err**2)),maxerr=max(abs(err)),prob10=np.mean(abs(err)>.1),
          mean=np.mean(err),accuracy=np.mean(acc),std=np.std(y),blocks=np.sqrt(np.mean(bins*bins,axis=1)).tolist(),
          start=np.sqrt(np.mean(err[:100000]**2)),end=np.sqrt(np.mean(err[-100000:]**2)),n=n,m=m,sd=sd,dark=dark,lag=lag,steps=steps)
        res[name]=stats
        print(name,*[round(stats[k],6) for k in ['rmse','start','end','prob10','accuracy','std']],flush=True)
        return y
    y=test('ideal')
    test('linear',gain=0.)
    test('static',mode=1,pr=profile*0+.5)
    test('unpaid_T1',dark=.05)
    test('N64',n=64)
    for kind in ['balanced','single']:
        pr=reader['trial']['0.047'][kind]
        test(kind,1,pr)
        test(kind+'_sample',2,pr,8,.01)
    pr=reader['trial']['0.047']['balanced']
    b0=json.loads((D/'baseline.json').read_text())[label]
    test('optimized_single',2,b0['trial']['0.047'],8,b0['sd_equal'])
    test('single_equal',2,reader['trial']['0.047']['single'],8,.01*np.sqrt(reader['single_shots']/reader['shots']))
    test('beyond',1,reader['trial']['0.09']['balanced'])
    test('delay',2,pr,8,.01,lag=.25)
    test('photon_poor',2,pr,8,.1)
    test('hold2',2,pr,2,.01)
    test('hold32',2,pr,32,.01,steps=200000)
    np.savez_compressed(D/'trace.npz',truth=truth,x=x,ideal=np.round(y*256).astype(np.uint16))
    return res
if __name__=='__main__':
    data=json.loads((D/'reader.json').read_text())
    key='WSe2_9_450_8_36R_B20_22_2_2' if 'WSe2_9_450_8_36R_B20_22_2_2' in data else 'WS2_9_450_8_36_B20_22_2_2'
    r=check(key,data[key])
    (D/'stream.json').write_text(json.dumps(r,indent=2))
