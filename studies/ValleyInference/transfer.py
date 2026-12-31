from reader import *
REF='WSe2_9_450_8_36R_B20_22_2_2'
def transfer():
    r=json.loads((out/'reader.json').read_text())[REF]
    t,w=np.array(r['tones']),np.array(r['w'])
    runs={}
    for key in json.loads((out/'optics.json').read_text()):
        if 'WSe2' not in key:continue
        for density in ([.9,.99,1.,1.01,1.1] if key==REF else [1.]):
            sh=Sheet(out/(key+'.npz'),1e12*density)
            V,A,z=grid(sh,t,False)
            pred=V@w
            err=float(np.max(abs(pred-z)))
            end=diff(sh.response(np.array([0.,1.]),sh.center+t,.03)).T@w
            rec=(pred-end[0])/(end[1]-end[0])-.5
            val=dict(locked=err,renorm=np.max(abs(rec-z)),loss_max=np.max(A@(abs(w)/sum(abs(w)))))
            print(key,density,val,flush=True)
            runs[key+'_'+str(density)]=val
    (out/'shift.json').write_text(json.dumps(runs,indent=2))
if __name__=='__main__':transfer()
