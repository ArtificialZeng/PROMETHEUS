from cell import average
from ground import *
from gpaw.response.bse import BSE,ScreenedPotential
from gpaw.response.pair import KPointPairFactory
def difference(name):
    tag,pars=name.split('_B')
    cut,ns,nv,nc=map(int,pars.split('_'))
    base=Path.cwd()
    work=base/'runs'/('corr_'+name);work.mkdir(exist_ok=True)
    os.chdir(work)
    b=BSE(str(base/'runs'/(tag+'_ks.gpw')),txt='corr.txt',mode='BSE',direction=0,
          ecut=cut,nbands=ns,valence_bands=nv,conduction_bands=nc,add_soc=True,
          soc_tol=.01,truncation='2D',integrate_gamma='reciprocal')
    i0=np.argmin(np.linalg.norm(b.qd.ibzk_kc,axis=1))
    chi=b._chi0calc.calculate(b.qd.ibzk_kc[i0])
    assert chi.optical_limit
    W0=b._wcalc.calculate_W_wGG(chi)[0].copy()
    W1,L,v0=average(chi,W0,round(b.nK**.5),48)
    W2,_,_=average(chi,W0,round(b.nK**.5),24)
    err=np.max(abs(W1-W2))
    fac=KPointPairFactory(b.gs,context=b.context)
    pair=fac.pair_calculator()
    S=ScreenedPotential({i0:b._chi0calc.chi0_body_calc.pawcorr},{i0:W1},{i0:chi.qpd})
    delta=[]
    for i in range(b.nK):
        k=fac.get_k_point(0,i,b.vi,b.vf)
        m,q=b.get_density_matrix(pair,S,k,k)
        assert q==i0
        V=b.spinors_data.rho_valence_valence(i,i,m,None)
        c=fac.get_k_point(0,i,b.ci,b.cf)
        m,q=b.get_density_matrix(pair,S,c,c)
        C=b.spinors_data.rho_conduction_conduction(i,i,m,None)
        dx=-np.einsum('ijg,gt,lmt->iljm',V.conj(),W1-W0,C,optimize=True)
        delta.append(dx.reshape(nv*nc,nv*nc)*Ha/b.gs.volume)
    np.savez_compressed(base/'results'/(name+'_dq.npz'),delta=delta,quaderr=err,L=L,bare=v0,heads=[W0[0,0],W1[0,0]])
    print(name, W0[0,0],W1[0,0],delta[0][0,0]/b.nK,flush=True)
if __name__=='__main__':difference(sys.argv[1])
