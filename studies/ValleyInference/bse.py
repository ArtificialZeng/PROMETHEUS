from ground import *
from gpaw.response.bse import BSE
def solve(tag,cut=20,ns=22,nv=2,nc=2):
    base=Path.cwd()
    name=f'{tag}_B{cut}_{ns}_{nv}_{nc}'
    workspace=base/'runs'/name;workspace.mkdir(exist_ok=True)
    os.chdir(workspace)
    gs=str(base/'runs'/(tag+'_ks.gpw'))
    kwargs=dict(ecut=cut,nbands=ns,valence_bands=nv,conduction_bands=nc,
                add_soc=True,soc_tol=.01,truncation='2D',integrate_gamma='reciprocal')
    b=BSE(gs,txt='bse.txt',mode='BSE',direction=0,**kwargs)
    print('running',name,'pbc',b.gs.atoms.pbc,flush=True)
    assert not b.gs.atoms.pbc[2]
    if "_12_" in tag or tag.endswith("R"):
        from fast import accelerate
        accelerate(b)
    M=b.get_bse_matrix(optical=True)
    H=M.H_sS*Ha
    dx=b.rhoG0_S.copy()
    t=BSE(gs,txt='dipole.txt',mode='RPA',direction=1,**kwargs)
    W=t.get_bse_matrix(optical=True)
    dy=t.rhoG0_S.copy()
    assert np.allclose(W.deps_S,M.deps_S)
    np.savez_compressed(base/'results'/(name+'.npz'),H=H,dx=dx,dy=dy,E0=M.deps_S*Ha,k=b.kd.bzk_kc,
           occ=M.df_S,nv=b.nv,nc=b.nc,cell=b.gs.atoms.cell.array)
    print(name,H.shape,np.max(abs(H-H.conj().T)),np.linalg.eigvalsh(H)[:8],flush=True)
if __name__=='__main__':solve(sys.argv[1],*map(int,sys.argv[2:]))
