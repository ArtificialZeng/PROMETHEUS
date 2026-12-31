from ground import *
def prepare(tag,nconv=24):
    calc=GPAW('runs/'+tag+'.gpw',txt=None)
    nb=calc.get_number_of_bands()
    ks=calc.fixed_density(nbands=nb,convergence={'bands':min(nconv,nb-3),'eigenstates':1e-7},txt=f'runs/{tag}_ks.txt')
    ks.atoms.pbc=[True,True,False]  # slab flag for subsequent truncation, not for the PAW SCF
    ks.write(f'runs/{tag}_ks.gpw',mode='all')
    soc=soc_eigenstates(ks)
    bands=soc.eigenvalues()
    ne=int(ks.get_number_of_electrons())
    ik=np.argmin(np.linalg.norm(ks.get_bz_k_points()-[1/3,1/3,0],axis=1))
    Km=ks.get_bz_k_points()[ik]
    assert np.linalg.norm(Km-[1/3,1/3,0])<1e-6
    print(tag,Km,bands[ik,ne-2:ne+2],bands[:,ne].min()-bands[:,ne-1].max(),flush=True)
    np.savez_compressed('results/'+tag+'_soc.npz',k=ks.get_bz_k_points(),ne=ne,ik=ik,E=bands,S=soc.spin_projections())
if __name__=='__main__':prepare(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 24)
