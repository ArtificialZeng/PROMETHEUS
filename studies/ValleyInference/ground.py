import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[v]='1'
from ase.build import mx2
from gpaw import GPAW, PW, FermiDirac
from gpaw.spinorbit import soc_eigenstates
from ase.units import Bohr, Ha
import numpy as np,time,sys,json,hashlib,gpaw,ase
from pathlib import Path
def tags(mat,n,ec,vac,nb):return f'{mat}_{n}_{ec}_{vac}_{nb}'
def calc(mat='WSe2',n=6,ec=360,vac=8,nb=28):
    tag=tags(mat,n,ec,vac,nb)
    a,h={'WSe2':(3.282,3.34),'WS2':(3.153,3.14),'MoS2':(3.16,3.17)}[mat]
    atoms=mx2(mat,kind='2H',a=a,thickness=h,vacuum=vac)
    atoms.pbc=True
    start=time.time()
    atoms.calc=gs=GPAW(mode=PW(ec),xc='PBE',nbands=nb,kpts={'size':(n,n,1),'gamma':True},
            occupations=FermiDirac(0.03),convergence={'energy':1.e-6,'density':1.e-5,'bands':'occupied'},txt=f'runs/{tag}.txt')
    en=atoms.get_potential_energy()
    forces=atoms.get_forces()
    gs.write(f'runs/{tag}.gpw')
    res=dict(mat=mat,tag=tag,a=a,h=h,vac=vac,n=n,ecut=ec,nbands=nb,pbe_energy_eV=en,
      ne=int(gs.get_number_of_electrons()),forces=forces.tolist(),ase=ase.__version__,gpaw=gpaw.__version__,nk_ibz=len(gs.get_ibz_k_points()),iterations=gs.get_number_of_iterations())
    Path(f'results/{tag}.json').write_text(json.dumps(res,indent=2))
    print(res,time.time()-start,flush=True)
    return gs
if __name__=='__main__':calc(sys.argv[1],*map(int,sys.argv[2:]))
