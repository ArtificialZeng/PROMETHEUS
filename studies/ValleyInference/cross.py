"""Direct replacement at W level; compare full build to separately patched k-blocks."""
from ground import *
from gpaw.response.bse import BSE
from cell import average
from fast import accelerate
base=Path.cwd()
tag='WSe2_6_360_8_28'
name=tag+'_B20_22_2_2'
d=base/'runs'/'direct';d.mkdir(exist_ok=True);os.chdir(d)
b=BSE(str(base/'runs'/(tag+'_ks.gpw')),txt='cross.txt',mode='BSE',direction=0,
    ecut=20,nbands=22,valence_bands=2,conduction_bands=2,add_soc=True,soc_tol=.01,truncation='2D',integrate_gamma='reciprocal')
orig=b._wcalc.calculate_W_wGG
def changed(chi,*a,**kw):
    W=orig(chi,*a,**kw)
    if chi.optical_limit: W[0]=average(chi,W[0],6,48)[0]
    return W
b._wcalc.calculate_W_wGG=changed
accelerate(b,2)
H=b.get_bse_matrix(optical=True).H_sS*Ha
np.savez_compressed(base/'results'/'cross.npz',H=H)
