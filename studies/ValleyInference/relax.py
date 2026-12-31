"""SCF relaxation at fixed a and fixed cell height, starting at reference geometry."""
from ground import *
from ase.optimize import BFGS
mat=sys.argv[1]
old=tags(mat,9,450,8,36)
tag=old+'R'
gs=GPAW('runs/'+old+'.gpw',txt='runs/'+tag+'.txt')
atoms=gs.get_atoms()
atoms.calc=gs
opt=BFGS(atoms,logfile='runs/'+tag+'.opt')
assert opt.run(fmax=.01,steps=14)
gs.write('runs/'+tag+'.gpw')
d=json.loads(Path('results/'+old+'.json').read_text())
d.update(tag=tag,h=abs(atoms.positions[1,2]-atoms.positions[2,2]),vac=atoms.positions[:,2].min(),
         pbe_energy_eV=atoms.get_potential_energy(),forces=atoms.get_forces().tolist(),iterations=gs.get_number_of_iterations())
Path('results/'+tag+'.json').write_text(json.dumps(d,indent=2))
print(d)
