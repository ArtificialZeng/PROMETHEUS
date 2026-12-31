from pathlib import Path
base=str(Path.home()/'.local/lib/python3.12/site-packages/pyscf/lib')
compiler="gcc"
mpi=False
scalapack=False
libraries=['xc',':libopenblas-r0-f650aae0.3.3.so']
include_dirs += [base+'/deps/include']
library_dirs += [base+'/deps/lib',base]
runtime_library_dirs+=library_dirs
extra_link_args+=['-Wl,--disable-new-dtags']
