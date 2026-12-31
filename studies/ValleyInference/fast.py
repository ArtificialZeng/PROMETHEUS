# Reuse identical K-point orbitals, distribute direct-kernel row blocks on local CPUs.
import os, functools,numpy as np
from gpaw.response.bse import BSE
def accelerate(b,jobs=4):
    # ASE ULM readers share a file offset after fork. Materialize before reading in parallel.
    for states in b.gs.kpt_qs:
        for st in states:
            if not st.psit.in_memory:st.psit.read_from_file()
            assert isinstance(st.psit_nG,np.ndarray)
    orig=b.add_direct_kernel
    def split(factory,pair,W,progress,H):
        factory.get_k_point=functools.lru_cache(maxsize=192)(factory.get_k_point)
        old=b.myKrange
        def work(start,stop):
            b.myKrange=list(old)[start:stop]
            block=H[start:stop].copy()
            orig(factory,pair,W,lambda *a,**kw:None,block)
            np.save(f'block-{start}.npy',block)
        procs={}
        for idx in np.array_split(np.arange(len(old)),jobs):
            a=int(idx[0]);c=int(idx[-1]+1)
            pid=os.fork()
            if not pid:
                try:work(a,c)
                except BaseException:
                    import traceback
                    traceback.print_exc()
                    os._exit(1)
                os._exit(0)
            procs[pid]=(a,c)
        for pid,(a,c) in procs.items():
            assert os.waitpid(pid,0)[1]==0
            H[a:c]=np.load(f'block-{a}.npy')
            os.remove(f'block-{a}.npy')
    b.add_direct_kernel=split
