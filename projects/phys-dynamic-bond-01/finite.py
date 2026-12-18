"""Small-volume checks for the time ordering and parity constraints in the paper."""
from check import *
from math import comb

def reflection_words():
    # At zero internal generator take the dimer reflection (sigma = +1).
    # Mix single crossing events with paired events having interlaced times.
    # Products are in a full fermionic CAR representation. A right factor in
    # the comparison below is the anti-linear reflection of its left list.
    _,_,G=data()
    c=[destroy(2,i) for i in range(2)]
    small=[z for d in c for z in (d+d.T,1j*(d.T-d))]
    def time_trace(letters,ops):
        perm=sorted(range(len(letters)),key=lambda j:-letters[j][0])
        sign=(-1)**sum(x>y for l,x in enumerate(perm) for y in perm[l+1:])
        u=np.eye(len(ops[0]))
        for j in perm:u=u@ops[letters[j][1]]
        return sign*np.trace(u)/len(u)
    rng=np.random.default_rng(4321)
    count=nonzero=0
    for ns in range(7):
        for npair in range(5):
            for trial in range(56):
                full=[];left=[]
                labels=list(rng.integers(4,size=ns+2*npair))
                if trial%2==0 and ns%2==0:
                    labels=labels[::2]*2
                    rng.shuffle(labels)
                for _ in range(ns):
                    t=rng.random(); a=labels.pop()
                    left.append((t,a));full.extend([(t,a),(t,a+4)])
                for _ in range(npair):
                    t,u=rng.random(2); a=labels.pop();b=labels.pop()
                    left.extend([(t,a),(u,b)])
                    full.extend([(t,a),(u,b),(t,a+4),(u,b+4)])
                direct=1j**ns*time_trace(full,G[0]+G[1])
                expected=abs(1j**npair*time_trace(left,small))**2
                assert abs(direct-expected)<1e-12
                count+=1;nonzero+=expected>0
    print('ordered mirror words',count,'nonzero',nonzero)

def constrained(beta,om,t,cut):
    # Three-site open chain with noncommuting adjacent hoppings, two
    # oscillators and grand-canonical trace. Split by both spin numbers.
    C=[destroy(6,k) for k in range(6)]
    links=[sum(C[2*i+s].T@C[2*i+s+2] for s in range(2)) for i in (0,1)]
    links=[a+a.T for a in links]
    assert np.linalg.norm(comm(*links))>0
    n=cut+1
    b=np.diag(np.sqrt(np.arange(1,n)),1)
    B=[np.kron(b,np.eye(n)),np.kron(np.eye(n),b)]
    Nb=sum(z.T@z for z in B)
    result=np.zeros(3)
    for up,down in product(range(4),repeat=2):
        ids=[i for i in range(64) if (i&21).bit_count()==up and (i&42).bit_count()==down]
        assert len(ids)==comb(3,up)*comb(3,down)
        h=[a[np.ix_(ids,ids)] for a in links]
        if om is None:
            H=-.25*sum(a@a for a in h)
        else:
            H=om*np.kron(np.eye(len(ids)),Nb)-sum(np.kron(a,t*np.eye(n*n)+sqrt(om)/2*(z+z.T))
                                                    for a,z in zip(h,B))
        val,U=np.linalg.eigh(H)
        diag=(U*U)@np.exp(-beta*val)
        diag=diag.reshape(len(ids),-1).sum(axis=1)
        for f,j in zip(diag,ids):
            sig=[((j>>(2*i))&3).bit_count()%2 for i in range(3)]
            result[sum(x!=y for x,y in zip(sig,sig[1:]))]+=f
    if om is not None:
        # Divide by the actual two-oscillator free partition at this cutoff.
        result/=np.exp(-beta*om*np.diag(Nb)).sum()
    return result

def chain():
    beta=3.
    target=constrained(beta,None,0.,0)
    print('restricted traces by number of disagreeing links (0,1,2)')
    print('instantaneous',target)
    errs=[]
    for om in (16,64,256,1024):
        t=1/sqrt(om)
        y=constrained(beta,om,t,4); z=constrained(beta,om,t,6)
        err=np.max(abs(z/target-1))
        print('Omega %4d   t %.5f'%(om,t),z,'max relative difference %.5g   cutoff difference %.5g'%(err,np.max(abs(y/z-1))))
        errs.append(err)
    assert errs[-1]<errs[0]/20 and errs[-1]<.1
    assert np.max(abs(y/z-1))<1.e-5

if __name__=='__main__':
    reflection_words()
    chain()
