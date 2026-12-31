from transfer import REF
from population import *
from matplotlib import use
use('Agg')
from matplotlib import pyplot as plt
import matplotlib as mpl
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#afc2c6','axes.labelcolor':'#152c40','text.color':'#152c40','xtick.color':'#31495c','ytick.color':'#31495c','axes.titleweight':'bold','axes.titlelocation':'left','axes.titlesize':10})
teal='#007e79';orange='#bd5216';ink='#18334c';blue='#4275b3'
def load(s):return json.loads((D/(s+'.json')).read_text())
def grid(ax):
    ax.set_axisbelow(True);ax.grid(axis='y',color='#deeaec',lw=.65)
def save(fig,name):
    fig.savefig('paper/'+name+'.pdf',bbox_inches='tight',pad_inches=.035,metadata={'CreationDate':None});plt.close(fig)
def duo(h=2.4):
    f,axs=plt.subplots(1,2,figsize=(7.45,h),layout='constrained')
    for ax in axs:grid(ax)
    return f,axs
r=load('reader')[REF];b=load('baseline')[REF];s=load('scatt')[REF]
f,(a,c)=duo(2.52)
spec=np.load(D/('spectrum_'+REF+'.npz'))
R=spec['r']
for j,col in zip([0,1,2,3,4],[orange,'#d59675',ink,'#76b9b1',teal]):
    a.plot(1e3*spec['axis'],(R[:,j,0,0]-R[:,j,1,1]).real,color=col,label=f'{j/4:g}',lw=1.55)
a.set(title='A    Differential field',xlabel='Probe detuning (meV)',ylabel='In-phase difference',xlim=(-160,160))
a.legend(frameon=False,title='Hole fraction',fontsize=7,title_fontsize=8,loc='upper right')
c.set(title='B    Fixed readout under drift',xlabel='Hole fraction',ylabel='Indicated fraction')
p=np.linspace(0,1,1001); k='0.059'
c.plot(p,p,ls='--',color=ink,lw=1.4,label='Identity')
c.plot(p,r['trial'][k]['single'],color=orange,lw=1.5,label='Peak')
c.plot(p,b['trial'][k],color=blue,lw=1.5,label='Best single tone')
c.plot(p,r['trial'][k]['balanced'],color=teal,lw=1.5,label='8 tones')
c.legend(frameon=False,fontsize=7.5)
save(f,'response')
x=load('stream');f,(a,c)=duo(2.42)
for key,name,col in [('ideal','Ideal feedback',ink),('balanced_sample','8 tones',teal),('single_equal','Peak',orange),('optimized_single','Best tone',blue)]:
    a.plot(25+50*np.arange(20),x[key]['blocks'],label=name,color=col,lw=1.25,marker='.' if col!=ink else None,ms=4)
a.set(title='A    One million symbols',xlabel='Symbols processed (thousands)',ylabel='Posterior RMSE',ylim=(.0335,.048))
a.legend(frameon=False,ncol=2,fontsize=7.2,loc='upper center')
r0=load('population')['exact'];ns=np.array([int(j) for j in r0])
for y,name,color in [('rms','RMS',teal),('bias','Max. bias',ink),('rich','Extrapolated bias',orange)]:
    c.loglog(ns,[rr.get(y,np.nan) for rr in r0.values()],marker='o',color=color,label=name,lw=1.5,ms=4)
c.set(title='B    Exact distribution propagation',xlabel='Number of two-state units',ylabel='Error magnitude')
c.legend(frameon=False,fontsize=7.5,loc='lower left')
save(f,'walk')
f,(a,c)=duo(2.38)
p=np.linspace(0,1,301)
for d,name,color in [(.04,'0.04',teal),(.12,'0.12',blue),(.20,'0.20',orange)]:
    m=2*p-1
    a.plot(p,((.94**2-.5-2*d)*m-.94**2/2*m**3)/2,color=color,label=name,lw=1.5)
a.axhline(0,color=ink,lw=.75);a.set(xlabel='Hole fraction',ylabel='Net drift',title='A    Regenerative drift')
a.legend(frameon=False,fontsize=7.5,title='Dark rate',title_fontsize=8,loc='upper right')
ll=load('latch')
for k,color in zip(['0.0','0.012','0.03'],[teal,blue,orange]):
    arr=ll[k]['N'];ns=np.array([int(j) for j in arr if int(j)<1024])
    c.semilogy(ns,[arr[str(j)]['mean'] for j in ns],marker='o',ms=4,color=color,label=k,lw=1.5)
c.axhline(1.e6,ls='--',color=ink,lw=.75)
c.set(xlabel='Number of two-state units',ylabel='Mean first-passage time',title='B    Exact birth–death recurrence')
c.legend(frameon=False,fontsize=7.5,title='Read bias',title_fontsize=8)
save(f,'regen')
f,(a,c)=duo(2.4)
cont=load('continuous')
for name,col in [('fine',teal),('stress',orange)]:
    res=load('sign')[name];x0=np.array(res['grid']);j=(x0>=3e4)&(x0<=1.e6)
    a.loglog(x0[j],np.maximum(np.array(res['risk'])[j],1.e-12),marker='o',ms=3.5,color=col,label='Design grid' if name=='fine' else 'Extended grid')
a.set(title='A    Sign feedback, 8 reads per unit',xlabel='Incident photons per read',ylabel='Sampled loss bound',ylim=(1.e-11,2.))
a.legend(frameon=False,fontsize=7.5,loc='lower left')
m=np.array([1,2,4,8,16,32,64])
for key,col,label in [('m_micro',ink,'Risk below 1e-6'),('m_1pct',teal,'Risk below 1%')]:
    c.plot(np.log2(m),[cont[str(j)][key]/1.e6 for j in m],color=col,label=label,marker='o',ms=4)
c.set_xticks(np.log2(m),m);c.set(title='B    Count crossings between reads',xlabel='Reads per unit time',ylabel='Million photons per unit')
c.legend(frameon=False,fontsize=7.5)
save(f,'risk')
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
f,ax=plt.subplots(figsize=(7.45,2.12))
ax.axis('off');ax.set(xlim=(0,10),ylim=(0,3.2))
def box(x,y,w,h,title,caption,color=ink,bg='#edf3f6'):
    rect=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.025,rounding_size=.1',lw=.8,ec=color,fc=bg)
    ax.add_patch(rect)
    ax.text(x+w/2,y+h*.65,title,ha='center',va='center',fontsize=9,fontweight='bold',color=color)
    ax.text(x+w/2,y+h*.28,caption,ha='center',va='center',fontsize=8,color=color)
def arrow(a,b,color=ink):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=10,lw=1.3,color=color))
box(.08,1.84,2.3,1.02,'Optical probe','Two helicities')
box(3.5,1.84,2.7,1.02,'Valley populations','N carriers, fraction p',teal,'#e7f6f2')
box(7.37,1.84,2.48,1.02,'Interference','In-phase difference')
box(7.37,.1,2.48,1.02,'Analog control','Weights or sign',orange,'#fff3eb')
box(3.5,.1,2.7,1.02,'Optical pumping','Up / down transitions',orange,'#fff3eb')
box(.08,.1,2.3,1.02,'External drive','Symbol or hold')
for p,q in [((2.38,2.35),(3.5,2.35)),((6.2,2.35),(7.37,2.35)),((2.38,.61),(3.5,.61))]:arrow(p,q)
for p,q in [((8.61,1.84),(8.61,1.12)),((7.37,.61),(6.2,.61)),((4.85,1.12),(4.85,1.84))]:arrow(p,q,orange)
save(f,'loop')
