"""Copy the original plotted coordinates only. Convert page 6 of arXiv 2510.05216v2 with pdftocairo -svg -f 6 -l 6 2510.05216.pdf fig2.svg."""
import hashlib,xml.etree.ElementTree as E
from pathlib import Path as P
ps=list(E.parse('fig2.svg').iter('{http://www.w3.org/2000/svg}path'))
out=['BEGIN_DM01','PDF_SHA256 '+hashlib.sha256(P('2510.05216.pdf').read_bytes()).hexdigest(),'FIG2_FRAME '+ps[555].get('transform')]
for j,i in enumerate(range(466,475,2)):out.append('Y '+['-0.02','0','0.02','0.04','0.06'][j]+' '+ps[i].get('d').split()[2])
for k,start,bars,marks,n in [('D',426,555,594,12),('A',616,716,734,6),('C',750,879,917,12)]:
 out+=['X '+k+' '+' '.join(ps[i].get('d').split()[1]for i in range(start,start+13,2))]
 for j in range(n):
  r=ps[bars+j]
  t=r.get('d').split()
  assert r.get('stroke')=='rgb(0%, 0%, 0%)'and len(t)==6 and t[1]==t[4] and r.get('transform')==ps[555].get('transform')
  xy=ps[marks+j].get('transform').rstrip(')').split(', ')[-2:]
  out.append(' '.join([k,str(j),str(bars+j),t[1],t[2],t[5],*xy]))
out+=['END_DM01']
data='\n'.join(out)+'\n'
P('dm01_extracted.txt').write_text(data)
print(data[:369],len(data),hashlib.sha256(data.encode()).hexdigest())
