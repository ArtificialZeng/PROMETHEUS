import csv, numpy as np
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
ink='#102F44';muted='#486275';teal='#00736D';rust='#AB4920';pale='#d5e3e7'
def new(name,h):
    global c
    c=canvas.Canvas('manuscript/'+name+'.pdf',pagesize=(470,h),invariant=True)
def line(x,y,x1,y1,col=ink,w=1):
    c.setStrokeColor(HexColor(col));c.setLineWidth(w);c.line(x,y,x1,y1)
def txt(x,y,t,sz=9,col=muted,b=False,a='l'):
    c.setFont('Helvetica-Bold' if b else 'Helvetica',sz);c.setFillColor(HexColor(col))
    {'l':c.drawString,'r':c.drawRightString,'c':c.drawCentredString}[a](x,y,t)
def dot(x,y,col,r=2):
    c.setFillColor(HexColor(col));c.circle(float(x),float(y),r,fill=1,stroke=0)
def read(fn):return list(csv.DictReader(open('results/'+fn+'.csv')))
def noise():
    new('noise',158)
    x=lambda t:84+74*(np.log10(t)+2)
    Y=[125,104,67,46,25]
    for v in [.01,.1,1,10,100,1000]:
        xx=x(v);line(xx,15,xx,138,pale,.6);txt(xx,3,str(v)+'%',8,a='c')
    for j,rows,k,name in [(0,[r for r in csv.DictReader(open('input/repeats.csv')) if float(r['std'])==1e-6],'M','Original'),
       (1,[r for r in read('noisetrials') if r['history']=='0' and float(r['std'])==1e-6],'mass','Joint fit'),
       (2,[r for r in read('noisetrials') if r['history']=='3'],'mass','Fast gain'),
       (3,[r for r in read('rescue') if r['index']=='3'],'mass','Corrected'),
       (4,read('holdout'),'mass','New panel')]:
        v=np.array([100*float(r[k]) for r in rows])
        q=x(np.quantile(v,[0,.25,.5,.75,1])); y=Y[j]; col=rust if j in [0,2] else teal
        txt(1,y-3,name,9,ink,True);line(q[0],y,q[4],y,col);line(q[1],y,q[3],y,col,7)
        line(q[2],y-5,q[2],y+5,ink,1.4)
        txt(q[-1]+6,y-3,'%.2f%%'%np.median(v),8.5,col,True)
    txt(1,146,'MASS ERROR   /   relative maximum on central 90% of the time axis',9,ink,True)
    line(0,86,463,86,pale,.5);c.save()
def distances():
    new('profile',153)
    x=lambda t:73+42*(np.log10(t)+8)
    for p in range(9):
        xx=73+42*p; line(xx,18,xx,131,pale,.6);txt(xx,4,'1e'+str(p-8) if p<8 else '1',8,a='c')
    txt(1,140,'MINIMUM UNIFORM ERROR   /   nine amplitudes',9,ink,True)
    for i,(l,col) in enumerate([('Digits',teal),('Code',rust)]):
        dot(332+69*i,143,col,2.6);txt(339+69*i,140,l,9,col,True)
    for j,(b,data,key) in enumerate([(4,read('windows'),'dist'),(1,read('windows'),'dist'),(.25,read('windows'),'dist'),(0,read('scalar'),'lb12')]):
        y=118-29*j
        txt(1,y-3,('B = '+str(b)) if b else 'Bias, B = 4',9,ink,True)
        for i,p in enumerate(['digits','lm']):
            d=[float(r[key])*(1 if b else 1e-12) for r in data if r['run'].startswith(p) and (not b or float(r['scale'])==b)]
            for k,v in enumerate(sorted(d)):dot(x(v),y+(5 if i else -5)+2*((k*3)%5-2)/2.5,rust if i else teal,1.4)
            xx=x(np.median(d));yy=y+(5 if i else -5)
            line(xx,yy-4.4,xx,yy+4.4,ink,1.2)
    c.save()
def powers():
    new('exponents',152)
    for j,name in enumerate(['RADIUS   /   R','MASS   /   m']):
        x=lambda q:33+j*240+183*q
        y=lambda t:24+147*t
        txt(0+j*240,140,name,9,ink,True)
        for t,lab in [(0,'0'),(1/3,'1/3'),(1/2,'1/2'),(2/3,'2/3')]:
            line(x(0),y(t),x(1),y(t),pale,.65)
            txt(x(0)-6,y(t)-3,lab,8,a='r')
        for q,lab in [(0,'0'),(1/3,'1/3'),(2/3,'2/3'),(1,'1')]:
            line(x(q),y(0),x(q),y(2/3),pale,.65)
            txt(x(q),11,lab,8,a='c')
        a,b,k=((.5,2/3,1/3),(0,1/3,2/3))[j]
        line(x(0),y(a),x(k),y(b),rust,2.4);line(x(k),y(b),x(1),y(b),teal,2.4)
        for q,t in [(0,a),(k,b),(1,b)]:dot(x(q),y(t),ink,2.4)
        txt(x(.5),0,'1 / p',8,muted,True,'c')
    c.save()
noise();distances();powers()
