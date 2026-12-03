from style import *
# ---- Overview
fig,ax=plt.subplots(figsize=(W,2.0)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
cols=[('PPG-DaLiA\nanalysis','Which calibration\nwindows help?','blue'),('WESAD and\nBeliefPPG\nevaluation','Does the heart-rate\ngap matter?','green'),('Label-free\nprocedure','Can unlabeled signal\nprevent harm?','orange')]
bw=0.28; gp=0.06
for k,(t,q,c) in enumerate(cols):
    x=0.02+k*(bw+gp)
    box(ax,x,0.55,bw,0.38,t,c,fs=9.5)
    box(ax,x,0.06,bw,0.34,q,c,fs=9.5)
    arrow(ax,x+bw/2,0.55,x+bw/2,0.40)
    if k<2: arrow(ax,x+bw,0.74,x+bw+gp,0.74)
save(fig,'FigOverview')
# ---- Architecture
fig,ax=plt.subplots(figsize=(W,2.3)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
names=['Input','Stem','Res 1','Res 2','Res 3','Res 4','Pool','Dense','Output']
cs=['grey','blue','blue','blue','blue','blue','grey','purple','purple']
bw=0.097; gap=0.0145
xs=[0.005+i*(bw+gap) for i in range(9)]
for x,n,c in zip(xs,names,cs): box(ax,x,0.62,bw,0.22,n,c,fs=9)
for i in range(8): arrow(ax,xs[i]+bw,0.73,xs[i+1],0.73)
def brace(x0,x1,y,txt,col,dy=-0.10):
    ax.plot([x0,x1],[y,y],color=col,lw=2.2,solid_capstyle='butt'); ax.text((x0+x1)/2,y+dy,txt,ha='center',va='top',fontsize=9)
brace(xs[0],xs[8]+bw,0.50,'FULL: all weights',GREY)
brace(xs[1],xs[5]+bw,0.28,'AFP: batch-normalization scale and shift',DIST)
brace(xs[7],xs[8]+bw,0.28,'HEAD',PURP)
ax.plot([xs[8]+bw*0.7]*2,[0.28,0.34],color=DIST,lw=1.2)
save(fig,'Fig2')
# ---- Procedure
fig,ax=plt.subplots(figsize=(W,3.2)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
y0=0.84; h=0.12
ax.add_patch(Rectangle((0.01,y0),0.40,h,fc=F['blue'][0],ec=F['blue'][1],lw=0.9)); ax.text(0.21,y0+h/2,'Calibration region',ha='center',va='center')
ax.add_patch(Rectangle((0.41,y0),0.012,h,fc='#bbbbbb',ec='#555555',lw=0.7))
ax.add_patch(Rectangle((0.422,y0),0.20,h,fc=F['orange'][0],ec=F['orange'][1],lw=0.9)); ax.text(0.522,y0+h/2,'Usage proxy U',ha='center',va='center')
ax.add_patch(Rectangle((0.622,y0),0.368,h,fc=F['green'][0],ec=F['green'][1],lw=0.9)); ax.text(0.806,y0+h/2,'Scoring region Z',ha='center',va='center')
by=0.44; bh=0.26
X=[(0.01,0.22),(0.27,0.23),(0.55,0.20),(0.80,0.19)]
box(ax,X[0][0],by,X[0][1],bh,'Predict HR with\nthe base model','grey')
box(ax,X[1][0],by,X[1][1],bh,'Match ten blocks\nto predicted HR\non U','blue')
box(ax,X[2][0],by,X[2][1],bh,'Estimate the\ngap without\nlabels','purple')
box(ax,X[3][0],by,X[3][1],bh,'Gap at most\n5 bpm?','orange',bold=True)
for i in range(3): arrow(ax,X[i][0]+X[i][1],by+bh/2,X[i+1][0],by+bh/2)
box(ax,0.55,0.03,0.20,0.20,'Personalize','green'); box(ax,0.80,0.03,0.19,0.20,'Keep the\nbase model','red')
def ln(xs,ys): ax.plot(xs,ys,color='black',lw=1.0,solid_capstyle='butt')
ln([0.84,0.84],[by,0.33]); ln([0.84,0.65],[0.33,0.33]); arrow(ax,0.65,0.33,0.65,0.23)
arrow(ax,0.93,by,0.93,0.23)
ax.text(0.745,0.355,'yes',ha='center',va='bottom'); ax.text(0.945,0.33,'no',va='center')
save(fig,'FigProcedure')
