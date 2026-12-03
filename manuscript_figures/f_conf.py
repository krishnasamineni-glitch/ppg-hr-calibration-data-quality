from style import *
from load import *
import matplotlib.ticker
# ---- Fig 9 control arms (stacked)
ORD=['contiguous_early','contiguous_matchedN','contiguous_maxdiv','contiguous_late','distributed','distributed_early600','distributed_late600','distributed_matchedN']
NAME={'contiguous_early':'Contiguous early','contiguous_late':'Contiguous late','contiguous_maxdiv':'Contiguous diverse','contiguous_matchedN':'Contiguous short','distributed':'Distributed','distributed_early600':'Distributed early','distributed_late600':'Distributed late','distributed_matchedN':'Distributed long'}
mae={s:arms(s)[0].mean() for s in SEEDS}; base=[arms(s)[1].mean() for s in SEEDS]
M=pd.Series({a:np.mean([mae[s][a] for s in SEEDS]) for a in ORD})
props=CA['seed42'][CA['seed42'].method=='AFP'].copy(); props['gap']=props.hr_mean-props.subject.map(TESTHR)
gap=props.groupby('arm').gap.mean(); bias_m=pd.concat([bias(s) for s in SEEDS]).groupby(level=0).mean().mean()
fig,(ax,bx)=plt.subplots(2,1,figsize=(W,6.2),gridspec_kw={'height_ratios':[1,1.15],'hspace':0.32})
y=np.arange(len(ORD))[::-1]; bmean=np.mean(base)
ax.axvspan(min(base),max(base),color='#d9d9d9',lw=0,zorder=0); ax.axvline(bmean,color=GREY,ls='--',lw=0.9)
ax.text(bmean+0.07,len(ORD)-0.35,'BASE',color='black',va='bottom',ha='left')
for yi,a in zip(y,ORD):
    c=CONT if a.startswith('contiguous') else DIST; mk='s' if a.startswith('contiguous') else 'o'
    ax.plot([mae[s][a] for s in SEEDS],[yi]*3,mk,mfc='white',mec=c,mew=0.8,ms=4.2,zorder=3); ax.plot(M[a],yi,mk,mfc=c,mec=c,ms=6.5,zorder=4)
    ax.text(M[a],yi+0.3,f'{M[a]:.2f}',ha='center',va='bottom',fontsize=8.5)
ax.set_yticks(y); ax.set_yticklabels([NAME[a] for a in ORD]); ax.set_ylim(-0.6,len(ORD)+0.2); ax.set_xlim(3.4,7.9); ax.set_xlabel('MAE of AFP at 300 s (bpm)')
ax.spines[['top','right']].set_visible(False); ax.tick_params(axis='y',length=0); plet(ax,'a',-0.0) if False else ax.text(-0.5,1.02,'a',transform=ax.transAxes,fontsize=11,fontweight='bold')
bx.axhline(0,color='#bdbdbd',lw=0.6); bx.axvline(0,color='#bdbdbd',lw=0.6)
# manual label placement avoiding overlap
pos={'contiguous_early':(-12,-6.9,'left'),'contiguous_matchedN':(-5,-5.7,'left'),'distributed_early600':(-30,-4.0,'left'),'contiguous_maxdiv':(-14,-3.4,'left'),
     'contiguous_late':(22,-2.6,'right'),'distributed':(10,1.7,'left'),'distributed_late600':(4,-1.9,'right'),'distributed_matchedN':(-8,1.7,'left')}
for a in ORD:
    c=CONT if a.startswith('contiguous') else DIST; mk='s' if a.startswith('contiguous') else 'o'
    bx.plot(gap[a],bias_m[a],mk,mfc=c,mec=c,ms=6.5,zorder=3)
    tx,ty,h_=pos[a]
    bx.annotate(NAME[a],(gap[a],bias_m[a]),xytext=(tx,ty),textcoords='data',ha=h_,va='center',arrowprops=dict(arrowstyle='-',lw=0.5,color='#8a8a8a',shrinkA=1,shrinkB=3))
bx.set_xlim(-34,26); bx.set_ylim(-7.8,2.8); bx.set_xlabel('HR gap, calibration minus test (bpm)'); bx.set_ylabel('Mean signed error (bpm)')
bx.spines[['top','right']].set_visible(False); bx.text(-0.14,1.02,'b',transform=bx.transAxes,fontsize=11,fontweight='bold')
h=[Line2D([],[],marker='s',ls='',mfc=CONT,mec=CONT,ms=6,label='Contiguous'),Line2D([],[],marker='o',ls='',mfc=DIST,mec=DIST,ms=6,label='Distributed'),Line2D([],[],marker='o',ls='',mfc='white',mec='black',ms=4.5,label='Single seed'),Line2D([],[],marker='o',ls='',mfc='black',mec='black',ms=6,label='Mean')]
fig.legend(handles=h,loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(0.5,-0.01),handletextpad=0.2,columnspacing=1.2)
fig.subplots_adjust(left=0.27,right=0.98,top=0.97,bottom=0.12); save(fig,'Fig9')
# ---- WESAD / BeliefPPG
fig,(ax,bx)=plt.subplots(2,1,figsize=(W,5.6),gridspec_kw={'height_ratios':[1,1.15],'hspace':0.4})
rows=[('Compact, PPG-DaLiA',0.085,0.045,0.120,None,DIST,'o'),('Compact, WESAD',0.232,0.080,0.425,[0.244,0.244,0.208],GREEN,'s'),('BeliefPPG, WESAD',0.239,0.015,0.445,None,GREEN,'s'),('BeliefPPG, PPG-DaLiA',0.042,-0.011,0.095,None,GREEN,'s')]
ys=np.arange(4)[::-1]; ax.axvline(0,color=GREY,lw=0.8,ls='--')
for yv,(n,m,lo,hi,sd,c,mk) in zip(ys,rows):
    ax.plot([lo,hi],[yv,yv],color=c,lw=1.6,solid_capstyle='butt'); ax.plot([lo,lo],[yv-0.13,yv+0.13],color=c,lw=1.2); ax.plot([hi,hi],[yv-0.13,yv+0.13],color=c,lw=1.2)
    ax.plot(m,yv,mk,mfc=c,mec=c,ms=6.5)
    if sd: ax.plot(sd,[yv-0.3]*3,'o',mfc='white',mec=c,ms=3.8,mew=0.8)
    ax.text(hi+0.015,yv,f'{m:.3f}',va='center')
ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlim(-0.05,0.56); ax.set_ylim(-0.7,3.5)
ax.set_xlabel('Slope of MAE on absolute HR gap (bpm per bpm)'); ax.spines[['top','right']].set_visible(False); ax.tick_params(axis='y',length=0)
ax.text(-0.42,1.02,'a',transform=ax.transAxes,fontsize=11,fontweight='bold')
lab=['BASE','Early','Distributed','Late','HR coverage']; fill=['#9e9e9e',CONT,DIST,GREEN,YEL]
data={'Compact,\nWESAD':[6.27,5.18,5.09,6.21,5.10],'BeliefPPG,\nWESAD':[4.29,5.13,5.12,6.26,4.56],'BeliefPPG,\nPPG-DaLiA':[3.26,5.10,3.12,3.45,3.10]}
w=0.16; x0=np.arange(3)
for j,l in enumerate(lab):
    vals=[data[k][j] for k in data]; bx.bar(x0+(j-2)*w,vals,w*0.9,fc=fill[j],ec='black',lw=0.5,label=l)
    for xi,v in zip(x0+(j-2)*w,vals): bx.text(xi,v+0.1,f'{v:.1f}',fontsize=8,ha='center',va='bottom')
bx.set_xticks(x0); bx.set_xticklabels(list(data)); bx.set_ylim(0,8.2); bx.set_ylabel('MAE (bpm)')
bx.legend(frameon=False,ncol=5,loc='upper center',bbox_to_anchor=(0.5,1.14),handlelength=0.9,columnspacing=0.8,handletextpad=0.3,fontsize=8.5)
bx.spines[['top','right']].set_visible(False); bx.text(-0.14,1.02,'b',transform=bx.transAxes,fontsize=11,fontweight='bold')
fig.subplots_adjust(left=0.3,right=0.98,top=0.97,bottom=0.1); save(fig,'FigWESAD')
# ---- label-free arms
short=['BASE','Early','Late','Oracle','Matched','Reweight','Gated','P','Early val.','Matched val.']
E={'Compact, PPG-DaLiA':[5.96,6.89,4.24,4.20,4.20,5.58,5.96,4.32,7.10,4.41],'Compact, WESAD':[5.62,4.57,5.73,4.29,4.64,4.69,4.89,4.76,4.79,5.06],
   'BeliefPPG, PPG-DaLiA':[3.25,5.08,3.53,3.14,3.28,3.39,3.25,3.28,4.32,3.27],'BeliefPPG, WESAD':[3.94,4.86,5.73,3.89,4.49,4.63,3.90,4.53,4.45,3.91]}
fc=['#9e9e9e',CONT,GREEN,PURP,DIST,SKY,YEL,NAVY,'#f0b7b0','#9ad3a8']
fig,axs=plt.subplots(4,1,figsize=(W,7.4),sharex=True)
for k,(a,(t,v)) in enumerate(zip(axs,E.items())):
    a.bar(range(10),v,0.75,fc=fc,ec='black',lw=0.5)
    for i,x in enumerate(v): a.text(i,x+0.12,f'{x:.1f}',ha='center',fontsize=8.5,fontweight='bold' if i==7 else 'normal',bbox=dict(fc='white',ec='none',pad=0.6),zorder=5)
    a.axhline(v[0],color='black',ls='--',lw=0.8); a.set_ylim(0,max(v)*1.22); a.set_title(t,fontsize=10,loc='left',pad=2)
    a.set_ylabel('MAE (bpm)'); a.spines[['top','right']].set_visible(False)
axs[-1].set_xticks(range(10)); axs[-1].set_xticklabels(short,rotation=35,ha='right')
fig.subplots_adjust(left=0.12,right=0.99,top=0.97,bottom=0.12,hspace=0.35); save(fig,'FigArms')
# ---- change vs BASE forest
rows=[('Compact, PPG-DaLiA',[('Early',0.924,-0.804,2.322),('P',-1.645,-3.242,-0.408),('Matched val.',-1.556,-2.973,-0.422)]),
      ('Compact, WESAD',[('Early',-1.044,-2.058,-0.281),('P',-0.853,-1.823,-0.094),('Matched val.',-0.559,-1.023,-0.105)]),
      ('BeliefPPG, PPG-DaLiA',[('Early',1.823,1.032,2.873),('P',0.022,-0.222,0.287),('Matched val.',0.019,-0.204,0.290)]),
      ('BeliefPPG, WESAD',[('Early',0.924,0.175,1.974),('P',0.593,-0.111,1.739),('Matched val.',-0.024,-0.124,0.086)])]
col={'Early':(CONT,'s'),'P':(NAVY,'o'),'Matched val.':(GREEN,'^')}
fig,ax=plt.subplots(figsize=(W,4.8)); y=0; yt=[]; yl=[]
ax.axvline(0,color='black',lw=0.9); ax.axvline(0.5,color=CONT,lw=0.9,ls='--')
for name,items in rows:
    ax.text(-0.14,y+0.35,name,transform=ax.get_yaxis_transform(),ha='right',va='bottom',fontweight='bold') if False else None
    top=y
    for a,m,lo,hi in items:
        c,mk=col[a]; ax.plot([lo,hi],[y,y],color=c,lw=1.5); ax.plot([lo,lo],[y-0.15,y+0.15],color=c,lw=1.2); ax.plot([hi,hi],[y-0.15,y+0.15],color=c,lw=1.2); ax.plot(m,y,mk,mfc=c,mec=c,ms=6)
        yt.append(y); yl.append(a); y-=1
    ax.text(-3.95,top+0.75,name,fontweight='bold',ha='left',va='bottom'); y-=1.0
ax.set_yticks(yt); ax.set_yticklabels(yl); ax.set_xlim(-4,3.2); ax.set_ylim(y+0.4,1.6)
ax.set_xlabel('Change in MAE against BASE (bpm)'); ax.spines[['top','right']].set_visible(False); ax.tick_params(axis='y',length=0)
save(fig,'FigForest')
