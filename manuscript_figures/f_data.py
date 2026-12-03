from style import *
import re, matplotlib.ticker
from matplotlib.colors import to_rgba
# ---------- Fig 3 partition
txt=open(D+'partition_geometry.tex').read()
rects=[]
for m in re.finditer(r'\\fill\[([^\]]*)\] \(axis cs:([-\d.]+),([-\d.]+)\) rectangle \(axis cs:([-\d.]+),([-\d.]+)\)',txt):
    st,x0,y0,x1,y1=m.groups(); rects.append((st,float(x0),float(y0),float(x1),float(y1)))
def colr(st):
    if st.startswith('dOrange'):
        p=re.search(r'!(\d+)',st); a=int(p.group(1))/100 if p else 1; return to_rgba('#D55E00',0.25+0.75*a)
    if st=='pBlue': return to_rgba('#cfe2f3')
    if st=='pGreen': return to_rgba('#d3ecd0')
    if st=='dBlue': return to_rgba('#1f4e8c')
    if st.startswith('black'): return to_rgba('#9a9a9a')
    return to_rgba('#cccccc')
rows=sorted(set(round(-r[2]) if r[2]<0 else 0 for r in rects))
fig=plt.figure(figsize=(W,4.1)); gs=fig.add_gridspec(2,1,height_ratios=[1.55,1],hspace=0.5)
ax=fig.add_subplot(gs[0])
for st,x0,y0,x1,y1 in rects:
    ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fc=colr(st),ec='none'))
ymin=min(r[2] for r in rects); ymax=max(r[4] for r in rects)
ax.set_xlim(0,max(r[3] for r in rects)*1.01); ax.set_ylim(ymin-0.1,ymax+0.1)
ax.set_yticks([]); ax.set_xlabel('Time (min)'); [ax.spines[s].set_visible(False) for s in ['left','top','right']]
ax.text(-0.01,1.02,'a',transform=ax.transAxes,fontsize=11,fontweight='bold',ha='right')
h=[Rectangle((0,0),1,1,fc='#cfe2f3'),Rectangle((0,0),1,1,fc='#d3ecd0'),Rectangle((0,0),1,1,fc='#1f4e8c'),Rectangle((0,0),1,1,fc='#D55E00')]
ax.legend(h,['Calibration region','Scoring region','Contiguous block','Distributed blocks'],ncol=2,frameon=False,loc='upper center',bbox_to_anchor=(0.5,1.28),columnspacing=1.5,handlelength=1.2)
bx=fig.add_subplot(gs[1])
t=pd.read_csv(D+'partition_trace_S12.dat',sep=r'\s+')
bx.plot(t.t,t.ref,color='black',lw=0.8,label='Reference'); bx.plot(t.t,t.base,color=GREY,lw=0.8,label='BASE'); bx.plot(t.t,t.full,color=DIST,lw=0.8,label='FULL')
bx.set_xlabel('Time (min)'); bx.set_ylabel('Heart rate (bpm)'); bx.spines[['top','right']].set_visible(False)
bx.legend(ncol=3,frameon=False,loc='upper right',handlelength=1.5,columnspacing=1.2); bx.set_ylim(40,150)
bx.text(-0.01,1.02,'b',transform=bx.transAxes,fontsize=11,fontweight='bold',ha='right',x=-0.0) if False else None
bx.text(-0.12,1.05,'b',transform=bx.transAxes,fontsize=11,fontweight='bold',ha='right')
save(fig,'Fig3')
# ---------- Fig 4 profile
from load import HR,ORDER
Cc={'contiguous':CONT,'distributed':DIST,'test region':'#444444'}; Ll={'contiguous':'Contiguous early','distributed':'Distributed','test region':'Test region'}; Mm={'contiguous':'s','distributed':'o','test region':'D'}
x=np.arange(15)
fig,axs=plt.subplots(3,1,figsize=(W,5.0),sharex=True)
for s in ['test region','contiguous','distributed']:
    d=HR[HR.set==s].set_index('subject').loc[ORDER]
    mf='white' if s=='test region' else Cc[s]
    axs[0].plot(x,d.hr_mean,Mm[s],color=Cc[s],ms=5,label=Ll[s],mfc=mf)
    axs[1].plot(x,d.n_activities,Mm[s],color=Cc[s],ms=5,mfc=mf)
    if s!='test region': axs[2].plot(x,d.mean_gap_to_test_s/60,Mm[s],color=Cc[s],ms=5)
axs[0].set_ylabel('Mean HR (bpm)'); axs[1].set_ylabel('Activity labels'); axs[2].set_ylabel('Gap to test (min)')
axs[1].set_ylim(0,8); axs[2].set_ylim(0,None); axs[2].set_xlabel('Subject'); axs[2].set_xticks(x); axs[2].set_xticklabels([str(i+1) for i in x])
for a,l in zip(axs,'abc'):
    a.grid(axis='y',color='0.9',lw=0.5); a.set_axisbelow(True); a.spines[['top','right']].set_visible(False); plet(a,l,-0.08)
axs[0].legend(ncol=3,frameon=False,loc='lower center',bbox_to_anchor=(0.5,1.0),columnspacing=1.2,handletextpad=0.2)
fig.subplots_adjust(hspace=0.18,top=0.93); save(fig,'Fig4')
# ---------- Fig 5 budget
fig,axs=plt.subplots(1,2,figsize=(W,2.7),sharey=True)
for a,prot,title,l in zip(axs,['chrono','spread'],['Contiguous','Distributed'],'ab'):
    dd=[pd.read_csv(D+f'S_curve_{prot}_seed{s}.dat',sep=r'\s+') for s in (42,1,123)]
    m=sum(dd)/3
    a.plot(m.calib_sec,m.BASE,'--',color=GREY,lw=1.1,label='BASE')
    for c,col,mk,lab in [('AFP',DIST,'o','AFP'),('SOA_AFP',GREEN,'^','SOA+AFP'),('HEAD',PURP,'v','HEAD'),('FULL',CONT,'s','FULL')]:
        a.plot(m.calib_sec,m[c],mk+'-',color=col,lw=1.1,ms=3.8,label=lab)
    a.set_xscale('log'); a.set_xticks(list(m.calib_sec)); a.set_xticklabels([str(int(v)) for v in m.calib_sec]); a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a.set_xlabel('Calibration signal (s)'); a.set_title(title,fontsize=10); a.spines[['top','right']].set_visible(False); a.grid(color='0.92',lw=0.5)
    plet(a,l,-0.02 if l=='b' else -0.12)
axs[0].set_ylabel('MAE (bpm)')
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,ncol=5,frameon=False,loc='lower center',bbox_to_anchor=(0.5,-0.04),columnspacing=1.2,handletextpad=0.3)
fig.subplots_adjust(bottom=0.28,wspace=0.08); save(fig,'Fig5')
# ---------- Fig 6 heat
H=np.loadtxt(D+'heat_subject_afp.csv',delimiter=','); order=json.load(open(D+'heat_subject_order.json'))
lab=[o[1:] for o in order]
fig,axs=plt.subplots(2,1,figsize=(W,3.3),sharex=True)
import matplotlib.colors as mc
norm=mc.TwoSlopeNorm(vmin=-100,vcenter=0,vmax=60)
for a,(prot,idx,l) in zip(axs,[('Distributed',[0,2,4],'a'),('Contiguous',[1,3,5],'b')]):
    M=H[:,idx].T
    im=a.imshow(M,cmap='RdBu',norm=norm,aspect='auto')
    for i in range(3):
        for j in range(15):
            v=M[i,j]; a.text(j,i,f'{v:.0f}',ha='center',va='center',fontsize=8,color='white' if abs(v)>70 else 'black')
    a.set_yticks(range(3)); a.set_yticklabels(['42','1','123']); a.set_ylabel('Seed'); a.tick_params(length=0)
    for s in a.spines.values(): s.set_visible(False)
    a.set_title(l+'   '+prot,fontsize=10,loc='left',pad=2)
axs[1].set_xticks(range(15)); axs[1].set_xticklabels(lab); axs[1].set_xlabel('Subject')
fig.subplots_adjust(hspace=0.3); save(fig,'Fig6')
# ---------- Fig 7 activity
A=pd.read_csv(D+'fig5_activity.dat',sep=r'\s+').sort_values('BASE')
fig,ax=plt.subplots(figsize=(W,3.9)); y=np.arange(len(A)); hgt=0.27
ax.barh(y+hgt,A.BASE,hgt,color='#bdbdbd',label='BASE'); ax.barh(y,A.AFP_dist,hgt,color=DIST,label='AFP distributed'); ax.barh(y-hgt,A.AFP_cont,hgt,color=CONT,label='AFP contiguous')
for yy,(b,d,c) in zip(y,zip(A.BASE,A.AFP_dist,A.AFP_cont)):
    for off,v in [(hgt,b),(0,d),(-hgt,c)]: ax.text(v+0.15,yy+off,f'{v:.1f}',va='center',fontsize=8)
ax.set_yticks(y); ax.set_yticklabels([s.capitalize() for s in A.activity]); ax.set_xlabel('MAE (bpm)'); ax.set_xlim(0,16.5)
ax.spines[['top','right']].set_visible(False); ax.legend(frameon=False,loc='lower right')
save(fig,'Fig7')
# ---------- Fig 8 agreement
fig,axs=plt.subplots(1,3,figsize=(W,2.5),sharey=True)
T={'spread':pd.read_csv(D+'T7_agreement_spread_float_C300.csv').set_index('method'),'chrono':pd.read_csv(D+'T7_agreement_chrono_float_C300.csv').set_index('method')}
for a,(f,ttl,prot,m,l) in zip(axs,[('F3_spread_BASE_thin10.dat','BASE','spread','BASE','a'),('F3_spread_AFP_thin10.dat','AFP distributed','spread','AFP','b'),('F3_chrono_AFP_thin10.dat','AFP contiguous','chrono','AFP','c')]):
    d=pd.read_csv(D+f,sep=r'\s+'); r=T[prot].loc[m]
    a.scatter(d.mean_bpm,d.diff_bpm,s=2.5,color=GREY,alpha=0.35,lw=0,rasterized=True)
    for v,ls in [(r.bias,'-'),(r.LoA_low,'--'),(r.LoA_high,'--')]: a.axhline(v,color='black',lw=0.9,ls=ls)
    a.text(0.97,r.LoA_high+1.5,f'{r.LoA_high:.1f}',transform=a.get_yaxis_transform(),ha='right',fontsize=8.5)
    a.text(0.97,r.LoA_low-1.5,f'{r.LoA_low:.1f}',transform=a.get_yaxis_transform(),ha='right',va='top',fontsize=8.5)
    a.text(0.97,r.bias+1.5,f'{r.bias:.1f}',transform=a.get_yaxis_transform(),ha='right',fontsize=8.5)
    a.set_title(l+'  '+ttl,fontsize=10); a.set_xlabel('Mean HR (bpm)'); a.set_xlim(40,180); a.set_ylim(-60,60); a.set_xticks([50,100,150])
    a.spines[['top','right']].set_visible(False)
axs[0].set_ylabel('Difference (bpm)')
fig.subplots_adjust(wspace=0.12,bottom=0.22); save(fig,'Fig8')
