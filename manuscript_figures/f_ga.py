from style import *
fig,ax=plt.subplots(figsize=(7.5,3.0)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
ax.text(0.5,0.93,'Effect of calibration data composition on accuracy and safety of\npersonalized wrist heart-rate estimation from photoplethysmography',ha='center',va='center',fontsize=12,fontweight='bold',linespacing=1.3)
items=[('PPG-DaLiA','Early block 7.26 bpm\nDistributed 4.62 bpm\nBase model 6.07 bpm','blue'),('WESAD, BeliefPPG','Error rises with the\nheart-rate gap\nWeaker for BeliefPPG','green'),('Label-free check','Limits harm\nNot an accuracy method','orange')]
for k,(t,b,c) in enumerate(items):
    x=0.02+k*0.335
    box(ax,x,0.56,0.30,0.16,t,c,fs=11.5,bold=True); box(ax,x,0.10,0.30,0.38,b,c,fs=11.5)
    arrow(ax,x+0.15,0.56,x+0.15,0.48)
    if k<2: arrow(ax,x+0.30,0.64,x+0.335,0.64)
save(fig,'Graphical_abstract')
