import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np, pandas as pd, re, json, sys
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family':'Liberation Serif','font.size':9,'axes.labelsize':10,'axes.titlesize':10,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,
 'axes.linewidth':0.7,'pdf.fonttype':42,'ps.fonttype':42,'xtick.major.width':0.7,'ytick.major.width':0.7,'xtick.major.size':3,'ytick.major.size':3,
 'text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black','axes.edgecolor':'black'})
W=5.4
import os
HERE=os.path.dirname(os.path.abspath(__file__))
D=os.path.join(HERE,'data')+os.sep
OUT=os.path.join(HERE,'output')+os.sep
os.makedirs(OUT,exist_ok=True)
CONT='#D55E00'; DIST='#0072B2'; GREEN='#009E73'; PURP='#7B3294'; GREY='#7f7f7f'; YEL='#E69F00'; NAVY='#0b3d73'; SKY='#56B4E9'
F={'blue':('#dbe9f6','#2f5f8f'),'green':('#dff0d8','#3b7a3b'),'orange':('#fce4cf','#b85c1a'),'grey':('#ececec','#555555'),'red':('#f7d4d1','#a63a35'),'purple':('#e6ddf0','#5e3b8a')}
def box(ax,x,y,w,h,txt,c='blue',fs=9,bold=False,ha='center'):
    f,e=F[c]; ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=0.012',fc=f,ec=e,lw=0.9))
    ax.text(x+w/2 if ha=='center' else x+0.012,y+h/2,txt,ha=ha,va='center',fontsize=fs,fontweight='bold' if bold else 'normal',linespacing=1.25)
def arrow(ax,x0,y0,x1,y1):
    ax.annotate('',xy=(x1,y1),xytext=(x0,y0),arrowprops=dict(arrowstyle='-|>',lw=1.0,color='black',mutation_scale=9,shrinkA=0,shrinkB=0))
def plet(ax,l,dx=-0.02,dy=1.02): ax.text(dx,dy,l,transform=ax.transAxes,fontsize=11,fontweight='bold',ha='right',va='bottom')
def save(fig,name):
    fig.savefig(OUT+name+'.pdf',bbox_inches='tight',pad_inches=0.03); fig.savefig(OUT+name+'.png',dpi=300,bbox_inches='tight',pad_inches=0.03); plt.close(fig)
