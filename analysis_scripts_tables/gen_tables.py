import sys; sys.path.insert(0,'.')
from load import *
OUT='./'
NAME={'contiguous_early':'Contiguous early','contiguous_late':'Contiguous late','contiguous_maxdiv':'Contiguous diverse','contiguous_matchedN':'Contiguous short',
      'distributed':'Distributed','distributed_early600':'Distributed early','distributed_late600':'Distributed late','distributed_matchedN':'Distributed long'}
ORD=['contiguous_early','contiguous_matchedN','contiguous_maxdiv','contiguous_late','distributed','distributed_early600','distributed_late600','distributed_matchedN']
def f(x,d=2): return f'{x:.{d}f}'.replace('-','$-$')
def fp(p):
    return '$<$0.001' if p<0.001 else f'{p:.3f}'
# ---- Table 22 arms
props=CA['seed42'][CA['seed42'].method=='AFP'].copy(); props['test_hr']=props.subject.map(TESTHR); props['gap']=props.hr_mean-props.test_hr
g=props.groupby('arm')[['n_windows','n_segments','n_activities','hr_mean','gap','mean_gap_to_test_s']].mean()
mae={s:arms(s)[0].mean() for s in SEEDS}; base={s:arms(s)[1].mean() for s in SEEDS}
bias_m=pd.concat([bias(s) for s in SEEDS]).groupby(level=0).mean().mean()
L=[r'\begin{table}[t]',r'\centering',r'\caption{Calibration arms at 300 s and AFP error in each seed.}',r'\label{tab:control}',r'\footnotesize',r'\setlength{\tabcolsep}{1.3pt}',
   r'\begin{tabular}{@{}lrrrrrrrrrr@{}}',r'\toprule',
   r'Arm & \makecell[r]{Win-\\dows} & \makecell[r]{Seg-\\ments} & \makecell[r]{Labels} & \makecell[r]{HR\\(bpm)} & \makecell[r]{HR gap\\(bpm)} & \makecell[r]{Time gap\\(min)} & \makecell[r]{MAE\\seed 42} & \makecell[r]{MAE\\seed 1} & \makecell[r]{MAE\\seed 123} & \makecell[r]{Bias\\(bpm)} \\',r'\midrule']
bm=[base[s] for s in SEEDS]
L.append(r'BASE & \multicolumn{6}{c}{no calibration data} & '+' & '.join(f(x) for x in bm)+r' & $-$ \\')
L.append(r'\addlinespace')
for a in ORD:
    r=g.loc[a]
    L.append(f"{NAME[a]} & {r.n_windows:.0f} & {r.n_segments:.0f} & {r.n_activities:.1f} & {r.hr_mean:.1f} & {f(r.gap,1)} & {r.mean_gap_to_test_s/60:.1f} & "+' & '.join(f(mae[s][a]) for s in SEEDS)+f" & {f(bias_m[a],1)} \\\\")
L+= [r'\bottomrule',r'\end{tabular}',
     r'\footnotetext{Contiguous early and distributed are the two main arms. Windows, segments, labels (activity labels), calibration heart rate (HR), HR gap (calibration mean HR minus mean HR of the test region) and time gap (mean end of the calibration windows to the start of the test region) are means over the 15 subjects. Bias is the seed mean of the mean signed error. BASE is the non-personalized model.}',r'\end{table}']
open(OUT+'table22_control_arms.tex','w').write('\n'.join(L)+'\n')
# ---- Table 23 contrasts (from control_summary, BH within reference family)
comp=[('contiguous_late','contiguous_early','Contiguous late'),('distributed_early600','contiguous_early','Distributed early'),
      ('contiguous_maxdiv','contiguous_early','Contiguous diverse'),('contiguous_matchedN','contiguous_early','Contiguous short'),
      ('contiguous_late','distributed','Contiguous late'),('distributed_early600','distributed','Distributed early'),('distributed_late600','distributed','Distributed late'),
      ('distributed_matchedN','distributed','Distributed long')]
L=[r'\begin{table}[t]',r'\centering',r'\caption{Calibration arms against the two main arms for AFP at 300 s.}',r'\label{tab:controlstats}',r'\footnotesize',r'\setlength{\tabcolsep}{2pt}',
   r'\begin{tabular}{@{}lrrrrrrrrr@{}}',r'\toprule',r'& \multicolumn{3}{c}{Seed 42} & \multicolumn{3}{c}{Seed 1} & \multicolumn{3}{c}{Seed 123} \\',r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}',
   r'Arm & \makecell[r]{Reduc.\\(\%)} & \makecell[r]{Better\\of 15} & \makecell[r]{Adj.\\$p$} & \makecell[r]{Reduc.\\(\%)} & \makecell[r]{Better\\of 15} & \makecell[r]{Adj.\\$p$} & \makecell[r]{Reduc.\\(\%)} & \makecell[r]{Better\\of 15} & \makecell[r]{Adj.\\$p$} \\',r'\midrule']
prev=None
for arm,ref,lab in comp:
    if ref!=prev:
        L.append(r'\multicolumn{10}{l}{\textit{Reference: '+('contiguous early' if ref=='contiguous_early' else 'distributed')+r'}} \\'); prev=ref
    cells=[]
    for s in SEEDS:
        r=CS[s]; r=r[(r.method=='AFP')&(r.reference==ref)&(r.arm==arm)].iloc[0]
        cells+= [f(r.rel_reduction_pct,1), f'{int(r.subjects_better)}', fp(r.p_adj_BH)]
    L.append(lab+' & '+' & '.join(cells)+r' \\')
L+=[r'\bottomrule',r'\end{tabular}',r'\footnotetext{Reduction is the lower error of the arm relative to the reference in percent, so a negative value is a higher error. Better is the number of subjects with a lower error in the arm. Adjusted $p$ values come from paired Wilcoxon tests with Benjamini-Hochberg correction over the seven arms compared with the same reference.}',r'\end{table}']
open(OUT+'table23_control_contrasts.tex','w').write('\n'.join(L)+'\n')
# ---- Table 24 vs base
V=pd.read_csv('vsbase_control.csv')
L=[r'\begin{table}[t]',r'\centering',r'\caption{AFP error of every calibration arm against BASE at 300 s.}',r'\label{tab:controlbase}',r'\footnotesize',r'\setlength{\tabcolsep}{2pt}',
   r'\begin{tabular}{@{}lrrrrrrrrr@{}}',r'\toprule',r'& \multicolumn{3}{c}{Seed 42} & \multicolumn{3}{c}{Seed 1} & \multicolumn{3}{c}{Seed 123} \\',r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}',
   r'Arm & \makecell[r]{Reduc.\\(\%)} & \makecell[r]{Better\\of 15} & \makecell[r]{Adj.\\$p$} & \makecell[r]{Reduc.\\(\%)} & \makecell[r]{Better\\of 15} & \makecell[r]{Adj.\\$p$} & \makecell[r]{Reduc.\\(\%)} & \makecell[r]{Better\\of 15} & \makecell[r]{Adj.\\$p$} \\',r'\midrule']
for a in ORD:
    cells=[]
    for s in SEEDS:
        r=V[(V.seed==s)&(V.arm==a)].iloc[0]; cells+=[f(r.red,1),f'{int(r.better)}',fp(r.padj)]
    L.append(NAME[a]+' & '+' & '.join(cells)+r' \\')
L+=[r'\bottomrule',r'\end{tabular}',r'\footnotetext{Reduction is the lower error relative to BASE in percent, so a negative value is a higher error. Adjusted $p$ values come from paired Wilcoxon tests with Benjamini-Hochberg correction over the eight arms.}',r'\end{table}']
open(OUT+'table24_control_vsbase.tex','w').write('\n'.join(L)+'\n')
# ---- Table 25 AFP variants
af=rcsv('seed42/revision/afp/afp_final.csv')
lab={('AFP',-1.0):'AFP, no penalty (main)',('AFP_L2',0.01):'L2 toward base, 0.01',('AFP_L2',0.1):'L2 toward base, 0.1',('AFP_L2',1.0):'L2 toward base, 1',
     ('AFP_clip',0.05):'Clipped to base $\\pm$ 0.05',('AFP_clip',0.1):'Clipped to base $\\pm$ 0.1',('AFP_clip',0.2):'Clipped to base $\\pm$ 0.2',('AFP_valsel',-1.0):'Epoch chosen on last 20\\,\\% of calibration windows'}
L=[r'\begin{table}[t]',r'\centering',r'\caption{AFP variants at 300 s in seed 42.}',r'\label{tab:afpvar}',r'\footnotesize',r'\setlength{\tabcolsep}{4pt}',
   r'\begin{tabular}{@{}lrrr@{}}',r'\toprule',r'Variant & \makecell[r]{Contiguous\\early (bpm)} & \makecell[r]{Distributed\\(bpm)} & \makecell[r]{Reduction\\(\%)} \\',r'\midrule']
for _,r in af.iterrows():
    L.append(f"{lab[(r.variant,float(r.param))]} & {f(r.contiguous)} & {f(r.distributed)} & {f(r.reduction_pct,1)} \\\\")
L+=[r'\bottomrule',r'\end{tabular}',r'\footnotetext{BASE in seed 42 was 6.22 bpm. The L2 penalty and the clipping act on the 1921 updated values.}',r'\end{table}']
open(OUT+'table25_afp_variants.tex','w').write('\n'.join(L)+'\n')
print(open(OUT+'table22_control_arms.tex').read())
