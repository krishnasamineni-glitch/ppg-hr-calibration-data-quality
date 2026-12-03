import zipfile,io,pandas as pd,numpy as np
Z=zipfile.ZipFile('/mnt/user-data/uploads/Paper-1/Paper-2_Personalization/BMC_Digital_Health_submission/HPC_revision_runs/recency_results_all_seeds.zip')
SEEDS=['seed42','seed1','seed123']
D={s:pd.read_csv(io.StringIO(Z.read(f'{s}\\recency\\recency_all.csv').decode())) for s in SEEDS}
S={s:pd.read_csv(io.StringIO(Z.read(f'{s}\\recency\\recency_summary.csv').decode())) for s in SEEDS}
def f(x,d=2): return f'{x:.{d}f}'.replace('-','$-$')
def fp(p): return '$<$0.001' if p<0.001 else f(p,3)
names={'contiguous_early':'Contiguous early','contiguous_late':'Contiguous late','early_hrmatched':'Early, HR matched$^{a}$','late_hrlow':'Late, lowest HR$^{b}$','early_active':'Early, active$^{c}$','dist_early_hrmatched':'Dist. early, HR matched$^{a}$'}
order=['contiguous_early','early_hrmatched','early_active','dist_early_hrmatched','contiguous_late','late_hrlow']
# table 26 arms
A={s:D[s][D[s].method=='AFP'] for s in SEEDS}
P=sum(A[s].groupby('arm')[['n_windows','n_segments','n_activities','hr_mean','hr_gap','mean_gap_to_test_s']].mean() for s in SEEDS)/3
mae={s:A[s].groupby('arm').mae.mean() for s in SEEDS}; bias=sum(A[s].groupby('arm').bias.mean() for s in SEEDS)/3
base={s:D[s][D[s].method=='BASE'].mae.mean() for s in SEEDS}
L=[r'\begin{table}[t]',r'\centering',r'\caption{Calibration arms that separate heart-rate resemblance from recency, with AFP error in each seed at 300 s.}',r'\label{tab:recency}',r'\footnotesize',r'\setlength{\tabcolsep}{1.6pt}',r'\begin{tabular}{@{}lrrrrrrrrrr@{}}',r'\toprule',
r'Arm & \makecell[r]{Win-\\dows} & \makecell[r]{Seg-\\ments} & \makecell[r]{Labels} & \makecell[r]{HR\\(bpm)} & \makecell[r]{HR gap\\(bpm)} & \makecell[r]{Time gap\\(min)} & \makecell[r]{MAE\\seed 42} & \makecell[r]{MAE\\seed 1} & \makecell[r]{MAE\\seed 123} & \makecell[r]{Bias\\(bpm)} \\',r'\midrule',
f"BASE & \\multicolumn{{6}}{{c}}{{no calibration data}} & {f(base['seed42'])} & {f(base['seed1'])} & {f(base['seed123'])} & $-$ \\\\",r'\addlinespace']
for a in order:
    p=P.loc[a]
    L.append(f"{names[a]} & {p.n_windows:.0f} & {p.n_segments:.0f} & {p.n_activities:.1f} & {p.hr_mean:.1f} & {f(p.hr_gap,1)} & {p.mean_gap_to_test_s/60:.1f} & {f(mae['seed42'][a])} & {f(mae['seed1'][a])} & {f(mae['seed123'][a])} & {f(bias[a],1)} \\\\")
L+= [r'\bottomrule',r'\end{tabular}',r'\footnotetext{Contiguous early and contiguous late are the arms of Table~\ref{tab:control}, re-run with the same result. Columns are as in Table~\ref{tab:control}. Dist., distributed. $^{a}$Oracle arm: the block, or the ten blocks, in the first half of the calibration region whose mean reference heart rate is closest to that of the test region. $^{b}$Oracle arm: the block with the lowest mean heart rate among those inside the last 25 min of the calibration region. $^{c}$Not an oracle arm: the earliest 300 s block whose mean heart rate is at least the median of the calibration region.}',r'\end{table}']
open('table_recency_arms.tex','w').write('\n'.join(L)+'\n')
# table 27 contrasts
pairs=[('early_hrmatched','contiguous_early'),('late_hrlow','contiguous_early'),('early_active','contiguous_early'),('dist_early_hrmatched','contiguous_early'),('early_hrmatched','contiguous_late'),('late_hrlow','contiguous_late')]
L=[r'\begin{table}[t]',r'\centering',r'\caption{Contrasts of the arms in Table~\ref{tab:recency} for AFP at 300 s.}',r'\label{tab:recencystats}',r'\footnotesize',r'\setlength{\tabcolsep}{1.4pt}',r'\begin{tabular}{@{}lrrrrrrrrr@{}}',r'\toprule',
r'& \multicolumn{3}{c}{Seed 42} & \multicolumn{3}{c}{Seed 1} & \multicolumn{3}{c}{Seed 123} \\',r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}',
r'Arm & \makecell[r]{Reduc.\\(\%)} & \makecell[r]{Better\\of 15} & \makecell[r]{Adj.\\$p$} & \makecell[r]{Reduc.\\(\%)} & \makecell[r]{Better\\of 15} & \makecell[r]{Adj.\\$p$} & \makecell[r]{Reduc.\\(\%)} & \makecell[r]{Better\\of 15} & \makecell[r]{Adj.\\$p$} \\',r'\midrule']
def row(arm,ref,label):
    cells=[]
    for s in SEEDS:
        t=S[s]; r=t[(t.arm==arm)&(t.reference==ref)].iloc[0]
        cells.append(f"{f(r.rel_reduction_pct,1)} & {int(r.subjects_better)} & {fp(r.p_adj_BH)}")
    return f"{label} & "+' & '.join(cells)+r' \\'
cur=None
for a,r in pairs:
    if r!=cur:
        L.append(r'\multicolumn{10}{l}{\textit{Reference: '+names[r].lower().replace('contiguous','contiguous')+'}} \\\\'); cur=r
    L.append(row(a,r,names[a]))
L.append(r'\multicolumn{10}{l}{\textit{Reference: BASE}} \\')
for a in order: L.append(row(a,'BASE',names[a]))
L+=[r'\bottomrule',r'\end{tabular}',r'\footnotetext{Reduction is the lower error of the arm relative to the reference in percent, so a negative value is a higher error. Better is the number of subjects with a lower error in the arm. Adjusted $p$ values come from paired Wilcoxon tests with Benjamini-Hochberg correction over the six contrasts, and separately over the six arms compared with BASE, so the values against BASE differ from those of Table~\ref{tab:controlbase}, which has eight arms. Dist., distributed. $^{a}$--$^{c}$ as in Table~\ref{tab:recency}.}',r'\end{table}']
open('table_recency_contrasts.tex','w').write('\n'.join(L)+'\n')
print('\n'.join(L))
