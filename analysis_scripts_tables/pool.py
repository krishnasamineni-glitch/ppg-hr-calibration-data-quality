import zipfile,io,sys,pandas as pd,numpy as np
from scipy import stats
sys.path.insert(0,'.')
Z=zipfile.ZipFile('/mnt/user-data/uploads/Paper-1/Paper-2_Personalization/BMC_Digital_Health_submission/HPC_revision_runs/recency_results_all_seeds.zip')
SEEDS=['seed42','seed1','seed123']
D={s:pd.read_csv(io.StringIO(Z.read(f'{s}\\recency\\recency_all.csv').decode())) for s in SEEDS}
ORDER=[f'S{i}' for i in range(1,16)]
def bh(p):
    p=np.asarray(p,float); n=len(p); o=np.argsort(p); q=np.empty(n); run=1.0
    for rank,i in zip(range(n,0,-1),o[::-1]):
        run=min(run,p[i]*n/rank); q[i]=run
    return q
M={}  # seed -> DataFrame subject x arm (AFP) ; base
B={}
for s in SEEDS:
    d=D[s]; M[s]=d[d.method=='AFP'].pivot(index='subject',columns='arm',values='mae').loc[ORDER]
    B[s]=d[d.method=='BASE'].set_index('subject')['mae'].loc[ORDER]
AFPm=sum(M[s] for s in SEEDS)/3; BASEm=sum(B[s] for s in SEEDS)/3
ARMS=list(AFPm.columns)
print('per-seed arm means (AFP) and BASE')
print(pd.DataFrame({s:M[s].mean() for s in SEEDS}).assign(mean=AFPm.mean()).round(3))
print('BASE',[round(B[s].mean(),3) for s in SEEDS],round(BASEm.mean(),3))
def wil(a,b):
    diff=(b-a); 
    try: p=stats.wilcoxon(a,b,method='exact').pvalue if hasattr(stats.wilcoxon,'__call__') else np.nan
    except Exception as e: p=np.nan
    return p
pairs=[('early_hrmatched','contiguous_early'),('early_hrmatched','contiguous_late'),('late_hrlow','contiguous_late'),('late_hrlow','contiguous_early'),('early_active','contiguous_early'),('dist_early_hrmatched','contiguous_early'),('contiguous_late','contiguous_early')]
rows=[]
for a,r in pairs:
    x=AFPm[a];y=AFPm[r]; p=stats.wilcoxon(x,y).pvalue
    ps=[stats.wilcoxon(M[s][a],M[s][r]).pvalue for s in SEEDS]
    # seed-level improvement
    rows.append(dict(arm=a,ref=r,mean=x.mean(),refm=y.mean(),diff=y.mean()-x.mean(),rel=100*(y.mean()-x.mean())/y.mean(),better=int((x<y).sum()),p=p,seedp=[round(v,4) for v in ps],seeddiff=[round(M[s][r].mean()-M[s][a].mean(),2) for s in SEEDS]))
R=pd.DataFrame(rows); R['p_adj']=bh(R.p); print(R.round(4).to_string())
rows=[]
for a in ARMS:
    x=AFPm[a]; p=stats.wilcoxon(x,BASEm).pvalue
    rows.append(dict(arm=a,mean=x.mean(),base=BASEm.mean(),diff=BASEm.mean()-x.mean(),rel=100*(BASEm.mean()-x.mean())/BASEm.mean(),better=int((x<BASEm).sum()),p=p,seeddiff=[round(B[s].mean()-M[s][a].mean(),2) for s in SEEDS]))
V=pd.DataFrame(rows); V['p_adj']=bh(V.p); print(V.round(4).to_string())
# cluster bootstrap CI for key diffs
rng=np.random.default_rng(0)
def ci(a,r):
    dd=(AFPm[r]-AFPm[a]).values; bs=[dd[rng.integers(0,15,15)].mean() for _ in range(10000)]; return np.percentile(bs,[2.5,97.5])
for a,r in pairs: print(a,r,ci(a,r).round(2))
# arm properties pooled
props={}
for s in SEEDS:
    d=D[s]; d=d[d.method=='AFP']
    props[s]=d.groupby('arm')[['n_windows','n_segments','n_activities','hr_mean','hr_gap','mean_gap_to_test_s','start_s']].mean()
P=sum(props[s] for s in SEEDS)/3; print(P.round(2))
# regression pooled across seeds (subject x arm, n=45 subject-arm using seed-mean mae)
dd=pd.concat([D[s][D[s].method=='AFP'].assign(seed=s) for s in SEEDS])
g=dd.groupby(['subject','arm']).agg(mae=('mae','mean'),hg=('hr_gap',lambda v:v.abs().mean()),tg=('mean_gap_to_test_s','mean')).reset_index()
g['tgm']=g.tg/60
print(len(g),stats.spearmanr(g.hg,g.mae),stats.spearmanr(g.tgm,g.mae),stats.spearmanr(g.hg,g.tgm))
X=np.c_[np.ones(len(g)),g.hg,g.tgm]; b=np.linalg.lstsq(X,g.mae.values,rcond=None)[0]; print('OLS',b)
res=g.mae.values-X@b; n,k=X.shape; s2=res@res/(n-k); cov=s2*np.linalg.inv(X.T@X); print('se',np.sqrt(np.diag(cov)),'R2',1-res@res/((g.mae-g.mae.mean())**2).sum())
# subject-cluster bootstrap for coefficients
subs=ORDER; bc=[]
for _ in range(2000):
    pick=rng.choice(subs,15); gg=pd.concat([g[g.subject==u] for u in pick]); Xb=np.c_[np.ones(len(gg)),gg.hg,gg.tgm]; bc.append(np.linalg.lstsq(Xb,gg.mae.values,rcond=None)[0])
print('boot CI',np.percentile(bc,[2.5,97.5],axis=0).round(3))
# standardised
gz=g.copy()
for c in ['mae','hg','tgm']: gz[c]=(gz[c]-gz[c].mean())/gz[c].std()
Xz=np.c_[np.ones(len(gz)),gz.hg,gz.tgm]; print('std beta',np.linalg.lstsq(Xz,gz.mae.values,rcond=None)[0])
R.to_pickle('R.pkl');V.to_pickle('V.pkl');P.to_pickle('P.pkl');g.to_pickle('g.pkl');AFPm.to_pickle('AFPm.pkl');BASEm.to_pickle('BASEm.pkl')
