import os, io
import numpy as np, pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__))
REV=os.path.join(HERE,'..','results','ppg_dalia_analysis','revision_results')
def rd(n): return open(os.path.join(REV,n.replace('\\','/')),encoding='utf-8').read()
def rcsv(n): return pd.read_csv(io.StringIO(rd(n)))
SEEDS=['seed42','seed1','seed123']; SL={'seed42':'42','seed1':'1','seed123':'123'}
ORDER=[f'S{i}' for i in range(1,16)]
CA={s:rcsv(f'{s}/revision/control/control_all.csv') for s in SEEDS}
CS={s:rcsv(f'{s}/revision/control/control_summary.csv') for s in SEEDS}
def arms(s):
    d=CA[s]; a=d[d.method=='AFP'].pivot(index='subject',columns='arm',values='mae').loc[ORDER]; b=d[d.method=='BASE'].set_index('subject')['mae'].loc[ORDER]; return a,b
def bias(s):
    d=CA[s]; return d[d.method=='AFP'].pivot(index='subject',columns='arm',values='bias').loc[ORDER]
HR=rcsv('seed42/revision/hrstats/per_subject_calibration_stats.csv')
TESTHR=HR[HR.set=='test region'].set_index('subject')['hr_mean']
