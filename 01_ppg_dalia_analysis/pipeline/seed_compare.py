"""
seed_compare.py
===============
Compare the three complete runs (one per seed) that full-study-seeds produced.

    python seed_compare.py --work "C:\\ppg\\work" --seeds 42 1 2

Writes <work>/robustness/seed_comparison.csv and .txt: for every seed the
BASE / AFP-contiguous / AFP-distributed means at C = 300 s, the protocol
contrast, and the spread across seeds.
"""
import os, argparse
import numpy as np, pandas as pd

def load(work, seed):
    T = os.path.join(work, f"seed{seed}", "tables")
    sp = os.path.join(T, "T1_per_subject_MAE_spread_float_C300.csv")
    ch = os.path.join(T, "T1_per_subject_MAE_chrono_float_C300.csv")
    if not (os.path.exists(sp) and os.path.exists(ch)):
        return None
    s = pd.read_csv(sp); c = pd.read_csv(ch)
    s = s[s.iloc[:, 0].astype(str).str.startswith("S")]
    c = c[c.iloc[:, 0].astype(str).str.startswith("S")]
    base = s["BASE"].astype(float).mean()
    afp_s = s["AFP"].astype(float).mean()
    afp_c = c["AFP"].astype(float).mean()
    wins = int((c.set_index(c.columns[0])["AFP"].astype(float)
                > s.set_index(s.columns[0])["AFP"].astype(float)).sum())
    return dict(seed=seed, base=base, afp_contiguous=afp_c, afp_distributed=afp_s,
                protocol_delta=afp_c - afp_s,
                protocol_reduction_pct=100 * (afp_c - afp_s) / afp_c,
                afp_vs_base_pct=100 * (base - afp_s) / base, subjects_protocol_wins=wins)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2])
    a = ap.parse_args()
    rows = [r for r in (load(a.work, s) for s in a.seeds) if r]
    if not rows:
        print("no finished seed folders yet"); return
    d = pd.DataFrame(rows)
    out = os.path.join(a.work, "robustness"); os.makedirs(out, exist_ok=True)
    d.round(4).to_csv(os.path.join(out, "seed_comparison.csv"), index=False)
    L = [d.round(3).to_string(index=False), ""]
    for col in ["base", "afp_contiguous", "afp_distributed", "protocol_delta", "protocol_reduction_pct"]:
        v = d[col].values
        L.append(f"{col:24s} mean {v.mean():8.3f}   SD {v.std(ddof=1) if len(v)>1 else 0:6.3f}   "
                 f"range [{v.min():.3f}, {v.max():.3f}]")
    L.append("")
    L.append(f"the protocol contrast is positive in {int((d.protocol_delta>0).sum())} of {len(d)} seeds")
    txt = "\n".join(L)
    open(os.path.join(out, "seed_comparison.txt"), "w").write(txt + "\n")
    print(txt)

if __name__ == "__main__":
    main()
