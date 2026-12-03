"""
control_calibration.py   (answers: Reviewer 1 comment 2, Reviewer 2 section 2, Reviewer 3 comments 1 and 2)
=========================================================================================================
Control experiment that separates the factors confounded in the contiguous-versus-distributed contrast.
Uses the SAVED base models (results/folds/fold_Sx/base_model.keras). No base-model retraining.

Arms (all 300 s, FP32, same test region, same operator):
    contiguous_early       first 300 s                                  (the manuscript's contiguous arm)
    distributed            ten blocks over the first half               (the manuscript's distributed arm)
    contiguous_late        one 300 s block adjacent to the test region  -> temporal proximity
    contiguous_maxdiv      one 300 s block with most activity labels    -> activity diversity
    distributed_early600   ten blocks inside the first 600 s            -> temporal spread
    distributed_late600    ten blocks inside the last 600 s of the cal. region
    contiguous_matchedN    first N windows, N = distributed window count -> equal sample size
    distributed_matchedN   distributed blocks, windows = contiguous count -> equal sample size

Run once per seed folder (the folder that holds folds/ and processed/):
    python control_calibration.py --results <WORK_ROOT>\\seed42
    python control_calibration.py --results <WORK_ROOT>\\seed1   --config-seed 1000
    python control_calibration.py --results <WORK_ROOT>\\seed123 --config-seed 123000
Output (in <results>\\revision\\control): control_S*.csv, control_all.csv, control_summary.csv/txt.
Resumable. About 2 min per subject on CPU for AFP only.
"""
import os, sys, argparse, time
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import calib_sets as S


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n)
    run = 1.0
    for rank, i in zip(range(n, 0, -1), o[::-1]):
        run = min(run, p[i] * n / rank); q[i] = run
    return q


def run_subject(subj, methods, pers_epochs, outdir):
    import tensorflow as tf
    from ppgp import data as D
    from ppgp import personalize as P
    out = os.path.join(outdir, f"control_{subj}.csv")
    if os.path.exists(out):
        print(f"[skip] {subj}"); return
    fd = os.path.join(C.OUTPUT_ROOT, "folds", f"fold_{subj}")
    norm = np.load(os.path.join(fd, "norm.npz"))
    X, y, act, t0 = D.load_subject_windows(subj)
    X = D.normalise(X, norm["mean"], norm["std"])
    t1, total, cal_end, test = S.geometry(t0)
    # sanity: the paper's arms must equal the study's own split function
    c1, _ = P.make_split(t0, "chrono", 300, 300); c2, _ = P.make_split(t0, "spread", 300, 300)
    arms = S.all_arms(t0, act)
    assert np.array_equal(c1, arms["contiguous_early"]) and np.array_equal(c2, arms["distributed"]), "split mismatch"
    base = tf.keras.models.load_model(os.path.join(fd, "base_model.keras"))
    rows = []
    pred = base.predict(X[test], batch_size=256, verbose=0).reshape(-1)
    d = pred - y[test]
    rows.append(dict(subject=subj, arm="BASE", method="BASE", mae=float(np.abs(d).mean()), bias=float(d.mean())))
    for arm, cal in arms.items():
        info = S.describe(t0, y, act, cal)
        for method in methods:
            tf.keras.utils.set_random_seed(C.SEED)
            m, n_upd, _ = P.personalize(base, method, X[cal], y[cal], pers_epochs)
            pred = m.predict(X[test], batch_size=256, verbose=0).reshape(-1)
            d = pred - y[test]
            rows.append(dict(subject=subj, arm=arm, method=method, mae=float(np.abs(d).mean()),
                             bias=float(d.mean()), **info))
            print(f"  {subj} {arm:22s} {method:6s} n={len(cal):3d} act={info.get('n_activities')} "
                  f"MAE={rows[-1]['mae']:.3f} bias={rows[-1]['bias']:+.2f}", flush=True)
            del m; tf.keras.backend.clear_session()
            base = tf.keras.models.load_model(os.path.join(fd, "base_model.keras"))
    pd.DataFrame(rows).to_csv(out, index=False)


def summarize(outdir, methods):
    files = [os.path.join(outdir, f) for f in os.listdir(outdir) if f.startswith("control_S")]
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d.to_csv(os.path.join(outdir, "control_all.csv"), index=False)
    lines, rows = [], []
    for method in methods:
        sub = d[d.method == method].pivot(index="subject", columns="arm", values="mae")
        base = d[d.arm == "BASE"].set_index("subject").mae.reindex(sub.index)
        arms = [a for a in sub.columns]
        pvals = []
        for ref in ("contiguous_early", "distributed"):
            for a in arms:
                if a == ref: continue
                diff = sub[ref] - sub[a]            # positive = arm a is better than ref
                try: p = wilcoxon(diff).pvalue
                except ValueError: p = 1.0
                rows.append(dict(method=method, reference=ref, arm=a, mean_mae=sub[a].mean(),
                                 ref_mae=sub[ref].mean(), mean_diff=diff.mean(),
                                 rel_reduction_pct=100 * diff.mean() / sub[ref].mean(),
                                 subjects_better=int((diff > 0).sum()), n=len(diff), p=p))
        for a in arms:
            lines.append(f"{method:6s} {a:22s} mean MAE {sub[a].mean():6.3f} bpm   (BASE {base.mean():.3f})")
    res = pd.DataFrame(rows)
    res["p_adj_BH"] = np.nan
    for (m, r), g in res.groupby(["method", "reference"]):
        res.loc[g.index, "p_adj_BH"] = bh(g.p.values)
    res.to_csv(os.path.join(outdir, "control_summary.csv"), index=False)
    cs = d[d.arm != "BASE"].groupby("arm")[["n_windows", "n_segments", "n_nonoverlapping", "n_activities",
                                             "hr_mean", "hr_sd", "mean_gap_to_test_s"]].mean()
    cs.to_csv(os.path.join(outdir, "control_calibration_set_properties.csv"))
    txt = "\n".join(lines) + "\n\n" + res.round(4).to_string(index=False) + "\n\n" + cs.round(2).to_string()
    open(os.path.join(outdir, "control_summary.txt"), "w").write(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--methods", nargs="+", default=["AFP"])
    ap.add_argument("--pers-epochs", type=int, default=50)
    ap.add_argument("--config-seed", type=int, default=42)
    ap.add_argument("--subjects", nargs="+", default=None)
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    C.OUTPUT_ROOT = os.path.abspath(a.results); C.SEED = a.config_seed
    outdir = os.path.join(C.OUTPUT_ROOT, "revision", "control"); os.makedirs(outdir, exist_ok=True)
    if not a.summary_only:
        for s in (a.subjects or C.SUBJECTS):
            run_subject(s, a.methods, a.pers_epochs, outdir)
    summarize(outdir, a.methods)


if __name__ == "__main__":
    main()
