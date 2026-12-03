"""
recency_vs_resemblance.py   (post hoc experiment R, defined 26 Nov 2026 after the control arms were known)
=====================================================================================================
The eight control arms showed that every poor calibration arm was BOTH early in the recording AND low in heart
rate relative to the test region, and every good arm was BOTH late AND close in heart rate.  Recency and
heart-rate resemblance were therefore confounded.  This experiment fills the missing cells of a 2 x 2 design:

                            HR resembles test region        HR far below test region
    early in recording      early_hrmatched (NEW)           contiguous_early (main arm, re-run)
    late in recording       contiguous_late (re-run)        late_hrlow (NEW)

plus two further arms:
    early_active         NON-oracle: earliest 300 s block whose mean HR is at least the median HR of the whole
                         calibration region.  Uses calibration-region labels only, which an enrollment with a
                         reference sensor has.  This is the deployable version of "resemble later use".
    dist_early_hrmatched ten 30 s blocks drawn from the first half of the calibration region whose mean HR is
                         closest to the test-region mean HR (oracle).

"Oracle" arms select the block with the mean reference HR of the TEST region.  They are a mechanism probe,
not a deployable protocol, and are labelled as such.  All arms: 300 s, AFP, saved base models, same test region.
Runs about 20 min per seed on CPU.

    python recency_vs_resemblance.py --results <WORK_ROOT>\\seed42
    python recency_vs_resemblance.py --results <WORK_ROOT>\\seed1   --config-seed 1000
    python recency_vs_resemblance.py --results <WORK_ROOT>\\seed123 --config-seed 123000
Output (in <results>\\revision\\recency): recency_S*.csv, recency_all.csv, recency_summary.csv/txt
"""
import os, sys, argparse
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import calib_sets as S

CALIB = 300
EARLY_FRACTION = 0.5          # "early" = block lies inside the first half of the calibration region
LATE_WINDOW = 1500.0          # "late"  = block lies inside the last 1500 s (25 min) of the calibration region


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n); run = 1.0
    for rank, i in zip(range(n, 0, -1), o[::-1]):
        run = min(run, p[i] * n / rank); q[i] = run
    return q


def _block(t0, t1, s, length):
    return np.where((t0 >= s) & (t1 <= s + length))[0]


def _scan(t0, t1, y, smin, smax, step=10.0):
    """All 300 s blocks with start in [smin, smax]: list of (start, idx, mean HR)."""
    out = []
    for s in np.arange(smin, smax + 1e-6, step):
        idx = _block(t0, t1, s, CALIB)
        if len(idx) >= 100:
            out.append((float(s), idx, float(np.mean(y[idx]))))
    return out


def early_hrmatched(t0, y, hr_test):
    t1, total, cal_end, _ = S.geometry(t0)
    cands = _scan(t0, t1, y, 0.0, EARLY_FRACTION * cal_end - CALIB)
    return min(cands, key=lambda c: abs(c[2] - hr_test))[1]


def late_hrlow(t0, y, hr_test):
    t1, total, cal_end, _ = S.geometry(t0)
    cands = _scan(t0, t1, y, max(0.0, cal_end - LATE_WINDOW), cal_end - CALIB)
    return min(cands, key=lambda c: c[2])[1]          # lowest mean HR among the late blocks


def early_active(t0, y):
    """Earliest 300 s block whose mean HR >= median HR of the calibration region (no test labels used)."""
    t1, total, cal_end, _ = S.geometry(t0)
    cal_idx = np.where(t1 <= cal_end)[0]
    med = float(np.median(y[cal_idx]))
    for s, idx, hr in _scan(t0, t1, y, 0.0, cal_end - CALIB):
        if hr >= med:
            return idx
    return _scan(t0, t1, y, 0.0, cal_end - CALIB)[-1][1]


def dist_early_hrmatched(t0, y, hr_test, n_blocks=10):
    """Greedy: from 30 s candidate blocks in the first half of the calibration region, pick the ten whose running
    mean HR stays closest to hr_test. Candidates do not overlap."""
    t1, total, cal_end, _ = S.geometry(t0)
    starts = np.arange(0.0, EARLY_FRACTION * cal_end - C.BLOCK_SEC + 1e-6, C.BLOCK_SEC)
    cands = [(s, _block(t0, t1, s, C.BLOCK_SEC)) for s in starts]
    cands = [(s, i, float(np.mean(y[i]))) for s, i in cands if len(i) >= 8]
    chosen, used = [], set()
    for _ in range(min(n_blocks, len(cands))):
        best = None
        for k, (s, i, hr) in enumerate(cands):
            if k in used: continue
            trial = chosen + [i]
            m = float(np.mean(np.concatenate([y[j] for j in trial])))
            if best is None or abs(m - hr_test) < best[0]:
                best = (abs(m - hr_test), k)
        used.add(best[1]); chosen.append(cands[best[1]][1])
    return np.array(sorted(set(np.concatenate(chosen))), int)


def run_subject(subj, pers_epochs, outdir):
    import tensorflow as tf
    from ppgp import data as D
    from ppgp import personalize as P
    out = os.path.join(outdir, f"recency_{subj}.csv")
    if os.path.exists(out):
        print(f"[skip] {subj}"); return
    fd = os.path.join(C.OUTPUT_ROOT, "folds", f"fold_{subj}")
    norm = np.load(os.path.join(fd, "norm.npz"))
    X, y, act, t0 = D.load_subject_windows(subj)
    X = D.normalise(X, norm["mean"], norm["std"])
    t1, total, cal_end, test = S.geometry(t0)
    hr_test = float(np.mean(y[test]))
    arms = {
        "contiguous_early": S.contiguous_early(t0),
        "contiguous_late": S.contiguous_late(t0),
        "early_hrmatched": early_hrmatched(t0, y, hr_test),
        "late_hrlow": late_hrlow(t0, y, hr_test),
        "early_active": early_active(t0, y),
        "dist_early_hrmatched": dist_early_hrmatched(t0, y, hr_test),
    }
    base = tf.keras.models.load_model(os.path.join(fd, "base_model.keras"))
    pred = base.predict(X[test], batch_size=256, verbose=0).reshape(-1)
    d = pred - y[test]
    rows = [dict(subject=subj, arm="BASE", method="BASE", mae=float(np.abs(d).mean()), bias=float(d.mean()),
                 hr_test=hr_test)]
    for arm, cal in arms.items():
        info = S.describe(t0, y, act, cal)
        info["hr_test"] = hr_test
        info["hr_gap"] = info["hr_mean"] - hr_test
        info["start_s"] = float(np.min(t0[cal]))
        tf.keras.utils.set_random_seed(C.SEED)
        m, n_upd, _ = P.personalize(base, "AFP", X[cal], y[cal], pers_epochs)
        pred = m.predict(X[test], batch_size=256, verbose=0).reshape(-1)
        d = pred - y[test]
        rows.append(dict(subject=subj, arm=arm, method="AFP", mae=float(np.abs(d).mean()), bias=float(d.mean()), **info))
        print(f"  {subj} {arm:22s} n={len(cal):3d} start={info['start_s']:6.0f}s act={info['n_activities']} "
              f"HRgap={info['hr_gap']:+6.1f} gap_to_test={info['mean_gap_to_test_s']/60:5.1f}min "
              f"MAE={rows[-1]['mae']:.3f} bias={rows[-1]['bias']:+.2f}", flush=True)
        del m; tf.keras.backend.clear_session()
        base = tf.keras.models.load_model(os.path.join(fd, "base_model.keras"))
    pd.DataFrame(rows).to_csv(out, index=False)


PAIRS = [  # (arm, reference, what the pair isolates)
    ("early_hrmatched", "contiguous_early", "same time (early), HR matched vs HR low  -> HR resemblance"),
    ("early_hrmatched", "contiguous_late", "HR matched both, early vs late           -> recency"),
    ("late_hrlow", "contiguous_late", "same time (late), HR low vs HR matched   -> HR resemblance"),
    ("late_hrlow", "contiguous_early", "HR low both, late vs early               -> recency"),
    ("early_active", "contiguous_early", "non-oracle early active block vs early rest block"),
    ("dist_early_hrmatched", "contiguous_early", "early distributed HR-matched vs early block"),
]


def summarize(outdir):
    files = [os.path.join(outdir, f) for f in os.listdir(outdir) if f.startswith("recency_S")]
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d.to_csv(os.path.join(outdir, "recency_all.csv"), index=False)
    sub = d[d.method == "AFP"].pivot(index="subject", columns="arm", values="mae")
    base = d[d.arm == "BASE"].set_index("subject").mae.reindex(sub.index)
    props = d[d.method == "AFP"].groupby("arm")[["n_windows", "n_segments", "n_activities", "hr_mean", "hr_gap",
                                                  "mean_gap_to_test_s", "start_s"]].mean()
    props["mae"] = sub.mean(); props["bias"] = d[d.method == "AFP"].groupby("arm").bias.mean()
    props["abs_hr_gap"] = d[d.method == "AFP"].groupby("arm").hr_gap.apply(lambda v: np.mean(np.abs(v)))
    lines = ["Arm properties (means over subjects) and AFP error; BASE %.3f bpm" % base.mean(),
             props.round(2).to_string(), ""]
    rows = []
    for arm, ref, what in PAIRS:
        diff = sub[ref] - sub[arm]            # positive = arm better than reference
        try: p = wilcoxon(diff).pvalue
        except ValueError: p = 1.0
        rows.append(dict(arm=arm, reference=ref, isolates=what, mean_mae=sub[arm].mean(), ref_mae=sub[ref].mean(),
                         mean_diff=diff.mean(), rel_reduction_pct=100 * diff.mean() / sub[ref].mean(),
                         subjects_better=int((diff > 0).sum()), n=len(diff), p=p))
    for arm in sub.columns:
        diff = base - sub[arm]
        try: p = wilcoxon(diff).pvalue
        except ValueError: p = 1.0
        rows.append(dict(arm=arm, reference="BASE", isolates="against the non-personalized model", mean_mae=sub[arm].mean(),
                         ref_mae=base.mean(), mean_diff=diff.mean(), rel_reduction_pct=100 * diff.mean() / base.mean(),
                         subjects_better=int((diff > 0).sum()), n=len(diff), p=p))
    res = pd.DataFrame(rows)
    res["p_adj_BH"] = np.nan
    fam = res.reference == "BASE"
    res.loc[~fam, "p_adj_BH"] = bh(res.loc[~fam, "p"].values)
    res.loc[fam, "p_adj_BH"] = bh(res.loc[fam, "p"].values)
    res.to_csv(os.path.join(outdir, "recency_summary.csv"), index=False)
    lines += [res.drop(columns="isolates").round(4).to_string(index=False), ""]
    for _, r in res[~fam].iterrows():
        lines.append(f"{r.arm:22s} vs {r.reference:18s}: {r.isolates}")
    # subject-level partial association, all arms pooled
    a = d[d.method == "AFP"].copy(); a["abs_gap"] = a.hr_gap.abs(); a["tgap_min"] = a.mean_gap_to_test_s / 60
    r1 = spearmanr(a.abs_gap, a.mae).statistic; r2 = spearmanr(a.tgap_min, a.mae).statistic
    r3 = spearmanr(a.abs_gap, a.tgap_min).statistic
    Xm = np.c_[np.ones(len(a)), a.abs_gap, a.tgap_min]; b = np.linalg.lstsq(Xm, a.mae.values, rcond=None)[0]
    lines += ["", f"Subject x arm level (n={len(a)}): Spearman MAE~|HR gap| {r1:.2f}, MAE~time gap {r2:.2f}, |HR gap|~time gap {r3:.2f}",
              f"OLS MAE = {b[0]:.2f} + {b[1]:.3f}*|HR gap bpm| + {b[2]:.3f}*time gap min"]
    txt = "\n".join(lines)
    open(os.path.join(outdir, "recency_summary.txt"), "w").write(txt + "\n"); print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--pers-epochs", type=int, default=50)
    ap.add_argument("--config-seed", type=int, default=42)
    ap.add_argument("--subjects", nargs="+", default=None)
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    C.OUTPUT_ROOT = os.path.abspath(a.results); C.SEED = a.config_seed
    outdir = os.path.join(C.OUTPUT_ROOT, "revision", "recency"); os.makedirs(outdir, exist_ok=True)
    if not a.summary_only:
        for s in (a.subjects or C.SUBJECTS):
            run_subject(s, a.pers_epochs, outdir)
    summarize(outdir)


if __name__ == "__main__":
    main()
