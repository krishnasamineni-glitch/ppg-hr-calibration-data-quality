"""
linear_baseline.py   (answers: Reviewer 1 comment 1, ablation with a simpler linear or spectral baseline)
=========================================================================================================
Replaces the residual CNN by a ridge regression on log-spectral features (PPG and acceleration magnitude, 0.5-4 Hz,
8 s windows) and repeats the protocol contrast with two calibration operators:
    OFFSET   subtract the mean calibration error (the same operator as in the study)
    RIDGE_FT ridge re-fit on the calibration windows with a prior towards the base weights (linear analogue of AFP)
Same LOSO folds, validation subject, test region and calibration sets as the main study. NumPy only, no TensorFlow,
runs in about a minute.

    python linear_baseline.py --results <WORK_ROOT>\\seed42
Output (in <results>\\revision\\linear): linear_baseline.csv (per subject), linear_summary.txt
"""
import os, sys, argparse
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import calib_sets as S

FS = C.FS
FREQ = np.fft.rfftfreq(C.WIN_LEN, 1.0 / FS)
BAND = (FREQ >= 0.5) & (FREQ <= 4.0)


def features(X):
    w = np.hanning(C.WIN_LEN)[None, :, None]
    sp = np.abs(np.fft.rfft((X - X.mean(1, keepdims=True)) * w, axis=1)) ** 2   # (N, F, 4)
    ppg = sp[:, BAND, 0]
    acc = sp[:, BAND, 1:].sum(2)
    f = np.concatenate([np.log1p(ppg / (ppg.sum(1, keepdims=True) + 1e-9) * 100),
                        np.log1p(acc / (acc.sum(1, keepdims=True) + 1e-9) * 100)], axis=1)
    return f.astype(np.float64)


def ridge(F, y, lam, w0=None, b0=None):
    n, d = F.shape
    A = np.hstack([F, np.ones((n, 1))])
    P = np.eye(d + 1) * lam; P[-1, -1] = 1e-6
    prior = np.zeros(d + 1) if w0 is None else np.append(w0, b0)
    w = np.linalg.solve(A.T @ A + P, A.T @ y + P @ prior)
    return w[:-1], w[-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True)
    ap.add_argument("--lam-grid", type=float, nargs="+", default=[1, 10, 100, 1000])
    ap.add_argument("--lam-ft", type=float, default=100.0)
    a = ap.parse_args()
    C.OUTPUT_ROOT = os.path.abspath(a.results)
    from ppgp import data as D
    out = os.path.join(C.OUTPUT_ROOT, "revision", "linear"); os.makedirs(out, exist_ok=True)
    feats, ys, acts, t0s = {}, {}, {}, {}
    for s in C.SUBJECTS:
        X, y, act, t0 = D.load_subject_windows(s)
        feats[s], ys[s], acts[s], t0s[s] = features(X), y.astype(np.float64), act, t0
    rows = []
    for k, s in enumerate(C.SUBJECTS):
        val = C.SUBJECTS[(k + 1) % len(C.SUBJECTS)]
        train = [q for q in C.SUBJECTS if q not in (s, val)]
        F = np.concatenate([feats[q] for q in train]); y = np.concatenate([ys[q] for q in train])
        mu, sd = F.mean(0), F.std(0) + 1e-9
        Z = lambda f: (f - mu) / sd
        best = min(a.lam_grid, key=lambda lam: np.mean(np.abs(
            Z(feats[val]) @ ridge(Z(F), y, lam)[0] + ridge(Z(F), y, lam)[1] - ys[val])))
        w, b = ridge(Z(F), y, best)
        t0 = t0s[s]; t1, total, cal_end, test = S.geometry(t0)
        Zs = Z(feats[s])
        base_pred = Zs[test] @ w + b
        rows.append(dict(subject=s, protocol="none", method="BASE", mae=float(np.mean(np.abs(base_pred - ys[s][test]))), lam=best))
        for proto, cal in (("contiguous", S.contiguous_early(t0)), ("distributed", S.distributed_paper(t0))):
            resid = ys[s][cal] - (Zs[cal] @ w + b)
            p_off = base_pred + resid.mean()
            w2, b2 = ridge(Zs[cal], ys[s][cal], a.lam_ft, w, b)
            p_ft = Zs[test] @ w2 + b2
            for name, p in (("OFFSET", p_off), ("RIDGE_FT", p_ft)):
                rows.append(dict(subject=s, protocol=proto, method=name, mae=float(np.mean(np.abs(p - ys[s][test]))), lam=best))
        print(f"{s}: BASE {rows[-5]['mae']:.2f}", flush=True)
    d = pd.DataFrame(rows); d.to_csv(os.path.join(out, "linear_baseline.csv"), index=False)
    lines = [f"BASE (ridge on spectral features) mean MAE {d[d.method=='BASE'].mae.mean():.3f} bpm"]
    for m in ("OFFSET", "RIDGE_FT"):
        c = d[(d.method == m) & (d.protocol == "contiguous")].set_index("subject").mae
        s_ = d[(d.method == m) & (d.protocol == "distributed")].set_index("subject").mae
        diff = c - s_
        try: p = wilcoxon(diff).pvalue
        except ValueError: p = float("nan")
        lines.append(f"{m:9s} contiguous {c.mean():.3f}  distributed {s_.mean():.3f}  reduction {100*diff.mean()/c.mean():.1f} %  "
                     f"better {int((diff>0).sum())}/15  Wilcoxon p {p:.4f}")
    open(os.path.join(out, "linear_summary.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    main()
