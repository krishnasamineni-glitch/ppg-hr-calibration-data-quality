"""
variant_pipeline.py   (answers: Reviewer 2 section 4 and Reviewer 3 comment 5A [causal filter];
                       Reviewer 1 comment 1, Reviewer 2 section 3 and Reviewer 3 section 4.1 [higher-capacity backbone];
                       Reviewer 3 section 4.2 [validation-subject sensitivity])
=================================================================================================================
Re-trains the 15 LOSO base models with ONE change and re-runs the personalisation, so the protocol contrast can be
compared with the main study. These runs need base-model training (about 5 to 30 h per run on the HPC machine).

    --causal          causal 4th-order Butterworth band-pass (sosfilt, state initialised to the first sample)
                      instead of the zero-phase filtfilt. Window targets are unchanged.
    --wide            higher-capacity residual CNN (widths 64/128/192/256, 128 head units, about 4x the parameters).
                      This is NOT a published architecture. For a published backbone, plug your own builder into
                      ppgp/model.py (keep the layer names bn_* and head_dense1/head_out).
    --val-offset -1   validation subject = previous subject in the list instead of the next one

Examples (one seed is enough for a sensitivity analysis):
    python variant_pipeline.py --tag causal  --causal   --work <WORK_ROOT>\\variants
    python variant_pipeline.py --tag wide    --wide     --work <WORK_ROOT>\\variants
    python variant_pipeline.py --tag valprev --val-offset -1 --work <WORK_ROOT>\\variants

Every run writes <work>\\<tag>\\folds\\fold_Sx\\predictions.csv (same format as the main study) and
<work>\\<tag>\\variant_summary.txt (BASE, OFFSET, AFP, FULL, both protocols, 300 s, with paired tests).
Resumable: finished folds are skipped.
"""
import os, sys, argparse, json
import numpy as np, pandas as pd
from scipy.signal import butter, sosfilt, sosfilt_zi
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C


def causal_bandpass(x, low, high, fs, order=4):
    sos = butter(order, [low / (0.5 * fs), high / (0.5 * fs)], btype="band", output="sos")
    x = np.asarray(x, np.float64)
    y, _ = sosfilt(sos, x, axis=0, zi=sosfilt_zi(sos) * x[0])
    return y.astype(np.float32)


def summarize(root, methods, calib):
    rows = []
    for s in C.SUBJECTS:
        p = os.path.join(root, "folds", f"fold_{s}", "predictions.csv")
        if os.path.exists(p):
            rows.append(pd.read_csv(p))
    d = pd.concat(rows, ignore_index=True)
    d = d[d.precision == "float"]
    d["ae"] = (d.y_pred - d.y_true).abs()
    def mae(method, proto):
        q = d[(d.method == method) & ((d.calib_sec == calib) | (method == "BASE"))]
        if method != "BASE": q = q[q.protocol == proto]
        else: q = q[q.protocol == proto]
        return q.groupby("subject").ae.mean()
    lines = [f"subjects: {d.subject.nunique()}"]
    base = mae("BASE", "chrono")
    lines.append(f"BASE mean MAE {base.mean():.3f} bpm")
    for m in methods:
        if m == "BASE": continue
        c, s = mae(m, "chrono"), mae(m, "spread")
        both = c.index.intersection(s.index)
        diff = c[both] - s[both]
        try: p = wilcoxon(diff).pvalue
        except ValueError: p = float("nan")
        lines.append(f"{m:8s} contiguous {c.mean():.3f}  distributed {s.mean():.3f}  reduction "
                     f"{100*diff.mean()/c[both].mean():.1f} %  better {int((diff>0).sum())}/{len(both)}  Wilcoxon p {p:.4f} (unadjusted)")
    txt = "\n".join(lines)
    open(os.path.join(root, "variant_summary.txt"), "w").write(txt + "\n"); print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--data", default=None, help="folder that contains S1..S15 (default: config.find_data_root())")
    ap.add_argument("--causal", action="store_true")
    ap.add_argument("--wide", action="store_true")
    ap.add_argument("--val-offset", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--calib", type=int, nargs="+", default=[300])
    ap.add_argument("--methods", nargs="+", default=["BASE", "OFFSET", "AFP", "FULL"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--pers-epochs", type=int, default=50)
    ap.add_argument("--n-folds", type=int, default=15)
    a = ap.parse_args()

    C.OUTPUT_ROOT = os.path.abspath(os.path.join(a.work, a.tag)); os.makedirs(C.OUTPUT_ROOT, exist_ok=True)
    C.SEED = a.seed
    if a.data: C.CANDIDATE_DATA_ROOTS.insert(0, a.data)
    if a.wide:
        C.MODEL_CFG = dict(widths=(64, 128, 192, 256), kernel=5, stem_kernel=7, dropout=0.10, head_units=128)
    from ppgp import data as D
    from ppgp import train as T
    from ppgp import personalize as P
    if a.causal:
        D.bandpass = causal_bandpass
    if a.val_offset != 1:
        def fold_subjects(test_idx, off=a.val_offset):
            test = C.SUBJECTS[test_idx]; val = C.SUBJECTS[(test_idx + off) % len(C.SUBJECTS)]
            return [s for s in C.SUBJECTS if s not in (test, val)], val, test
        T.fold_subjects = fold_subjects
    json.dump(vars(a), open(os.path.join(C.OUTPUT_ROOT, "variant_config.json"), "w"), indent=1)
    print("variant:", vars(a), flush=True)
    D.prepare_all(synthetic=False)
    T.train_all(a.n_folds, a.epochs, a.batch, a.patience)
    P.run_all(a.n_folds, a.calib, a.methods, ["chrono", "spread"], a.pers_epochs, False)
    summarize(C.OUTPUT_ROOT, a.methods, max(a.calib))


if __name__ == "__main__":
    main()
