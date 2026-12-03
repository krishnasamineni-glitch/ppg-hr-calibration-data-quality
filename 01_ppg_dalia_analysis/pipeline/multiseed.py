"""
multiseed.py
============
Seed robustness of the primary comparison (BASE, contiguous AFP, distributed
AFP at C = 300 s, FP32).

Two stages, because two different sources of randomness matter:

  --stage personalize   (fast, ~30 min)
      The base models are kept and only the personalization step is repeated
      with a different mini-batch ordering seed.  This isolates the variance
      contributed by the calibration optimizer.

  --stage full          (slow, several hours per seed)
      The whole leave-one-subject-out base training is repeated with a new
      seed, into its own results folder, and the three arms are then evaluated
      on those models.  This is the variance a reviewer normally means.
      Resumable: finished folds are skipped.

  --stage report        aggregate whatever has been produced so far.

    python multiseed.py --stage personalize --seeds 1 2 3 4 5 --results "<results>"
    python multiseed.py --stage full        --seeds 1 2 3     --results "<results>"
    python multiseed.py --stage report      --seeds 1 2 3     --results "<results>"
"""
import os, sys, json, time, argparse
import numpy as np, pandas as pd, tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from ppgp import data as D
from ppgp import personalize as P

ARMS = [("BASE", None), ("AFP", "chrono"), ("AFP", "spread")]


def agreement(y_true, y_pred):
    d = y_pred - y_true
    bias, sd = float(d.mean()), float(d.std(ddof=1))
    return dict(mae=float(np.abs(d).mean()), bias=bias, loa_width=2 * 1.96 * sd,
                within5=float((np.abs(d) < 5).mean() * 100.0))


def evaluate_seed(seed, results_root, calib, pers_epochs, tag, outdir):
    """Run the three arms for every subject against the base models in results_root."""
    out = os.path.join(outdir, f"seed_{tag}_{seed}.csv")
    if os.path.exists(out):
        print(f"[skip] {out} exists"); return out
    rows = []
    for subj in C.SUBJECTS:
        fd = os.path.join(results_root, "folds", f"fold_{subj}")
        if not os.path.exists(os.path.join(fd, "base_model.keras")):
            print(f"  {subj}: no base model in {results_root}, skipped"); continue
        norm = np.load(os.path.join(fd, "norm.npz"))
        X, y, act, t0 = D.load_subject_windows(subj)
        X = D.normalise(X, norm["mean"], norm["std"])
        base = tf.keras.models.load_model(os.path.join(fd, "base_model.keras"))
        for method, protocol in ARMS:
            if method == "BASE":
                cal, test = P.make_split(t0, "spread", calib, calib)
                pred = base.predict(X[test], batch_size=256, verbose=0).reshape(-1)
                rows.append(dict(seed=seed, stage=tag, subject=subj, arm="BASE",
                                 **agreement(y[test], pred)))
            else:
                cal, test = P.make_split(t0, protocol, calib, calib)
                tf.keras.utils.set_random_seed(C.SEED + seed)
                m = P.M.clone(base)
                m, _ = P.supervised_update(m, "AFP", X[cal], y[cal], pers_epochs,
                                           C.PERS_LR["AFP"], seed=seed)
                pred = m.predict(X[test], batch_size=256, verbose=0).reshape(-1)
                rows.append(dict(seed=seed, stage=tag, subject=subj,
                                 arm=f"AFP_{protocol}", **agreement(y[test], pred)))
                del m
            print(f"  seed {seed} {subj} {rows[-1]['arm']:13s} MAE={rows[-1]['mae']:.3f}", flush=True)
        tf.keras.backend.clear_session()
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def train_seed(seed, root, cfg):
    """Full LOSO retraining with a different seed, into its own results folder."""
    import shutil
    os.makedirs(root, exist_ok=True)
    src_proc = os.path.join(C.OUTPUT_ROOT, "processed")
    dst_proc = os.path.join(root, "processed")
    if not os.path.exists(dst_proc):
        os.makedirs(dst_proc, exist_ok=True)
        for f in os.listdir(src_proc):           # reuse the prepared windows
            shutil.copy(os.path.join(src_proc, f), os.path.join(dst_proc, f))
    old_root, old_seed = C.OUTPUT_ROOT, C.SEED
    C.OUTPUT_ROOT, C.SEED = root, old_seed + 1000 * seed
    from ppgp import train as T
    T.train_all(cfg["n_folds"], cfg["epochs"], cfg["batch"], cfg["patience"])
    C.OUTPUT_ROOT, C.SEED = old_root, old_seed


def report(outdir, seeds):
    files = [os.path.join(outdir, f) for f in os.listdir(outdir)
             if f.startswith("seed_") and f.endswith(".csv")]
    if not files:
        print("nothing to report yet"); return
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d.to_csv(os.path.join(outdir, "multiseed_all.csv"), index=False)
    lines = []
    for stage, ds in d.groupby("stage"):
        lines.append(f"\n=== stage: {stage} ===")
        per = ds.groupby(["seed", "arm"]).mae.mean().unstack()
        lines.append(per.round(3).to_string())
        lines.append("")
        for arm in per.columns:
            v = per[arm].values
            lines.append(f"  {arm:14s} mean {v.mean():.3f} bpm, SD {v.std(ddof=1) if len(v)>1 else 0:.3f}, "
                         f"range [{v.min():.3f}, {v.max():.3f}] over {len(v)} seeds")
        if {"AFP_chrono", "AFP_spread"} <= set(per.columns):
            diff = per["AFP_chrono"] - per["AFP_spread"]
            lines.append(f"  protocol contrast (chrono - spread): mean {diff.mean():.3f} bpm, "
                         f"SD {diff.std(ddof=1) if len(diff)>1 else 0:.3f}, "
                         f"range [{diff.min():.3f}, {diff.max():.3f}]; "
                         f"positive in {int((diff>0).sum())} of {len(diff)} seeds")
    txt = "\n".join(lines)
    open(os.path.join(outdir, "multiseed_summary.txt"), "w").write(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="personalize", choices=["personalize", "full", "report"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--calib", type=int, default=300)
    ap.add_argument("--pers-epochs", type=int, default=50)
    ap.add_argument("--results", default=None)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--subjects", nargs="+", default=None)
    a = ap.parse_args()
    if a.results:
        C.OUTPUT_ROOT = os.path.abspath(a.results)
    outdir = a.outdir or os.path.join(C.OUTPUT_ROOT, "robustness")
    if a.subjects: C.SUBJECTS = a.subjects
    os.makedirs(outdir, exist_ok=True)
    print(f"results folder : {C.OUTPUT_ROOT}\noutput folder  : {outdir}\nstage          : {a.stage}")

    if a.stage == "personalize":
        for s in a.seeds:
            evaluate_seed(s, C.OUTPUT_ROOT, a.calib, a.pers_epochs, "personalize", outdir)
        report(outdir, a.seeds)
    elif a.stage == "full":
        cfg = dict(C.RUN_MODES["full"])
        for s in a.seeds:
            root = os.path.join(os.path.dirname(C.OUTPUT_ROOT), f"paper2 results seed{s}")
            print(f"\n--- seed {s}: training into {root} ---", flush=True)
            train_seed(s, root, cfg)
            evaluate_seed(s, root, a.calib, a.pers_epochs, "full", outdir)
        report(outdir, a.seeds)
    else:
        report(outdir, a.seeds)


if __name__ == "__main__":
    main()
