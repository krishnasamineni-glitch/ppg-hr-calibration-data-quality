"""
schedule_robustness.py
======================
How much of the distributed-calibration advantage depends on the particular
block placement?

At C = 300 s the distributed protocol uses all ten candidate blocks, so its
calibration set is fixed by the *positions* of those blocks, not by their order.
This script therefore re-draws the positions at random inside the calibration
region and repeats the primary comparison.

For every subject, at C = 300 s, FP32, operator AFP:
    contiguous            the first 300 s (the manuscript's contiguous arm)
    distributed_paper     ten evenly spaced blocks (the manuscript's arm)
    distributed_random_k  ten random non-overlapping 30 s blocks, k = 1..N
    BASE                  no personalization, for reference

Everything else - base model, test windows, operator, epochs - is unchanged,
and the test set is the same for every arm by construction.

    python schedule_robustness.py --n-schedules 30 --results "<results folder>"

Resumable: a subject whose CSV already exists is skipped.
"""
import os, sys, json, time, argparse
import numpy as np, pandas as pd, tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from ppgp import data as D
from ppgp import personalize as P

GUARD = C.WIN_SEC


def random_block_starts(rng, cal_end, n_blocks=10, block=30.0, tries=2000):
    """n_blocks non-overlapping block starts drawn uniformly in [0, cal_end-block]."""
    hi = cal_end - block
    for _ in range(tries):
        s = np.sort(rng.uniform(0.0, hi, n_blocks))
        if np.all(np.diff(s) >= block):
            return s
    # fall back: jittered even spacing, still non-overlapping
    base = np.linspace(0.0, hi, n_blocks)
    gap = base[1] - base[0] - block
    return base + rng.uniform(0.0, max(gap, 0.0), n_blocks)


def split_from_starts(t0, starts, cal_end, block=30.0):
    t1 = t0 + C.WIN_SEC
    cal = []
    for s in starts:
        cal.extend(np.where((t0 >= s) & (t1 <= s + block))[0])
    cal = np.array(sorted(set(cal)), int)
    test = np.where(t0 >= cal_end + GUARD)[0]
    return cal, test


def agreement(y_true, y_pred):
    d = y_pred - y_true
    bias, sd = float(d.mean()), float(d.std(ddof=1))
    return dict(mae=float(np.abs(d).mean()), bias=bias,
                loa_low=bias - 1.96 * sd, loa_high=bias + 1.96 * sd,
                loa_width=2 * 1.96 * sd, within5=float((np.abs(d) < 5).mean() * 100.0))


def run_subject(subj, n_sched, calib_sec, pers_epochs, outdir, seed):
    out = os.path.join(outdir, f"schedule_{subj}.csv")
    if os.path.exists(out):
        print(f"[skip] {subj} already done"); return out
    fd = os.path.join(C.OUTPUT_ROOT, "folds", f"fold_{subj}")
    norm = np.load(os.path.join(fd, "norm.npz"))
    X, y, act, t0 = D.load_subject_windows(subj)
    X = D.normalise(X, norm["mean"], norm["std"])
    total = float((t0 + C.WIN_SEC)[-1])
    cal_end = C.CAL_FRACTION * total
    n_blocks = int(round(calib_sec / C.BLOCK_SEC))
    rng = np.random.default_rng(seed + int(subj[1:]))

    arms = []
    cal_ch, test = P.make_split(t0, "chrono", calib_sec, calib_sec)
    arms.append(("contiguous", -1, cal_ch))
    cal_sp, _ = P.make_split(t0, "spread", calib_sec, calib_sec)
    arms.append(("distributed_paper", 0, cal_sp))
    for k in range(1, n_sched + 1):
        starts = random_block_starts(rng, cal_end, n_blocks, C.BLOCK_SEC)
        cal_k, _ = split_from_starts(t0, starts, cal_end, C.BLOCK_SEC)
        arms.append((f"distributed_random", k, cal_k))

    rows = []
    base = tf.keras.models.load_model(os.path.join(fd, "base_model.keras"))
    # BASE reference, once
    pred = base.predict(X[test], batch_size=256, verbose=0).reshape(-1)
    rows.append(dict(subject=subj, arm="BASE", schedule=-1, n_calib_windows=0,
                     n_calib_activities=0, **agreement(y[test], pred)))
    print(f"  {subj} BASE MAE={rows[-1]['mae']:.3f}", flush=True)

    for arm, k, cal in arms:
        if len(cal) == 0:
            print(f"  {subj} {arm} {k}: empty calibration set, skipped"); continue
        tf.keras.utils.set_random_seed(C.SEED)
        t = time.time()
        m, n_upd, _ = P.personalize(base, "AFP", X[cal], y[cal], pers_epochs)
        pred = m.predict(X[test], batch_size=256, verbose=0).reshape(-1)
        a = agreement(y[test], pred)
        rows.append(dict(subject=subj, arm=arm, schedule=k, n_calib_windows=len(cal),
                         n_calib_activities=len(set(int(v) for v in act[cal] if v >= 0)), **a))
        print(f"  {subj} {arm:18s} k={k:3d} MAE={a['mae']:6.3f} bias={a['bias']:+6.2f} "
              f"LoA={a['loa_width']:5.1f} ({time.time()-t:.0f}s)", flush=True)
        del m
        tf.keras.backend.clear_session()
        base = tf.keras.models.load_model(os.path.join(fd, "base_model.keras"))

    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def summarize(outdir, n_sched):
    files = [os.path.join(outdir, f) for f in os.listdir(outdir) if f.startswith("schedule_S")]
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d.to_csv(os.path.join(outdir, "schedule_robustness_all.csv"), index=False)

    def arm_mae(arm, k=None):
        s = d[d.arm == arm] if k is None else d[(d.arm == arm) & (d.schedule == k)]
        return s.set_index("subject").mae

    cont = arm_mae("contiguous")
    subs = sorted(cont.index, key=lambda s: int(s[1:]))
    rows = []
    for k in range(1, n_sched + 1):
        m = arm_mae("distributed_random", k).reindex(subs)
        imp = (cont.reindex(subs) - m)
        rows.append(dict(schedule=k, mean_mae=float(m.mean()),
                         mean_improvement=float(imp.mean()),
                         rel_improvement_pct=float(100 * imp.mean() / cont.reindex(subs).mean()),
                         subjects_improved=int((imp > 0).sum()),
                         mean_bias=float(d[(d.arm=="distributed_random")&(d.schedule==k)].bias.mean()),
                         mean_loa_width=float(d[(d.arm=="distributed_random")&(d.schedule==k)].loa_width.mean())))
    per_sched = pd.DataFrame(rows)
    per_sched.to_csv(os.path.join(outdir, "schedule_robustness_per_schedule.csv"), index=False)

    paper = arm_mae("distributed_paper", 0).reindex(subs)
    # subject-cluster bootstrap of the mean improvement, pooled over random schedules
    rand = d[d.arm == "distributed_random"].groupby("subject").mae.mean().reindex(subs)
    imp = (cont.reindex(subs) - rand).values
    rng = np.random.default_rng(0)
    boot = [np.mean(rng.choice(imp, size=len(imp), replace=True)) for _ in range(10000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])

    lines = []
    lines.append(f"subjects                                   : {len(subs)}")
    lines.append(f"random schedules per subject               : {n_sched}")
    lines.append(f"contiguous AFP, mean MAE                   : {cont.mean():.3f} bpm")
    lines.append(f"distributed AFP (paper schedule), mean MAE : {paper.mean():.3f} bpm")
    lines.append(f"distributed AFP (random schedules), mean   : {rand.mean():.3f} bpm "
                 f"[per-schedule range {per_sched.mean_mae.min():.3f} - {per_sched.mean_mae.max():.3f}]")
    lines.append(f"mean improvement over contiguous           : {imp.mean():.3f} bpm "
                 f"({100*imp.mean()/cont.mean():.1f} %), subject-cluster 95% CI [{lo:.3f}, {hi:.3f}] bpm")
    lines.append(f"schedules whose mean beats contiguous      : "
                 f"{int((per_sched.mean_improvement > 0).sum())} of {n_sched}")
    win = d[d.arm=="distributed_random"].merge(cont.rename("cont"), on="subject")
    lines.append(f"subject-by-schedule pairs where distributed wins : "
                 f"{int((win.mae < win.cont).sum())} of {len(win)} "
                 f"({100*(win.mae < win.cont).mean():.1f} %)")
    lines.append(f"bias across schedules                      : mean {per_sched.mean_bias.mean():+.3f} bpm, "
                 f"range [{per_sched.mean_bias.min():+.3f}, {per_sched.mean_bias.max():+.3f}]")
    lines.append(f"LoA width across schedules                 : mean {per_sched.mean_loa_width.mean():.2f} bpm, "
                 f"range [{per_sched.mean_loa_width.min():.2f}, {per_sched.mean_loa_width.max():.2f}]")
    txt = "\n".join(lines)
    open(os.path.join(outdir, "schedule_robustness_summary.txt"), "w").write(txt + "\n")
    print("\n" + txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-schedules", type=int, default=30)
    ap.add_argument("--calib", type=int, default=300)
    ap.add_argument("--pers-epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--results", default=None, help="results folder that holds folds/ and processed/")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--subjects", nargs="+", default=None,
                    help="only these subjects (default: all fifteen)")
    ap.add_argument("--outdir", default=None, help="output folder (default <results>/robustness)")
    a = ap.parse_args()
    if a.results:
        C.OUTPUT_ROOT = os.path.abspath(a.results)
    outdir = a.outdir or os.path.join(C.OUTPUT_ROOT, "robustness")
    os.makedirs(outdir, exist_ok=True)
    print(f"results folder : {C.OUTPUT_ROOT}")
    print(f"output folder  : {outdir}")
    if not a.summary_only:
        for s in (a.subjects or C.SUBJECTS):
            run_subject(s, a.n_schedules, a.calib, a.pers_epochs, outdir, a.seed)
    summarize(outdir, a.n_schedules)


if __name__ == "__main__":
    main()
