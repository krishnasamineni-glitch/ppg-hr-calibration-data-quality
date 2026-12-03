"""
afp_diagnostics.py   (answers: Reviewer 3 comment 6)
====================================================
(1) Calibration loss and test-region MAE against the adaptation epoch, for both protocols.
(2) Regularised AFP variants:
        AFP         the manuscript's operator (reference)
        AFP_L2      penalty  lam * sum((v - v0)^2)  pulling gamma/beta/bias towards the base values
        AFP_clip    projection of every updated value to  v0 +/- r  after each step
        AFP_valsel  20 % of the calibration windows (the LAST ones, by time) are held out and the epoch with the
                    lowest held-out calibration MAE is used (a calibration-only selection rule)
Uses the saved base models. No base-model retraining. Budget 300 s, FP32.

    python afp_diagnostics.py --results <WORK_ROOT>\\seed42
    python afp_diagnostics.py --results <WORK_ROOT>\\seed42 --subjects S5 S8      (quick test)
Output (in <results>\\revision\\afp): afp_S*.csv (epoch curves), afp_all.csv, afp_final.csv, afp_summary.txt
About 15 to 30 min per subject on CPU with --test-every 5.
"""
import os, sys, argparse, time
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import calib_sets as S

VARIANTS = [("AFP", None), ("AFP_L2", 1e-2), ("AFP_L2", 1e-1), ("AFP_L2", 1.0),
            ("AFP_clip", 0.05), ("AFP_clip", 0.10), ("AFP_clip", 0.20), ("AFP_valsel", None)]


def train_variant(base, X_cal, y_cal, X_test, y_test, variant, param, epochs, lr, test_every, seed=0):
    import tensorflow as tf
    from ppgp import model as M
    from ppgp import personalize as P
    m = M.clone(base)
    tvars = P._select_vars(m, "AFP")
    v0 = [tf.constant(v.numpy()) for v in tvars]
    opt = tf.keras.optimizers.Adam(lr)
    loss_fn = tf.keras.losses.MeanAbsoluteError()
    Xtr, ytr, Xva, yva = X_cal, y_cal, None, None
    if variant == "AFP_valsel":
        k = int(round(0.8 * len(X_cal)))
        Xtr, ytr, Xva, yva = X_cal[:k], y_cal[:k], X_cal[k:], y_cal[k:]
    Xc, yc = tf.constant(Xtr), tf.constant(ytr.reshape(-1, 1))
    n = len(Xtr); rng = np.random.default_rng(seed); batch = 32

    @tf.function
    def step(xb, yb):
        with tf.GradientTape() as tape:
            loss = loss_fn(yb, m(xb, training=False))
            if variant == "AFP_L2":
                loss += param * tf.add_n([tf.reduce_sum(tf.square(v - w)) for v, w in zip(tvars, v0)])
        g = tape.gradient(loss, tvars)
        opt.apply_gradients(zip(g, tvars))
        if variant == "AFP_clip":
            for v, w in zip(tvars, v0):
                v.assign(tf.clip_by_value(v, w - param, w + param))
        return loss

    rows, best, best_w = [], (1e9, 0), None
    for ep in range(1, epochs + 1):
        perm = rng.permutation(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            step(tf.gather(Xc, idx), tf.gather(yc, idx))
        rec = dict(epoch=ep)
        if ep % test_every == 0 or ep in (1, epochs):
            rec["cal_mae"] = float(np.mean(np.abs(m.predict(Xtr, batch_size=256, verbose=0).reshape(-1) - ytr)))
            rec["test_mae"] = float(np.mean(np.abs(m.predict(X_test, batch_size=256, verbose=0).reshape(-1) - y_test)))
        if Xva is not None:
            vm = float(np.mean(np.abs(m.predict(Xva, batch_size=256, verbose=0).reshape(-1) - yva)))
            rec["val_mae"] = vm
            if vm < best[0]:
                best, best_w = (vm, ep), [v.numpy() for v in tvars]
        rows.append(rec)
    if variant == "AFP_valsel" and best_w is not None:
        for v, w in zip(tvars, best_w): v.assign(w)
        final = float(np.mean(np.abs(m.predict(X_test, batch_size=256, verbose=0).reshape(-1) - y_test)))
        rows.append(dict(epoch=-1, test_mae=final, selected_epoch=best[1]))
    return rows


def run_subject(subj, epochs, test_every, outdir):
    import tensorflow as tf
    from ppgp import data as D
    out = os.path.join(outdir, f"afp_{subj}.csv")
    if os.path.exists(out):
        print(f"[skip] {subj}"); return
    fd = os.path.join(C.OUTPUT_ROOT, "folds", f"fold_{subj}")
    norm = np.load(os.path.join(fd, "norm.npz"))
    X, y, act, t0 = D.load_subject_windows(subj)
    X = D.normalise(X, norm["mean"], norm["std"])
    t1, total, cal_end, test = S.geometry(t0)
    base = tf.keras.models.load_model(os.path.join(fd, "base_model.keras"))
    sets = {"contiguous": S.contiguous_early(t0), "distributed": S.distributed_paper(t0)}
    rows = []
    for proto, cal in sets.items():
        for variant, param in VARIANTS:
            tf.keras.utils.set_random_seed(C.SEED)
            t = time.time()
            res = train_variant(base, X[cal], y[cal], X[test], y[test], variant, param, epochs,
                                C.PERS_LR["AFP"], test_every)
            for r in res:
                rows.append(dict(subject=subj, protocol=proto, variant=variant, param=param, **r))
            fin = [r for r in res if r.get("test_mae") is not None][-1]["test_mae"]
            print(f"  {subj} {proto:11s} {variant:10s} param={param}  final test MAE {fin:.3f} ({time.time()-t:.0f}s)", flush=True)
            tf.keras.backend.clear_session()
            base = tf.keras.models.load_model(os.path.join(fd, "base_model.keras"))
    pd.DataFrame(rows).to_csv(out, index=False)


def summarize(outdir, epochs):
    files = [os.path.join(outdir, f) for f in os.listdir(outdir) if f.startswith("afp_S")]
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d.to_csv(os.path.join(outdir, "afp_all.csv"), index=False)
    d["param"] = d["param"].fillna(-1)
    fin = d[(d.epoch == epochs) | (d.epoch == -1)].copy()
    # AFP_valsel final row has epoch -1; the others use the last epoch
    fin = fin[~((fin.variant == "AFP_valsel") & (fin.epoch != -1))]
    g = fin.groupby(["variant", "param", "protocol"]).test_mae.mean().unstack("protocol")
    g["reduction_pct"] = 100 * (g["contiguous"] - g["distributed"]) / g["contiguous"]
    g.to_csv(os.path.join(outdir, "afp_final.csv"))
    curve = d[(d.variant == "AFP") & d.test_mae.notna() & (d.epoch > 0)].groupby(["protocol", "epoch"])[["cal_mae", "test_mae"]].mean()
    curve.to_csv(os.path.join(outdir, "afp_epoch_curve_mean.csv"))
    txt = "Final test-region MAE (bpm), mean over subjects\n" + g.round(3).to_string() + \
          "\n\nMean epoch curve of plain AFP\n" + curve.round(3).to_string()
    open(os.path.join(outdir, "afp_summary.txt"), "w").write(txt + "\n"); print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--test-every", type=int, default=5)
    ap.add_argument("--config-seed", type=int, default=42)
    ap.add_argument("--subjects", nargs="+", default=None)
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    C.OUTPUT_ROOT = os.path.abspath(a.results); C.SEED = a.config_seed
    outdir = os.path.join(C.OUTPUT_ROOT, "revision", "afp"); os.makedirs(outdir, exist_ok=True)
    if not a.summary_only:
        for s in (a.subjects or C.SUBJECTS):
            run_subject(s, a.epochs, a.test_every, outdir)
    summarize(outdir, a.epochs)


if __name__ == "__main__":
    main()
