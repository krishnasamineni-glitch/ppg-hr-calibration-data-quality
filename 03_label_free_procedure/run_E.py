"""
run_E.py - Study E: label-shift-aware personalization (pre-registered, see PREREGISTRATION_E.md).

For every held-out subject the trained fold model of Study C is loaded (the residual network is trained first if no
fold model exists, with the frozen Study C code), and the arms of e_common.py are fitted and scored on the scoring
region Z. The log is BLIND: it never prints an error value; results go only to the CSV files.

    python run_E.py --model resnet --dataset dalia --work C:\\PPG\\confirm --seed 42
    python run_E.py --model belief --dataset wesad --work C:\\PPG\\confirm --seed 42
"""
import os, argparse
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
import numpy as np
import pandas as pd
import tensorflow as tf
import confirm_common as CC
import e_common as E


# ----------------------------------------------------------------------------- operator back-ends
class ResNetBackend:
    """Primary operator AFP of the paper: batch-norm scale/shift + output bias, Adam 1e-3, 50 epochs, batch 32."""
    op = "AFP"

    def __init__(self, a, subs, k, logp):
        import run_resnet as RR
        self.RR = RR
        self.m, nz = RR.train_base(a.work, a.dataset, subs, k, a.seed, logp, epochs=a.epochs)
        c = RR.load_cache(a.work, a.dataset, subs[k])
        self.t0, self.y = c["t0"].astype(np.float64), np.where(np.isfinite(c["hr"]), c["hr"], np.nan)
        self.Xn = ((c["X"] - nz["mean"]) / nz["std"]).astype(np.float32)
        self.has_pred = np.ones(len(self.y), bool)
        self.pseed = CC.SEEDS_RESNET[a.seed] + k
        self.base = RR.predict(self.m, self.Xn)

    def fit_predict(self, idx, w=None):
        RR, y = self.RR, np.nan_to_num(self.y)
        if w is None:
            mm = RR.fit_vars(RR.clone(self.m), self.Xn[idx], y[idx], RR.AFP_FILTER, 1e-3, seed=self.pseed)
        else:
            mm = self._fit_weighted(RR.clone(self.m), self.Xn[idx], y[idx], w)
        return RR.predict(mm, self.Xn)

    def _fit_weighted(self, m, X, y, w, epochs=50, batch=32, lr=1e-3):
        """Same as run_resnet.fit_vars but the calibration MAE is weighted per window."""
        vars_ = [v for v in m.trainable_variables if self.RR.AFP_FILTER(v.name)]
        opt = tf.keras.optimizers.Adam(lr)
        rng = np.random.default_rng(self.pseed)
        Xt, yt, wt = tf.constant(X), tf.constant(y.reshape(-1, 1)), tf.constant(w.reshape(-1, 1))

        @tf.function
        def step(j):
            with tf.GradientTape() as tape:
                loss = tf.reduce_mean(tf.gather(wt, j) * tf.abs(tf.gather(yt, j) - m(tf.gather(Xt, j), training=False)))
            opt.apply_gradients(zip(tape.gradient(loss, vars_), vars_))

        for _ in range(epochs):
            o = rng.permutation(len(y))
            for i in range(0, len(y), batch):
                step(tf.constant(o[i:i + batch]))
        return m


class BeliefBackend:
    """Primary operator BIAS of Study C: bias-only fine-tuning, decoded with online belief propagation."""
    op = "BIAS"

    def __init__(self, a, subs, k, logp):
        import run_beliefppg as RB
        self.RB = RB
        self.m, self.prior = RB.train_base(a.work, a.dataset, subs, k, a.seed, logp, a.max_epochs)
        r = RB.load_subject(a.work, a.dataset, subs[k])
        self.t0 = r["t0"].astype(np.float64)
        self.y = np.where(np.isfinite(r["hr_all"]), r["hr_all"], np.nan)
        self.w = r["w"]                                   # window index of every model input
        self.X = [r["S"], r["T"]]
        self.has_pred = np.zeros(len(self.y), bool); self.has_pred[self.w] = True
        self.pos = -np.ones(len(self.y), int); self.pos[self.w] = np.arange(len(self.w))
        self.fseed = a.seed * 1000 + k
        self.base = self._to_all(RB.decode(RB.predict_probs(self.m, self.X), self.prior)[0])

    def _to_all(self, v):
        out = np.full(len(self.y), np.nan); out[self.w] = v; return out

    def fit_predict(self, idx, w=None):
        RB, p = self.RB, self.pos[idx]
        yy = np.nan_to_num(self.y[idx]).astype(np.float32)
        if w is None:
            mm, _ = RB.finetune(self.m, [self.X[0][p], self.X[1][p]], yy, RB.BIAS_FILTER, RB.LR_BIAS, seed=self.fseed)
        else:
            mm = self._finetune_weighted([self.X[0][p], self.X[1][p]], yy, w)
        return self._to_all(RB.decode(RB.predict_probs(mm, self.X), self.prior)[0])

    def _finetune_weighted(self, X, y, w):
        """Same as run_beliefppg.finetune (BIAS) but the binned cross-entropy is weighted per window."""
        RB = self.RB
        c = RB.build_belief_ppg(RB.N_FRAMES, RB.N_BINS, RB.FREQ, use_time_backbone=True); c.set_weights(self.m.get_weights())
        for l in c.layers:
            if isinstance(l, tf.keras.layers.BatchNormalization):
                l.trainable = False
        vars_ = [v for v in c.trainable_variables if RB.BIAS_FILTER(v.name)]
        opt, lf = tf.keras.optimizers.Adam(RB.LR_BIAS), RB.loss_fn()
        rng = np.random.default_rng(self.fseed)
        S, T, Y, W = tf.constant(X[0]), tf.constant(X[1]), tf.constant(y), tf.constant(w)

        @tf.function
        def step(j):
            with tf.GradientTape() as tape:
                t = lf.y_to_bins(tf.reshape(tf.gather(Y, j), (-1, 1)))
                t = t / (tf.reduce_sum(t, axis=-1, keepdims=True) + 1e-12)
                ce = tf.keras.metrics.categorical_crossentropy(t, c([tf.gather(S, j), tf.gather(T, j)], training=False), axis=-1)
                loss = tf.reduce_mean(tf.gather(W, j) * ce)
            opt.apply_gradients(zip(tape.gradient(loss, vars_), vars_))

        for _ in range(RB.FT_EPOCHS):
            o = rng.permutation(len(y))
            for i in range(0, len(y), RB.FT_BATCH):
                step(tf.constant(o[i:i + RB.FT_BATCH]))
        return c


# ----------------------------------------------------------------------------- one subject
def run_subject(B, s):
    t0, y, base = B.t0, B.y, B.base
    valid = np.isfinite(y)
    R = E.regions(t0, valid, B.has_pred)
    S = E.selections(t0, y, base, R)
    Z = np.where(R["Z"])[0]
    pred, info = {"BASE": base}, {}
    for a in ["early", "late", "oracle_matched", "pred_matched"]:
        pred[a] = B.fit_predict(S[a])
        info[a] = E.gaps(S[a], t0, y, base, R)
    # reweighted early arm (label-shift density-ratio weights on predicted HR)
    w, ess = E.density_ratio_weights(base[S["early"]], base[R["U"]])
    info["early_rw"] = dict(info["early"], ess=ess, gate_fired=bool(ess < E.ESS_MIN))
    pred["early_rw"] = base if ess < E.ESS_MIN else B.fit_predict(S["early"], w)
    # do-no-harm gap gate (label-free)
    for a, src in [("early_gapgate", "early"), ("P_pm_gapgate", "pred_matched")]:
        fired = abs(info[src]["est_gap"]) > E.GAP_GATE_BPM
        pred[a] = base if fired else pred[src]
        info[a] = dict(info[src], gate_fired=bool(fired))
    # validation gate (uses only the labels of the selected calibration windows)
    for a, src in [("early_valgate", "early"), ("pm_valgate", "pred_matched")]:
        idx = S[src]; tr, va = E.inner_split(t0[idx])
        p_tr = B.fit_predict(idx[tr])
        better = np.mean(np.abs(p_tr[idx[va]] - y[idx[va]])) < np.mean(np.abs(base[idx[va]] - y[idx[va]]))
        pred[a] = pred[src] if better else base
        info[a] = dict(info[src], gate_fired=bool(not better))
    rows = []
    for a in E.ARMS_ALL:
        e = pred[a][Z] - y[Z]
        rows.append(dict(subject=s, arm=a, operator=B.op, mae=float(np.mean(np.abs(e))), bias=float(np.mean(e)),
                         n_Z=int(len(Z)), n_U=int(R["U"].sum()), hr_Z=float(np.mean(y[Z])),
                         predhr_U=float(np.mean(base[R["U"]])), **info.get(a, {})))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["resnet", "belief"])
    ap.add_argument("--dataset", required=True, choices=["wesad", "dalia"])
    ap.add_argument("--work", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--subjects", nargs="*", default=None, help="only for the self-test")
    ap.add_argument("--epochs", type=int, default=60, help="ResNet training, frozen at 60 (smaller only in the self-test)")
    ap.add_argument("--max-epochs", type=int, default=100, help="BeliefPPG training, frozen at 100 (self-test only)")
    a = ap.parse_args()
    subs = CC.subjects(a.dataset)
    root = os.path.join(a.work, "studyE", f"{a.model}_{a.dataset}_seed{a.seed}")
    os.makedirs(os.path.join(root, "subjects"), exist_ok=True)
    logp = os.path.join(root, "run_log.txt")
    CC.log(f"run_E start model={a.model} dataset={a.dataset} seed={a.seed} TF {tf.__version__} (blind log: no error values)", logp)
    Backend = ResNetBackend if a.model == "resnet" else BeliefBackend
    for k, s in enumerate(subs):
        if a.subjects and s not in a.subjects:
            continue
        rp = os.path.join(root, "subjects", f"{s}.csv")
        if os.path.exists(rp):
            continue
        rows = run_subject(Backend(a, subs, k, logp), s)
        pd.DataFrame(rows).to_csv(rp, index=False)
        CC.log(f"[E {a.model} {a.dataset} seed {a.seed}] {s} done ({len(rows)} arms, {rows[0]['n_U']} usage windows, "
               f"{rows[0]['n_Z']} scored windows)", logp)
        tf.keras.backend.clear_session()
    files = [os.path.join(root, "subjects", f"{s}.csv") for s in subs]
    if all(os.path.exists(f) for f in files):
        pd.concat([pd.read_csv(f) for f in files]).to_csv(os.path.join(root, "results_all.csv"), index=False)
        CC.log(f"run_E complete: {root}", logp)


if __name__ == "__main__":
    main()
