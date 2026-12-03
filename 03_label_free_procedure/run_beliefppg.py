"""
run_beliefppg.py - step 3 of confirmation study C: a strong open model (BeliefPPG, Bieri et al., UAI 2023, MIT licence).

BeliefPPG is retrained from scratch for every held-out subject with the same leave-one-subject-out folds as the
residual network (test subject k, validation subject k+1, 13 training subjects), so no test subject is ever seen in
training. The architecture, input features, loss and transition prior are the official ones (vendored, unchanged,
in third_party/beliefppg). Then every pre-registered calibration arm is applied with the operators
    BASE    no personalization
    OFFSET  mean calibration error added to the decoded estimate
    BIAS    bias-only fine-tuning of all bias vectors (BitFit), the parameter-efficient analogue of AFP
    FULL    fine-tuning of all trainable weights
Predictions are decoded with the official online belief propagation (primary) and also reported without the prior.

    python run_beliefppg.py --dataset dalia --work C:\\PPG\\confirm --seed 42
"""
import os, sys, time, argparse
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party"))
import numpy as np
import pandas as pd
import tensorflow as tf
import confirm_common as CC
from beliefppg.model.belief_ppg import build_belief_ppg
from beliefppg.model.binned_regression_loss import BinnedRegressionLoss
from beliefppg.model.prior_layer import PriorLayer
from beliefppg.util.preprocessing import process_window_spec_ppg, process_window_spec_acc, process_window_time

# official BeliefPPG defaults (beliefppg/util/args.py)
N_FRAMES, N_BINS, FREQ, MIN_HZ, MAX_HZ, SIGMA_Y = 7, 64, 64, 0.5, 3.5, 1.5
LOWCUT, HIGHCUT, INIT_LR, BATCH = 0.1, 18.0, 2.5e-4, 128
# pre-registered deviations for CPU feasibility (see PREREGISTRATION.md): patience 10 instead of 50, at most 100
# epochs, no train-time augmentation.
PATIENCE, MAX_EPOCHS = 10, 100
FT_EPOCHS, FT_BATCH, LR_BIAS, LR_FULL = 50, 32, 1e-3, 2.5e-5
CTX = N_FRAMES - 1


# ----------------------------------------------------------------------------- features (official functions)
def session_features(ppg, acc, n_win):
    ppg = ppg[: (n_win - 1) * 2 * 64 + 8 * 64].reshape(-1, 1)
    acc = acc[: (n_win - 1) * 2 * 32 + 8 * 32]
    fft = 535
    ppgs = [process_window_spec_ppg(ppg[i:i + 512], 64, fft, MIN_HZ, MAX_HZ) for i in range(0, len(ppg) - 512 + 1, 128)]
    accs = [process_window_spec_acc(acc[i:i + 256], 32, fft, MIN_HZ, MAX_HZ) for i in range(0, len(acc) - 256 + 1, 64)]
    n = min(len(ppgs), len(accs), n_win)
    spec = np.stack([ppgs[:n], accs[:n]], axis=-1)
    spec = ((spec - spec.mean()) / (spec.std() + 1e-10)).astype(np.float32)
    tsig = process_window_time(ppg, 64, FREQ, LOWCUT, HIGHCUT)
    tsig = ((tsig - tsig.mean()) / (tsig.std() + 1e-10)).astype(np.float32)
    # element j covers spectral frames j..j+6 and the label of window w = j + 6
    m = n - CTX
    S = np.stack([spec[j:j + N_FRAMES] for j in range(m)])
    L = (8 + CTX * 2) * FREQ
    Tm = np.stack([tsig[j * 2 * FREQ: j * 2 * FREQ + L] for j in range(m)])
    w = np.arange(m) + CTX
    return S, Tm, w


def load_subject(work, ds, s):
    fp = os.path.join(work, ds, "belief_cache", f"{s}.npz")
    c = np.load(os.path.join(work, ds, "cache", f"{s}.npz"))
    if not os.path.exists(fp):
        os.makedirs(os.path.dirname(fp), exist_ok=True)
        S, Tm, w = session_features(c["ppg"], c["acc"], int(c["n_win"]))
        np.savez(fp, S=S, T=Tm, w=w)
    f = np.load(fp)
    hr = c["hr"][f["w"]]
    return dict(S=f["S"], T=f["T"], w=f["w"], hr=hr, act=c["act"][f["w"]], t0=c["t0"], hr_all=c["hr"], act_all=c["act"])


# ----------------------------------------------------------------------------- training
class RowBinnedLoss(BinnedRegressionLoss):
    """Official binned regression loss with the Gaussian target normalized per window, as described in the paper.
    The released code divides by the sum over the whole batch; with TensorFlow 2.14 the fused softmax cross-entropy
    then receives targets that do not sum to one per window and training diverged in our environment
    (pre-registered deviation D1, see PREREGISTRATION.md). Returns the mean cross-entropy over the batch."""

    def call(self, y_true, y_pred):
        y_true = tf.reshape(tf.cast(y_true, tf.float32), (-1, 1))
        t = self.y_to_bins(y_true)
        t = t / (tf.reduce_sum(t, axis=-1, keepdims=True) + 1e-12)
        return tf.reduce_mean(tf.keras.metrics.categorical_crossentropy(t, y_pred, axis=-1))


def loss_fn():
    return RowBinnedLoss(N_BINS, MIN_HZ, MAX_HZ, SIGMA_Y)


def bins():
    return np.array([MIN_HZ * 60 + (MAX_HZ - MIN_HZ) * 60 * i / N_BINS for i in range(N_BINS)], np.float32)


def train_base(work, ds, subs, k, seed, logp, max_epochs):
    test, val = subs[k], subs[(k + 1) % len(subs)]
    tr = [s for s in subs if s not in (test, val)]
    d = os.path.join(work, ds, f"belief_seed{seed}", "folds", test); os.makedirs(d, exist_ok=True)
    wp, pp = os.path.join(d, "weights.h5"), os.path.join(d, "transition_prior.npy")
    m = build_belief_ppg(N_FRAMES, N_BINS, FREQ, use_time_backbone=True)
    if os.path.exists(os.path.join(d, "done.json")):
        m.load_weights(wp); return m, np.load(pp)
    tf.keras.utils.set_random_seed(seed + k)
    def stack(names):
        S, T, y, seqs = [], [], [], []
        for s in names:
            r = load_subject(work, ds, s); v = np.isfinite(r["hr"])
            S.append(r["S"][v]); T.append(r["T"][v]); y.append(r["hr"][v])
            h = pd.Series(r["hr_all"]).interpolate(limit_direction="both").values   # prior only: fill reference gaps
            seqs.append(h.astype(np.float64))
        return [np.concatenate(S), np.concatenate(T)], np.concatenate(y), seqs
    Xtr, ytr, seqs = stack(tr)
    Xva, yva, _ = stack([val])
    m.compile(optimizer=tf.keras.optimizers.Adam(INIT_LR), loss=loss_fn())
    cbs = [tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, min_lr=1e-6, monitor="loss", patience=3),
           tf.keras.callbacks.EarlyStopping(patience=PATIENCE, restore_best_weights=True, monitor="val_loss")]
    t0 = time.time()
    h = m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=max_epochs, batch_size=BATCH, shuffle=True,
              callbacks=cbs, verbose=2)
    m.save_weights(wp)
    pl = PriorLayer(N_BINS, MIN_HZ, MAX_HZ, is_online=True, return_probs=False, uncert="entropy")
    pl.fit_layer(seqs, distr="gauss")
    np.save(pp, pl.transition_prior.numpy())
    CC.save_json(dict(test=test, val=val, train=tr, epochs=len(h.history["loss"]),
                      best_val_loss=float(min(h.history["val_loss"])), minutes=(time.time() - t0) / 60),
                 os.path.join(d, "done.json"))
    CC.log(f"[belief {ds} seed {seed}] fold {test}: {len(h.history['loss'])} epochs, {(time.time() - t0) / 60:.1f} min", logp)
    return m, np.load(pp)


def decode(probs, prior):
    pl = PriorLayer(N_BINS, MIN_HZ, MAX_HZ, is_online=True, return_probs=False, uncert="entropy", transition_prior=prior)
    ex, _ = pl(tf.constant(probs, tf.float32))
    return ex.numpy(), probs @ bins()


def predict_probs(m, X):
    return m.predict(X, batch_size=256, verbose=0)


def finetune(m, X, y, var_filter, lr, seed):
    c = build_belief_ppg(N_FRAMES, N_BINS, FREQ, use_time_backbone=True); c.set_weights(m.get_weights())
    for l in c.layers:
        if isinstance(l, tf.keras.layers.BatchNormalization):
            l.trainable = False          # batch-norm statistics and affine values frozen (inference mode)
    vars_ = [v for v in c.trainable_variables if var_filter(v.name)]
    opt, lf = tf.keras.optimizers.Adam(lr), loss_fn()
    rng = np.random.default_rng(seed)
    S, T, Y = tf.constant(X[0]), tf.constant(X[1]), tf.constant(y.astype(np.float32))

    @tf.function
    def step(j):
        with tf.GradientTape() as tape:
            loss = lf(tf.gather(Y, j), c([tf.gather(S, j), tf.gather(T, j)], training=False))
        opt.apply_gradients(zip(tape.gradient(loss, vars_), vars_))

    n = len(y)
    for _ in range(FT_EPOCHS):
        o = rng.permutation(n)
        for i in range(0, n, FT_BATCH):
            step(tf.constant(o[i:i + FT_BATCH]))
    return c, sum(int(np.prod(v.shape)) for v in vars_)


BIAS_FILTER = lambda n: n.endswith("bias:0")
FULL_FILTER = lambda n: True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["dalia", "wesad"])
    ap.add_argument("--work", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--subjects", nargs="*", default=None, help="only for testing")
    ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS, help="pre-registered 100; smaller only for smoke tests")
    a = ap.parse_args()
    subs = CC.subjects(a.dataset)
    root = os.path.join(a.work, a.dataset, f"belief_seed{a.seed}"); os.makedirs(os.path.join(root, "subjects"), exist_ok=True)
    logp = os.path.join(root, "run_log.txt")
    CC.log(f"run_beliefppg start dataset={a.dataset} seed={a.seed} TF {tf.__version__}", logp)
    for k, s in enumerate(subs):
        if a.subjects and s not in a.subjects:
            continue
        rp = os.path.join(root, "subjects", f"{s}.csv")
        if os.path.exists(rp):
            continue
        m, prior = train_base(a.work, a.dataset, subs, k, a.seed, logp, a.max_epochs)
        r = load_subject(a.work, a.dataset, s)
        # windows without a model input (the first 6 of each recording) cannot be calibration windows
        valid_all = np.isfinite(r["hr_all"]); has_in = np.zeros(len(valid_all), bool); has_in[r["w"]] = True
        arms, info = CC.calibration_arms(r["t0"], np.where(valid_all, r["hr_all"], np.nan), valid_all & has_in)
        pos = -np.ones(len(valid_all), int); pos[r["w"]] = np.arange(len(r["w"]))
        it = pos[info["test_idx"]]; it = it[it >= 0]
        X = [r["S"], r["T"]]; y = np.nan_to_num(r["hr"])
        p0 = predict_probs(m, X); dec0, raw0 = decode(p0, prior)
        rows = []
        for arm in CC.ARMS:
            ic = pos[arms[arm]]; ic = ic[ic >= 0]
            pr = CC.arm_properties(arms[arm], r["t0"], np.nan_to_num(r["hr_all"]), r["act_all"], info)
            preds = {"BASE": (dec0, raw0),
                     "OFFSET": (dec0 + np.mean(y[ic] - dec0[ic]), raw0 + np.mean(y[ic] - raw0[ic]))}
            for op, flt, lr in [("BIAS", BIAS_FILTER, LR_BIAS), ("FULL", FULL_FILTER, LR_FULL)]:
                mm, nvar = finetune(m, [X[0][ic], X[1][ic]], y[ic], flt, lr, seed=a.seed * 1000 + k)
                preds[op] = decode(predict_probs(mm, X), prior)
                pr[f"n_values_{op}"] = nvar
            for op, (dec, raw) in preds.items():
                e, er = dec[it] - y[it], raw[it] - y[it]
                rows.append(dict(subject=s, arm=arm, operator=op, mae=float(np.mean(np.abs(e))), bias=float(np.mean(e)),
                                 mae_noprior=float(np.mean(np.abs(er))), n_test=int(len(it)), hr_test=info["hr_test"], **pr))
            CC.log(f"[belief {a.dataset} seed {a.seed}] {s} {arm:18s} HRgap={pr['hr_gap']:+6.1f} "
                   + " ".join(f"{q['operator']}={q['mae']:.2f}" for q in rows[-4:]), logp)
        pd.DataFrame(rows).to_csv(rp, index=False)
    files = [os.path.join(root, "subjects", f"{s}.csv") for s in subs]
    if all(os.path.exists(f) for f in files):
        pd.concat([pd.read_csv(f) for f in files]).to_csv(os.path.join(root, "results_all.csv"), index=False)
        CC.log("run_beliefppg complete", logp)


if __name__ == "__main__":
    main()
