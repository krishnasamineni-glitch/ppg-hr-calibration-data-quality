"""
run_resnet.py - step 2 of confirmation study C: the residual network of the main study on a second dataset.

For every held-out subject: leave-one-subject-out training of the base network (identical architecture and training
settings to the main study), then personalization with OFFSET, AFP and FULL for every pre-registered calibration arm
at 300 s, scored on the common test region. Resumable: finished folds and subjects are skipped.

    python run_resnet.py --dataset wesad --work C:\\PPG\\confirm --seed 42
"""
import os, json, time, argparse
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, Model, Input
import confirm_common as CC


# ----------------------------------------------------------------------------- network (same as the main study)
def _res(x, w, k, s, name):
    sc = x
    if s != 1 or x.shape[-1] != w:
        sc = layers.Conv1D(w, 1, strides=s, padding="same", use_bias=False, name=f"{name}_sc_conv")(x)
        sc = layers.BatchNormalization(name=f"bn_{name}_sc")(sc)
    y = layers.Conv1D(w, k, strides=s, padding="same", use_bias=False, name=f"{name}_conv1")(x)
    y = layers.BatchNormalization(name=f"bn_{name}_1")(y)
    y = layers.ReLU()(y)
    y = layers.Conv1D(w, k, strides=1, padding="same", use_bias=False, name=f"{name}_conv2")(y)
    y = layers.BatchNormalization(name=f"bn_{name}_2")(y)
    return layers.ReLU()(layers.Add()([y, sc]))


def build_resnet():
    inp = Input(shape=(CC.WIN_LEN, 4))
    x = layers.Conv1D(32, 7, strides=2, padding="same", use_bias=False, name="stem_conv")(inp)
    x = layers.ReLU()(layers.BatchNormalization(name="bn_stem")(x))
    for w, s, n in [(32, 1, "res1"), (64, 2, "res2"), (96, 2, "res3"), (128, 2, "res4")]:
        x = _res(x, w, 5, s, n)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.10)(x)
    x = layers.Dense(64, activation="relu", name="head_dense1")(x)
    return Model(inp, layers.Dense(1, name="head_out")(x))


# ----------------------------------------------------------------------------- data
def load_cache(work, ds, s):
    d = np.load(os.path.join(work, ds, "cache", f"{s}.npz"))
    return {k: d[k] for k in d.files}


def fold(subs, k):
    test, val = subs[k], subs[(k + 1) % len(subs)]
    return [s for s in subs if s not in (test, val)], val, test


def train_base(work, ds, subs, k, seed, logp, epochs=60, batch=64, patience=8):
    tr, va, te = fold(subs, k)
    d = os.path.join(work, ds, f"resnet_seed{seed}", "folds", te); os.makedirs(d, exist_ok=True)
    mp = os.path.join(d, "base_model.keras")
    if os.path.exists(os.path.join(d, "done.json")):
        return tf.keras.models.load_model(mp, compile=False), np.load(os.path.join(d, "norm.npz"))
    tf.keras.utils.set_random_seed(seed + k)
    Xs, ys = [], []
    for s in tr:
        c = load_cache(work, ds, s); v = np.isfinite(c["hr"]); Xs.append(c["X"][v]); ys.append(c["hr"][v])
    X = np.concatenate(Xs); y = np.concatenate(ys)
    flat = X.reshape(-1, 4).astype(np.float64)
    mean, std = flat.mean(0).astype(np.float32), flat.std(0).astype(np.float32)
    np.savez(os.path.join(d, "norm.npz"), mean=mean, std=std)
    X = (X - mean) / std
    c = load_cache(work, ds, va); v = np.isfinite(c["hr"])
    Xv, yv = (c["X"][v] - mean) / std, c["hr"][v]
    m = build_resnet()
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mae")
    cbs = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
           tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=patience // 2, min_lr=1e-5)]
    t0 = time.time()
    h = m.fit(X, y, validation_data=(Xv, yv), epochs=epochs, batch_size=batch, callbacks=cbs, verbose=2)
    m.save(mp)
    CC.save_json(dict(test=te, val=va, train=tr, best_val=float(min(h.history["val_loss"])),
                      epochs=len(h.history["loss"]), minutes=(time.time() - t0) / 60), os.path.join(d, "done.json"))
    CC.log(f"[{ds} seed {seed}] fold {te}: best val MAE {min(h.history['val_loss']):.3f}, "
           f"{len(h.history['loss'])} epochs, {(time.time() - t0) / 60:.1f} min", logp)
    return m, np.load(os.path.join(d, "norm.npz"))


# ----------------------------------------------------------------------------- personalization operators
def predict(m, X):
    return m.predict(X, batch_size=512, verbose=0).reshape(-1)


def clone(m):
    c = tf.keras.models.clone_model(m); c.set_weights(m.get_weights()); return c


def fit_vars(m, X, y, var_filter, lr, epochs=50, batch=32, seed=0):
    """Minimize the calibration MAE over the selected variables; batch norm in inference mode, dropout off,
    reshuffle every epoch, keep the parameters after the last epoch (settings of the main study)."""
    vars_ = [v for v in m.trainable_variables if var_filter(v.name)]
    opt = tf.keras.optimizers.Adam(lr)
    rng = np.random.default_rng(seed)
    Xt, yt = tf.constant(X), tf.constant(y.reshape(-1, 1))

    @tf.function
    def step(xb, yb):
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.abs(yb - m(xb, training=False)))
        opt.apply_gradients(zip(tape.gradient(loss, vars_), vars_))
        return loss

    n = len(y)
    for _ in range(epochs):
        o = rng.permutation(n)
        for i in range(0, n, batch):
            j = o[i:i + batch]
            step(tf.gather(Xt, j), tf.gather(yt, j))
    return m


AFP_FILTER = lambda n: ("bn_" in n and ("gamma" in n or "beta" in n)) or ("head_out" in n and "bias" in n)
FULL_FILTER = lambda n: True


def personalize_subject(m, Xn, y, idx_cal, idx_test, seed):
    out = {}
    base_pred = predict(m, Xn)
    out["BASE"] = base_pred[idx_test]
    out["OFFSET"] = base_pred[idx_test] + float(np.mean(y[idx_cal] - base_pred[idx_cal]))
    ma = fit_vars(clone(m), Xn[idx_cal], y[idx_cal], AFP_FILTER, 1e-3, seed=seed)
    out["AFP"] = predict(ma, Xn[idx_test])
    mf = fit_vars(clone(m), Xn[idx_cal], y[idx_cal], FULL_FILTER, 1e-4, seed=seed)
    out["FULL"] = predict(mf, Xn[idx_test])
    return out, len([v for v in ma.trainable_variables if AFP_FILTER(v.name)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["wesad", "dalia"])
    ap.add_argument("--work", required=True)
    ap.add_argument("--seed", type=int, default=42, choices=list(CC.SEEDS_RESNET))
    ap.add_argument("--subjects", nargs="*", default=None, help="only for testing")
    ap.add_argument("--epochs", type=int, default=60, help="pre-registered 60; smaller values only for smoke tests")
    a = ap.parse_args()
    subs = CC.subjects(a.dataset)
    root = os.path.join(a.work, a.dataset, f"resnet_seed{a.seed}"); os.makedirs(root, exist_ok=True)
    logp = os.path.join(root, "run_log.txt")
    pseed = CC.SEEDS_RESNET[a.seed]
    CC.log(f"run_resnet start dataset={a.dataset} seed={a.seed} TF {tf.__version__}", logp)
    for k, s in enumerate(subs):
        if a.subjects and s not in a.subjects:
            continue
        rp = os.path.join(root, "subjects", f"{s}.csv"); os.makedirs(os.path.dirname(rp), exist_ok=True)
        if os.path.exists(rp):
            continue
        m, nz = train_base(a.work, a.dataset, subs, k, a.seed, logp, epochs=a.epochs)
        c = load_cache(a.work, a.dataset, s)
        valid = np.isfinite(c["hr"]); y = np.nan_to_num(c["hr"])
        Xn = ((c["X"] - nz["mean"]) / nz["std"]).astype(np.float32)
        arms, info = CC.calibration_arms(c["t0"], np.where(valid, c["hr"], np.nan), valid)
        it = info["test_idx"]
        rows = []
        for arm in CC.ARMS:
            idx = arms[arm]
            pr = CC.arm_properties(idx, c["t0"], y, c["act"], info)
            preds, nafp = personalize_subject(m, Xn, y, idx, it, seed=pseed + k)
            for op, p in preds.items():
                e = p - y[it]
                rows.append(dict(subject=s, arm=arm, operator=op, mae=float(np.mean(np.abs(e))), bias=float(np.mean(e)),
                                 n_test=int(len(it)), hr_test=info["hr_test"], **pr))
            CC.log(f"[{a.dataset} seed {a.seed}] {s} {arm:18s} n={pr['n_windows']:3d} HRgap={pr['hr_gap']:+6.1f} "
                   f"tgap={pr['time_gap_min']:5.1f} BASE={rows[-4]['mae']:.2f} OFFSET={rows[-3]['mae']:.2f} "
                   f"AFP={rows[-2]['mae']:.2f} FULL={rows[-1]['mae']:.2f}", logp)
        pd.DataFrame(rows).to_csv(rp, index=False)
    files = [os.path.join(root, "subjects", f"{s}.csv") for s in subs]
    if all(os.path.exists(f) for f in files):
        pd.concat([pd.read_csv(f) for f in files]).to_csv(os.path.join(root, "results_all.csv"), index=False)
        CC.log(f"run_resnet complete: {os.path.join(root, 'results_all.csv')}", logp)


if __name__ == "__main__":
    main()
