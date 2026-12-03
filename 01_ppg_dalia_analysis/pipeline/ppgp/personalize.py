"""
ppgp/personalize.py
===================
Per-subject personalization of the LOSO base model with a few seconds of the
held-out subject's own data.

Personalization operators (all start from the fold's base model):
    BASE     : no adaptation (reference)
    OFFSET   : one-parameter bias correction - the mean error on the calibration
               windows is subtracted (bias of the output neuron).  The simplest
               possible supervised calibration.
    SOA      : Statistics-Only Adaptation  - label-FREE.  Re-estimates the running
               mean / variance of every BatchNorm layer on the calibration windows.
               Zero trainable parameters are changed.
    AFP      : Affine-only Few-shot Personalization - supervised.  Trains ONLY the
               per-channel scale (gamma) and shift (beta) of every BatchNorm layer
               plus the bias of the output neuron.  All convolution / dense weights
               stay frozen.  (~1 % of the parameters)
    SOA_AFP  : SOA followed by AFP.
    HEAD     : trains only the two dense head layers (classic "last-layer" baseline).
    FULL     : trains every weight with a small learning rate (BN statistics frozen).

Calibration protocols:
    chrono : calibration = first C seconds of the recording (the user calibrates once,
             at the start).  Test = every window starting at/after TEST_START_SEC.
    spread : calibration = C seconds taken as 30-s blocks evenly spread over the
             recording (the user calibrates a few times during the day).  Test = every
             window that is outside ALL candidate blocks (+8 s guard), so the test set
             is identical for every C.
"""
import os
import time
import json
import numpy as np
import pandas as pd
import tensorflow as tf

import config as C
from ppgp import data as D
from ppgp import model as M
from ppgp import quantize as Q

GUARD_SEC = C.WIN_SEC


# ---------------------------------------------------------------------------
# calibration / test split
# ---------------------------------------------------------------------------
def _blocks_for_budget(calib_sec, max_calib_sec):
    """Candidate-block indices for this budget. Nested: every smaller budget's
    block set is a strict subset of every larger budget's."""
    n_max = int(round(max_calib_sec / C.BLOCK_SEC))
    n = int(round(calib_sec / C.BLOCK_SEC))
    order = [i for i in C.SPREAD_BLOCK_ORDER if i < n_max]
    return sorted(order[:n])


def make_split(t0, protocol, calib_sec, max_calib_sec):
    """Return (calib_idx, test_idx).

    v2 design.  The test set is IDENTICAL for every protocol and every
    calibration budget, and lies entirely after every calibration window:

        calibration region : [0, CAL_FRACTION * T]
        test region        : [CAL_FRACTION * T + guard, T]

    chrono : the first `calib_sec` seconds of the recording (one contiguous
             block, modelling 'put the device on and sit still').
    spread : `calib_sec / BLOCK_SEC` thirty-second blocks distributed across the
             calibration region, chosen in a nested order.

    Set config.LEGACY_SPLIT_V1 = True to restore the original v1 behaviour, in
    which the two protocols used different test sets, the spread budgets were
    not nested, and calibration could follow the test windows in time.
    """
    t1 = t0 + C.WIN_SEC
    if C.LEGACY_SPLIT_V1:
        return _make_split_v1(t0, t1, protocol, calib_sec, max_calib_sec)

    total = float(t1[-1])
    cal_end = C.CAL_FRACTION * total
    test = np.where(t0 >= cal_end + GUARD_SEC)[0]

    if protocol == "chrono":
        cal = np.where(t1 <= calib_sec)[0]
    elif protocol == "spread":
        n_max = int(round(max_calib_sec / C.BLOCK_SEC))
        starts = np.linspace(0.0, cal_end - C.BLOCK_SEC, n_max)
        cal = []
        for s in starts[_blocks_for_budget(calib_sec, max_calib_sec)]:
            cal.extend(np.where((t0 >= s) & (t1 <= s + C.BLOCK_SEC))[0])
        cal = np.array(sorted(set(cal)), int)
    else:
        raise ValueError(protocol)

    # the calibration region never reaches the test region, so no guard is
    # needed between them beyond the one already applied above
    return cal, test


def _make_split_v1(t0, t1, protocol, calib_sec, max_calib_sec):
    """Original v1 split - kept only so that v1 numbers can be reproduced."""
    if protocol == "chrono":
        return np.where(t1 <= calib_sec)[0], np.where(t0 >= C.TEST_START_SEC)[0]
    if protocol == "spread":
        total = t1[-1]
        n_blocks_max = int(round(max_calib_sec / C.BLOCK_SEC))
        n_blocks = int(round(calib_sec / C.BLOCK_SEC))
        starts_all = np.linspace(60, total - C.BLOCK_SEC - 60, n_blocks_max)
        pick = np.round(np.linspace(0, n_blocks_max - 1, n_blocks)).astype(int) \
            if n_blocks < n_blocks_max else np.arange(n_blocks_max)
        cal = []
        for s in starts_all[pick]:
            cal.extend(np.where((t0 >= s) & (t1 <= s + C.BLOCK_SEC))[0])
        excluded = np.zeros(len(t0), bool)
        for s in starts_all:
            excluded |= (t1 > s - GUARD_SEC) & (t0 < s + C.BLOCK_SEC + GUARD_SEC)
        return np.array(sorted(set(cal)), int), np.where(~excluded)[0]
    raise ValueError(protocol)


# ---------------------------------------------------------------------------
# operators
# ---------------------------------------------------------------------------
def soa(model, X_cal, prior_windows=None, batch=256):
    """Statistics-Only Adaptation (label-free).

    Sequentially re-estimates the running mean / variance of every BatchNorm layer
    on the calibration windows.  With very little calibration data the estimates
    are noisy, so they are shrunk toward the population (training) statistics:
        alpha = n / (n + N0),   new = alpha * subject_stat + (1 - alpha) * population_stat
    where n = number of calibration windows and N0 = config.SOA_PRIOR_WINDOWS.
    """
    n = len(X_cal)
    N0 = C.SOA_PRIOR_WINDOWS if prior_windows is None else prior_windows
    N0v = C.SOA_PRIOR_WINDOWS_VAR if prior_windows is None else prior_windows
    alpha = float(n) / float(n + N0) if N0 > 0 else 1.0
    alpha_v = float(n) / float(n + N0v) if N0v > 0 else 1.0
    for bn in M.bn_layers(model):
        sub = tf.keras.Model(model.input, bn.input)
        h = sub.predict(X_cal, batch_size=batch, verbose=0).reshape(-1, bn.input.shape[-1])
        mean = h.mean(0).astype(np.float32)
        var = h.var(0).astype(np.float32)
        new_mean = alpha * mean + (1 - alpha) * bn.moving_mean.numpy()
        new_var = alpha_v * var + (1 - alpha_v) * bn.moving_variance.numpy()
        bn.moving_mean.assign(new_mean)
        bn.moving_variance.assign(np.maximum(new_var, 1e-6))
    return model


def _select_vars(model, method):
    if method in ("AFP", "SOA_AFP"):
        v = []
        for bn in M.bn_layers(model):
            v += [bn.gamma, bn.beta]
        v.append(model.get_layer("head_out").bias)
        return v
    if method == "HEAD":
        return [w for l in M.head_layers(model) for w in l.trainable_weights]
    if method == "FULL":
        return list(model.trainable_weights)
    return []


def supervised_update(model, method, X_cal, y_cal, epochs, lr, batch=32, seed=0):
    """Gradient-based update of the selected variables. BN statistics are frozen
    (training=False) so that tiny calibration batches do not corrupt them."""
    tvars = _select_vars(model, method)
    opt = tf.keras.optimizers.Adam(lr)
    loss_fn = tf.keras.losses.MeanAbsoluteError()
    n = len(X_cal)
    rng = np.random.default_rng(seed)
    Xc = tf.constant(X_cal)
    yc = tf.constant(y_cal.reshape(-1, 1))

    @tf.function
    def step(xb, yb):
        with tf.GradientTape() as tape:
            pred = model(xb, training=False)
            loss = loss_fn(yb, pred)
        grads = tape.gradient(loss, tvars)
        opt.apply_gradients(zip(grads, tvars))
        return loss

    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            step(tf.gather(Xc, idx), tf.gather(yc, idx))
    return model, int(sum(int(np.prod(v.shape)) for v in tvars))


def personalize(base, method, X_cal, y_cal, pers_epochs):
    """Return (personalized_model, n_params_updated, seconds)."""
    m = M.clone(base)
    t = time.time()
    n_upd = 0
    if method == "BASE":
        pass
    elif method == "OFFSET":
        pred = m.predict(X_cal, batch_size=256, verbose=0).reshape(-1)
        b = m.get_layer("head_out").bias
        b.assign(b.numpy() + np.float32(np.mean(y_cal - pred)))
        n_upd = 1
    elif method == "SOA":
        soa(m, X_cal)
    else:
        if method == "SOA_AFP":
            soa(m, X_cal)
        m, n_upd = supervised_update(m, method, X_cal, y_cal, pers_epochs, C.PERS_LR[method])
    return m, n_upd, time.time() - t


# ---------------------------------------------------------------------------
# main per-fold routine
# ---------------------------------------------------------------------------
def run_fold(test_subj, calib_seconds, methods, protocols, pers_epochs, do_int8, verbose=1):
    fd = os.path.join(C.OUTPUT_ROOT, "folds", f"fold_{test_subj}")
    out_csv = os.path.join(fd, "predictions.csv")
    cost_csv = os.path.join(fd, "cost.csv")
    if os.path.exists(os.path.join(fd, "personalize_done.json")):
        if verbose:
            print(f"[personalize] {test_subj}: already done, skipping")
        return out_csv
    base = tf.keras.models.load_model(os.path.join(fd, "base_model.keras"))
    norm = np.load(os.path.join(fd, "norm.npz"))
    X, y, act, t0 = D.load_subject_windows(test_subj)
    X = D.normalise(X, norm["mean"], norm["std"])
    with open(os.path.join(fd, "done.json")) as f:
        info = json.load(f)
    # representative data for INT8 calibration of the base model (training subjects)
    rep_X = D.stack_subjects(info["train"][:3], norm["mean"], norm["std"])[0]
    rep_X = rep_X[np.random.default_rng(0).choice(len(rep_X), min(300, len(rep_X)), replace=False)]

    rows, costs = [], []
    max_c = max(calib_seconds)
    for protocol in protocols:
        cal_max, test_idx = make_split(t0, protocol, max_c, max_c)
        if len(test_idx) == 0:
            print(f"  WARNING: {test_subj} has no test windows for protocol {protocol}")
            continue
        for csec in calib_seconds:
            cal_idx, _ = make_split(t0, protocol, csec, max_c)
            Xc, yc = X[cal_idx], y[cal_idx]
            for method in methods:
                if method == "BASE" and csec != calib_seconds[0]:
                    continue    # BASE does not depend on C - computed once
                tf.keras.utils.set_random_seed(C.SEED)
                m, n_upd, secs = personalize(base, method, Xc, yc, pers_epochs)
                pred = m.predict(X[test_idx], batch_size=256, verbose=0).reshape(-1)
                c_here = csec if method != "BASE" else 0
                for i, p in zip(test_idx, pred):
                    rows.append((test_subj, protocol, method, c_here, "float", int(i), float(t0[i]),
                                 int(act[i]), float(y[i]), float(p)))
                if do_int8:
                    rep = np.concatenate([Xc, rep_X]) if (C.INT8_REP_INCLUDE_CALIB and len(Xc)) else rep_X
                    tfl, ms = Q.to_int8_tflite(m, rep)
                    pred_q = Q.tflite_predict(tfl, X[test_idx])
                    for i, p in zip(test_idx, pred_q):
                        rows.append((test_subj, protocol, method, c_here, "int8", int(i), float(t0[i]),
                                     int(act[i]), float(y[i]), float(p)))
                    tfl_bytes = len(tfl)
                else:
                    tfl_bytes, ms = -1, -1
                n_acts = len(set(int(a) for a in act[cal_idx] if a >= 0)) if len(cal_idx) else 0
                costs.append(dict(subject=test_subj, protocol=protocol, method=method, calib_sec=c_here,
                                  n_calib_windows=len(cal_idx), n_test_windows=len(test_idx),
                                  n_calib_activities=n_acts,
                                  n_params_updated=n_upd, delta_bytes_fp32=4 * n_upd,
                                  personalize_time_s=secs, tflite_bytes=tfl_bytes, tflite_ms_per_window=ms))
                if verbose:
                    mae = float(np.mean(np.abs(pred - y[test_idx])))
                    print(f"  {test_subj} {protocol:6s} C={c_here:3d}s {method:8s} "
                          f"MAE={mae:6.3f} bpm  (updated {n_upd} params, {secs:.1f}s)")
                del m
                tf.keras.backend.clear_session()
                base = tf.keras.models.load_model(os.path.join(fd, "base_model.keras"))
    pd.DataFrame(rows, columns=["subject", "protocol", "method", "calib_sec", "precision", "idx",
                                "t0", "activity", "y_true", "y_pred"]).to_csv(out_csv, index=False)
    pd.DataFrame(costs).to_csv(cost_csv, index=False)
    with open(os.path.join(fd, "personalize_done.json"), "w") as f:
        json.dump(dict(calib_seconds=calib_seconds, methods=methods, protocols=protocols), f)
    return out_csv


def run_all(n_folds, calib_seconds, methods, protocols, pers_epochs, do_int8, verbose=1):
    for k in range(n_folds):
        run_fold(C.SUBJECTS[k], calib_seconds, methods, protocols, pers_epochs, do_int8, verbose)
