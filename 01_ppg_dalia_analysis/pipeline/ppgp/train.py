"""
ppgp/train.py
=============
Leave-one-subject-out (LOSO) training of the base (subject-independent) model.

For fold k (test subject = S{k+1}):
    validation subject = the next subject in the list (never the test subject)
    training subjects  = the remaining 13
Channel normalisation is computed from the training subjects only.
Each fold writes to results/folds/fold_Sx/:
    base_model.keras, norm.npz, history.json, done.json
A finished fold is skipped when the script is run again (safe to resume).
"""
import os
import json
import time
import numpy as np
import tensorflow as tf

import config as C
from ppgp import data as D
from ppgp import model as M


def fold_dir(test_subj):
    d = os.path.join(C.OUTPUT_ROOT, "folds", f"fold_{test_subj}")
    os.makedirs(d, exist_ok=True)
    return d


def fold_subjects(test_idx):
    test = C.SUBJECTS[test_idx]
    val = C.SUBJECTS[(test_idx + 1) % len(C.SUBJECTS)]
    train = [s for s in C.SUBJECTS if s not in (test, val)]
    return train, val, test


def train_fold(test_idx, epochs, batch, patience, verbose=1):
    train_s, val_s, test_s = fold_subjects(test_idx)
    d = fold_dir(test_s)
    if os.path.exists(os.path.join(d, "done.json")):
        if verbose:
            print(f"[train] fold {test_s}: already done, skipping")
        return d

    tf.keras.utils.set_random_seed(C.SEED + test_idx)
    mean, std = D.channel_stats(train_s)
    np.savez(os.path.join(d, "norm.npz"), mean=mean, std=std)
    Xtr, ytr = D.stack_subjects(train_s, mean, std)
    Xva, yva = D.stack_subjects([val_s], mean, std)
    if verbose:
        print(f"[train] fold {test_s}: train {Xtr.shape[0]} windows ({len(train_s)} subj), "
              f"val {Xva.shape[0]} windows ({val_s}), test subject {test_s}")

    model = M.compile_model(M.build_model(**C.MODEL_CFG))
    ckpt = os.path.join(d, "base_model.keras")
    cbs = [
        tf.keras.callbacks.ModelCheckpoint(ckpt, monitor="val_mae", save_best_only=True, verbose=0),
        tf.keras.callbacks.EarlyStopping(monitor="val_mae", patience=patience, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_mae", factor=0.5, patience=max(1, patience // 2), min_lr=1e-5),
    ]
    t0 = time.time()
    hist = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=epochs, batch_size=batch,
                     callbacks=cbs, verbose=verbose, shuffle=True)
    train_time = time.time() - t0
    model.save(ckpt)   # best weights were restored by EarlyStopping
    with open(os.path.join(d, "history.json"), "w") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in hist.history.items()}, f)
    best_val = float(np.min(hist.history["val_mae"]))
    with open(os.path.join(d, "done.json"), "w") as f:
        json.dump(dict(test=test_s, val=val_s, train=train_s, best_val_mae=best_val,
                       epochs_run=len(hist.history["loss"]), train_time_s=train_time,
                       n_params=int(model.count_params())), f, indent=1)
    if verbose:
        print(f"[train] fold {test_s}: best val MAE {best_val:.3f} bpm, {train_time/60:.1f} min")
    return d


def train_all(n_folds, epochs, batch, patience, verbose=1):
    for k in range(n_folds):
        train_fold(k, epochs, batch, patience, verbose)
