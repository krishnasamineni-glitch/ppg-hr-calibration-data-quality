"""
ppgp/model.py
=============
Residual 1-D CNN for heart-rate regression from an 8-s window of
[PPG, ACCx, ACCy, ACCz] sampled at 64 Hz (input shape 512 x 4).

Every BatchNormalization layer is named "bn_*" and every head layer "head_*"
because the personalization operators select variables by name.
"""
import copy

import tensorflow as tf
from tensorflow.keras import layers, Model, Input, regularizers

import config as C


def _res_block(x, width, kernel, stride, name):
    sc = x
    if stride != 1 or x.shape[-1] != width:
        sc = layers.Conv1D(width, 1, strides=stride, padding="same", use_bias=False,
                           name=f"{name}_sc_conv")(x)
        sc = layers.BatchNormalization(name=f"bn_{name}_sc")(sc)
    y = layers.Conv1D(width, kernel, strides=stride, padding="same", use_bias=False,
                      name=f"{name}_conv1")(x)
    y = layers.BatchNormalization(name=f"bn_{name}_1")(y)
    y = layers.ReLU(name=f"{name}_relu1")(y)
    y = layers.Conv1D(width, kernel, strides=1, padding="same", use_bias=False,
                      name=f"{name}_conv2")(y)
    y = layers.BatchNormalization(name=f"bn_{name}_2")(y)
    y = layers.Add(name=f"{name}_add")([y, sc])
    return layers.ReLU(name=f"{name}_relu2")(y)


def build_model(win_len=C.WIN_LEN, n_ch=C.N_CH, widths=(32, 64, 96, 128), kernel=5,
                stem_kernel=7, dropout=0.10, head_units=64):
    inp = Input(shape=(win_len, n_ch), name="input")
    x = layers.Conv1D(widths[0], stem_kernel, strides=2, padding="same", use_bias=False,
                      name="stem_conv")(inp)
    x = layers.BatchNormalization(name="bn_stem")(x)
    x = layers.ReLU(name="stem_relu")(x)
    x = _res_block(x, widths[0], kernel, 1, "res1")
    x = _res_block(x, widths[1], kernel, 2, "res2")
    x = _res_block(x, widths[2], kernel, 2, "res3")
    x = _res_block(x, widths[3], kernel, 2, "res4")
    x = layers.GlobalAveragePooling1D(name="gap")(x)
    x = layers.Dropout(dropout, name="drop")(x)
    x = layers.Dense(head_units, activation="relu", name="head_dense1")(x)
    out = layers.Dense(1, name="head_out")(x)
    return Model(inp, out, name="res1dcnn_hr")


def compile_model(model, lr=1e-3):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="mae",
                  metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae")])
    return model


def bn_layers(model):
    return [l for l in model.layers if isinstance(l, layers.BatchNormalization)]


def head_layers(model):
    return [l for l in model.layers if l.name.startswith("head_")]


def _fix_missing_seeds(cfg, seed=None):
    """Give every layer that has a null `seed` an explicit integer one.

    tf_keras (Keras 2) initialises an unseeded RandomGenerator with
    `random.randint(1, 1e9)`.  On Python 3.12 `random.randint` rejects the
    float upper bound, so `clone_model` raises
    `TypeError: 'float' object cannot be interpreted as an integer`
    for any model containing an unseeded Dropout.  Supplying the seed in the
    config avoids that code path entirely.
    """
    if seed is None:
        seed = getattr(C, "SEED", 42)
    if isinstance(cfg, dict):
        inner = cfg.get("config")
        if isinstance(inner, dict) and "seed" in inner and inner["seed"] is None:
            inner["seed"] = int(seed)
        for v in cfg.values():
            _fix_missing_seeds(v, seed)
    elif isinstance(cfg, (list, tuple)):
        for v in cfg:
            _fix_missing_seeds(v, seed)
    return cfg


def clone(model):
    """Deep copy of a model (architecture + weights) so the base is never modified."""
    try:
        m = tf.keras.models.clone_model(model)
    except TypeError:
        # Python 3.12 + tf_keras unseeded-Dropout issue - rebuild from a
        # config in which every seed is an explicit integer.
        cfg = _fix_missing_seeds(copy.deepcopy(model.get_config()))
        m = model.__class__.from_config(cfg)
    m.set_weights(model.get_weights())
    return m


if __name__ == "__main__":
    m = build_model(**C.MODEL_CFG)
    m.summary()
    print("BN layers:", len(bn_layers(m)))
