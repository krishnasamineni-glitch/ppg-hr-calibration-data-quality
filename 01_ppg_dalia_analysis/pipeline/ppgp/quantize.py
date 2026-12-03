"""
ppgp/quantize.py
================
Full-integer (INT8) post-training quantization with TensorFlow Lite and
evaluation with the TFLite interpreter.  The produced .tflite files are the
same kind of artifact that runs on an embedded ARM / PYNQ processing system.
"""
import time
import numpy as np
import tensorflow as tf


def to_int8_tflite(model, rep_X, n_timing=50):
    """Convert a Keras model to full-INT8 TFLite. Returns (bytes, ms_per_window)."""
    rep_X = np.asarray(rep_X, np.float32)

    def rep_gen():
        for i in range(len(rep_X)):
            yield [rep_X[i:i + 1]]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_gen
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    tfl = conv.convert()
    # timing
    ms = -1.0
    if n_timing > 0:
        t = time.time()
        _ = tflite_predict(tfl, rep_X[:n_timing])
        ms = 1000.0 * (time.time() - t) / max(1, min(n_timing, len(rep_X)))
    return tfl, ms


def tflite_predict(tfl_bytes, X, num_threads=1):
    interp = tf.lite.Interpreter(model_content=tfl_bytes, num_threads=num_threads)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    s_in, z_in = inp["quantization"]
    s_out, z_out = out["quantization"]
    preds = np.empty(len(X), np.float32)
    for i in range(len(X)):
        xq = np.round(X[i:i + 1] / s_in + z_in).clip(-128, 127).astype(np.int8)
        interp.set_tensor(inp["index"], xq)
        interp.invoke()
        yq = interp.get_tensor(out["index"]).astype(np.float32)
        preds[i] = ((yq - z_out) * s_out).reshape(-1)[0]
    return preds


def save_tflite(tfl_bytes, path):
    with open(path, "wb") as f:
        f.write(tfl_bytes)
