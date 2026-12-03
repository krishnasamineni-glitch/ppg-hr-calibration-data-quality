"""
tflite_diff.py - measure what personalization actually changes in the DEPLOYED
INT8 model.

Why this exists
---------------
The manuscript claimed that a device can "flash one model and store 7.5 kB of
per-wearer state".  That did not follow from anything measured: the pipeline
only recorded that the personalized and un-personalized TFLite files have the
same SIZE.  It says nothing about WHERE they differ, and there is a real reason
to doubt the claim - TensorFlow Lite folds each batch-normalization layer into
the convolution before it, so the 1 921 affine parameters AFP updates do not
survive as a separate block in the deployed graph.  They are absorbed into the
convolution weights and biases.

This script answers the question by measurement.  For one subject it builds the
BASE and AFP models, converts both to full-integer INT8, and compares the two
flatbuffers tensor by tensor:

    * how many tensors exist, and how many differ
    * which tensors differ, their shapes and their byte counts
    * the total number of bytes that differ - the true per-wearer payload if a
      device stores the deployed weights directly
    * the quantization scales, since BN folding changes the weight range and
      therefore the per-channel scales as well

Run it AFTER the base models exist:

    python tflite_diff.py --subject S5
    python tflite_diff.py --subject S5 --results "D:\\...\\paper2 results v3 clean"

Writes  <results>\\tables\\T11_tflite_payload.csv  and prints a summary.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="S5")
    ap.add_argument("--calib-sec", type=int, default=300)
    ap.add_argument("--protocol", default="spread")
    ap.add_argument("--results", default=None)
    args = ap.parse_args()
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    import numpy as np
    import pandas as pd
    import config as C
    if args.results:
        C.OUTPUT_ROOT = os.path.abspath(args.results)
    import tensorflow as tf
    from ppgp import data as D, personalize as P, quantize as Q

    fd = os.path.join(C.OUTPUT_ROOT, "folds", f"fold_{args.subject}")
    base = tf.keras.models.load_model(os.path.join(fd, "base_model.keras"))
    norm = np.load(os.path.join(fd, "norm.npz"))
    X, y, act, t0 = D.load_subject_windows(args.subject)
    X = D.normalise(X, norm["mean"], norm["std"])

    max_c = max(C.CALIB_SECONDS)
    cal_idx, _ = P.make_split(t0, args.protocol, args.calib_sec, max_c)
    Xc, yc = X[cal_idx], y[cal_idx]

    import json
    info = json.load(open(os.path.join(fd, "done.json")))
    rep = D.stack_subjects(info["train"][:3], norm["mean"], norm["std"])[0]
    rep = rep[np.random.default_rng(0).choice(len(rep), min(300, len(rep)), replace=False)]

    print(f"subject {args.subject}, protocol {args.protocol}, C = {args.calib_sec} s, "
          f"{len(cal_idx)} calibration windows")

    tf.keras.utils.set_random_seed(C.SEED)
    m_base, _, _ = P.personalize(base, "BASE", Xc, yc, C.RUN_MODES["full"]["pers_epochs"])
    tfl_base, _ = Q.to_int8_tflite(m_base, rep, n_timing=0)

    base = tf.keras.models.load_model(os.path.join(fd, "base_model.keras"))
    tf.keras.utils.set_random_seed(C.SEED)
    m_afp, n_upd, _ = P.personalize(base, "AFP", Xc, yc, C.RUN_MODES["full"]["pers_epochs"])
    tfl_afp, _ = Q.to_int8_tflite(m_afp, rep, n_timing=0)

    print(f"AFP updated {n_upd} float parameters "
          f"({4 * n_upd / 1024:.2f} kB of FP32 state)")
    print(f"TFLite size: BASE {len(tfl_base) / 1024:.3f} kB, "
          f"AFP {len(tfl_afp) / 1024:.3f} kB")

    def tensors(buf):
        """Return {index: (value, detail, is_param)} for every tensor.

        A tensor is a STORED PARAMETER only if it is never produced by an op
        and is not a graph input.  Everything else is an activation buffer:
        runtime scratch memory whose contents after allocate_tensors() are
        meaningless and must NOT be compared.  (An earlier version of this
        script compared those buffers too and grossly over-counted the
        differences - it reported int8 weights as changed when they were
        not.)  Tensors are keyed by index, not name, because TFLite leaves
        some tensor names empty."""
        it = tf.lite.Interpreter(model_content=buf)
        it.allocate_tensors()
        produced, consumed = set(), set()
        for op in it._get_ops_details():
            produced.update(int(i) for i in op["outputs"] if i >= 0)
            consumed.update(int(i) for i in op["inputs"] if i >= 0)
        graph_inputs = {int(d["index"]) for d in it.get_input_details()}
        out = {}
        for d in it.get_tensor_details():
            idx = int(d["index"])
            # a stored parameter is read by some op, written by none, and is
            # not the graph input; this excludes activations AND interpreter
            # scratch (im2col temporaries), which are never op inputs
            is_param = (idx in consumed and idx not in produced
                        and idx not in graph_inputs)
            try:
                val = it.get_tensor(idx)
            except ValueError:
                val = None
            # key by name where the converter gave one; unnamed tensors fall
            # back to their index (the two graphs are structurally identical,
            # so indices line up - checked below via dtype and shape)
            key = d["name"] if d["name"] else f"<unnamed #{idx}>"
            if key in out:
                key = f"{key} #{idx}"
            out[key] = (val, d, is_param)
        return out

    tb, ta = tensors(tfl_base), tensors(tfl_afp)
    common = [k for k in tb if k in ta
              and tuple(tb[k][1]["shape"]) == tuple(ta[k][1]["shape"])
              and tb[k][1]["dtype"] == ta[k][1]["dtype"]]
    unmatched = (len(tb) - len(common), len(ta) - len(common))
    if unmatched != (0, 0):
        print(f"WARNING: {unmatched[0]} BASE and {unmatched[1]} AFP tensors could not be "
              f"matched by name/shape/dtype and are excluded")
    rows = []
    for k in common:
        a, da, is_param = tb[k]
        b = ta[k][0]
        sc = np.asarray(da.get("quantization_parameters", {}).get("scales", []))
        sa = np.asarray(ta[k][1].get("quantization_parameters", {}).get("scales", []))
        scale_diff = bool(sc.size and sa.size and (sc.shape != sa.shape or not np.allclose(sc, sa)))
        if is_param and a is not None and b is not None:
            if a.shape != b.shape:
                nd = int(a.size)
            else:
                nd = int((a != b).sum())
            vals_differ = nd > 0
        else:
            nd, vals_differ = 0, False          # activations: values not compared
        rows.append(dict(tensor=k,
                         kind="parameter" if is_param else "activation",
                         dtype=str(da["dtype"].__name__ if hasattr(da["dtype"], "__name__") else da["dtype"]),
                         shape="x".join(map(str, da["shape"])) if len(da["shape"]) else "scalar",
                         n_values=int(np.prod(da["shape"])) if len(da["shape"]) else 1,
                         bytes=int(a.nbytes) if a is not None else 0,
                         values_differ=vals_differ, n_values_differing=nd,
                         itemsize=int(a.dtype.itemsize) if a is not None else 0,
                         scale_differs=scale_diff))
    df = pd.DataFrame(rows)
    params = df[df.kind == "parameter"]
    diff_p = params[params.values_differ]
    n_diff = len(diff_p)
    diff_bytes = int((diff_p.n_values_differing * diff_p.itemsize).sum())
    df = df.sort_values(["kind", "values_differ", "bytes"], ascending=[False, False, False])
    tdir = os.path.join(C.OUTPUT_ROOT, "tables")
    os.makedirs(tdir, exist_ok=True)
    out = os.path.join(tdir, "T11_tflite_payload.csv")
    df.to_csv(out, index=False)

    acts = df[df.kind == "activation"]
    by_dtype = diff_p.groupby("dtype").agg(n_tensors=("tensor", "size"),
                                           n_vals=("n_values_differing", "sum"))
    print()
    print(f"tensors in the graph                     : {len(common)}")
    print(f"  stored parameter tensors               : {len(params)}")
    print(f"  activation/scratch buffers (not compared): {len(acts)}")
    print(f"parameter tensors whose VALUES differ    : {n_diff}")
    for dt, r in by_dtype.iterrows():
        print(f"    {dt:8s}: {int(r['n_tensors']):3d} tensors, {int(r['n_vals']):6d} values")
    print(f"changed stored values, in bytes          : {diff_bytes} ({diff_bytes / 1024:.2f} kB)")
    print(f"quantization-scale arrays changed        : {int(df.scale_differs.sum())} tensors "
          f"({int(params.scale_differs.sum())} parameter, {int(acts.scale_differs.sum())} activation)")
    i8 = params[params.dtype == "int8"]
    print(f"int8 weight tensors                      : {len(i8)}, "
          f"of which {int(i8.values_differ.sum())} have any changed value")
    print(f"FP32 affine state AFP updates            : {4 * n_upd} bytes ({4 * n_upd / 1024:.2f} kB)")
    print()
    print("parameter tensors whose values differ:")
    for _, r in diff_p.sort_values("bytes", ascending=False).iterrows():
        print(f"  {str(r['tensor'])[:40]:40s} {r['dtype']:6s} {r['shape']:>10s} "
              f"{int(r['n_values_differing']):6d} of {int(r['n_values']):6d} values"
              f"{'  [scale changed]' if r['scale_differs'] else ''}")
    print()
    print(f"full table written to {out}")
    print()
    print("Reading: with per-channel symmetric weight quantization, folding a "
          "batch-norm scale into a convolution multiplies each output channel by a "
          "constant, which the per-channel quantization scale absorbs exactly, so "
          "the int8 weight VALUES are unchanged and only their scales move. The "
          "batch-norm shift, and every bias whose input scale moved, lands in the "
          "int32 bias tensors. The stored payload is therefore the changed int32 "
          "biases plus the changed quantization scales, not the int8 weights.")


if __name__ == "__main__":
    main()
