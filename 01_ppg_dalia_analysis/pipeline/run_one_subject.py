"""
run_one_subject.py - personalize + evaluate ONE subject.

Used by the notebook (Paper2_Rerun.ipynb) so that folds can be run one at a
time with intermediate inspection, or several at once in separate processes.

    python run_one_subject.py S4
    python run_one_subject.py S4 --mode full --threads 2 --no-int8

Because each fold writes its own personalize_done.json, running this is exactly
equivalent to the corresponding part of `run_all.py --stage personalize`, and is
resumable in the same way.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subject")
    ap.add_argument("--mode", default="full")
    ap.add_argument("--threads", type=int, default=0,
                    help="TensorFlow threads for this process. Set this when running "
                         "several subjects at once, or the processes fight for cores.")
    ap.add_argument("--no-int8", action="store_true")
    ap.add_argument("--results", default=None)
    ap.add_argument("--protocols", nargs="+", default=["chrono", "spread"])
    args = ap.parse_args()

    # thread limits must be set before TensorFlow is imported
    if args.threads > 0:
        for v in ("OMP_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
            os.environ[v] = str(args.threads)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    import config as C
    if args.results:
        C.OUTPUT_ROOT = os.path.abspath(args.results)
    os.makedirs(C.OUTPUT_ROOT, exist_ok=True)

    import tensorflow as tf
    if args.threads > 0:
        try:
            tf.config.threading.set_intra_op_parallelism_threads(args.threads)
            tf.config.threading.set_inter_op_parallelism_threads(max(1, args.threads // 2))
        except RuntimeError:
            pass   # already initialised

    cfg = dict(C.RUN_MODES[args.mode])
    if args.no_int8:
        cfg["do_int8"] = False

    from ppgp import personalize as P
    t = time.time()
    print(f"[{args.subject}] start  budgets={cfg['calib_seconds']}  int8={cfg['do_int8']}  "
          f"protocols={args.protocols}")
    P.run_fold(args.subject, cfg["calib_seconds"], C.METHODS, args.protocols,
               cfg["pers_epochs"], cfg["do_int8"], verbose=1)
    print(f"[{args.subject}] finished in {(time.time() - t) / 60:.1f} min")


if __name__ == "__main__":
    main()
