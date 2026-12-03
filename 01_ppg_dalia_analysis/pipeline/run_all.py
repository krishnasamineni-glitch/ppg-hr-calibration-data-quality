"""
run_all.py  -  ONE command runs the whole study.

    python run_all.py --mode smoke      (2-3 min, synthetic data: checks that everything works)
    python run_all.py --mode quick      (~1 h on CPU, 3 subjects, real data: first real numbers)
    python run_all.py --mode full       (several hours on CPU, all 15 subjects: paper results)

Optional:
    --stage data|train|personalize|report|all     run only one stage (default all)
    --protocols chrono spread                     calibration protocols (default both)
    --no-int8                                     skip the INT8 evaluation (faster)
    --results DIR                                 write results somewhere else

Every stage is resumable: finished folds are skipped when you run the command again.
"""
import os
import sys
import argparse
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="quick", choices=list(C.RUN_MODES))
    ap.add_argument("--stage", default="all", choices=["all", "data", "train", "personalize", "report"])
    ap.add_argument("--protocols", nargs="+", default=["chrono", "spread"])
    ap.add_argument("--no-int8", action="store_true")
    ap.add_argument("--results", default=None)
    ap.add_argument("--folds", type=int, default=None, help="override number of LOSO folds")
    args = ap.parse_args()

    cfg = dict(C.RUN_MODES[args.mode])
    if args.results:
        C.OUTPUT_ROOT = os.path.abspath(args.results)
    elif args.mode == "smoke":
        C.OUTPUT_ROOT = os.path.join(C.PROJECT_DIR, "results_smoke")
    os.makedirs(C.OUTPUT_ROOT, exist_ok=True)
    if args.folds:
        cfg["n_folds"] = args.folds
    if args.no_int8:
        cfg["do_int8"] = False

    print("=" * 70)
    print(f" PPG personalization study   mode={args.mode}   stage={args.stage}")
    print(f" results folder: {C.OUTPUT_ROOT}")
    print("=" * 70)
    t_start = time.time()

    from ppgp import data as D
    if args.stage in ("all", "data"):
        print("\n[1/4] preparing data ...")
        D.prepare_all(synthetic=cfg["synthetic"])

    if args.stage in ("all", "train"):
        print("\n[2/4] LOSO training of the base model ...")
        from ppgp import train as T
        T.train_all(cfg["n_folds"], cfg["epochs"], cfg["batch"], cfg["patience"])

    if args.stage in ("all", "personalize"):
        print("\n[3/4] personalization + INT8 evaluation ...")
        from ppgp import personalize as P
        P.run_all(cfg["n_folds"], cfg["calib_seconds"], C.METHODS, args.protocols,
                  cfg["pers_epochs"], cfg["do_int8"])

    if args.stage in ("all", "report"):
        print("\n[4/4] tables and figures ...")
        from ppgp import report as R
        R.build_all()

    print(f"\nDONE in {(time.time() - t_start)/60:.1f} min.  Open {os.path.join(C.OUTPUT_ROOT, 'paper_tables.md')}")


if __name__ == "__main__":
    main()
