"""
hpc_run.py  -  one entry point for running this study on the HPC machine.

    python hpc_run.py --stage check
    python hpc_run.py --stage robustness
    python hpc_run.py --stage multiseed-personalize
    python hpc_run.py --stage multiseed-full
    python hpc_run.py --stage report
    python hpc_run.py --stage full-study          (only if you want to redo everything)

Paths are taken from hpc_paths.py, or from --data / --work on the command line.
Everything is resumable: finished subjects, folds and seeds are skipped.
"""
import os, sys, time, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# TensorFlow settings must be made BEFORE tensorflow is imported anywhere
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")   # same arithmetic on every CPU


def gpu_report():
    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass
    print(f"TensorFlow {tf.__version__}")
    print(f"GPUs visible: {len(gpus)}")
    for g in gpus:
        print("   ", g)
    if not gpus:
        print("   (no GPU found - the run will use the CPU, which is slower but correct)")
    return gpus


def main():
    import hpc_paths as HP
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["check", "smoke", "robustness", "multiseed-personalize",
                             "multiseed-full", "report", "full-study", "full-study-seeds",
                             "derived", "numbers"])
    ap.add_argument("--data", default=HP.DATASET_ROOT)
    ap.add_argument("--work", default=HP.WORK_ROOT)
    ap.add_argument("--n-schedules", type=int, default=30)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--primary-seed", type=int, default=42,
                    help="the seed whose run supplies the numbers quoted in the manuscript")
    a = ap.parse_args()

    os.environ["PPG_DALIA_ROOT"] = a.data
    import config as C
    C.OUTPUT_ROOT = os.path.abspath(a.work)
    os.makedirs(C.OUTPUT_ROOT, exist_ok=True)

    # when the study has been run per seed, the robustness stage works on the
    # primary seed's folder
    seed_dir = os.path.join(C.OUTPUT_ROOT, f"seed{a.primary_seed}")
    if a.stage in ("robustness", "smoke") and os.path.isdir(os.path.join(seed_dir, "folds")):
        C.OUTPUT_ROOT = seed_dir

    print("=" * 70)
    print(f" stage        : {a.stage}")
    print(f" dataset root : {a.data}")
    print(f" work / results: {C.OUTPUT_ROOT}")
    print("=" * 70, flush=True)
    t0 = time.time()

    if a.stage == "check":
        gpus = gpu_report()
        print("\ndataset :", "FOUND" if C.find_data_root() else "NOT FOUND", "->", C.find_data_root())
        folds = os.path.join(C.OUTPUT_ROOT, "folds")
        n_models = len([d for d in os.listdir(folds)
                        if os.path.exists(os.path.join(folds, d, "base_model.keras"))]) \
            if os.path.isdir(folds) else 0
        proc = os.path.join(C.OUTPUT_ROOT, "processed")
        n_proc = len([f for f in os.listdir(proc) if f.endswith(".npz")]) if os.path.isdir(proc) else 0
        print(f"prepared subjects (processed/*.npz) : {n_proc} / 15")
        print(f"base models (folds/*/base_model.keras) : {n_models} / 15")
        for s in (42, 1, 2):
            sd = os.path.join(os.path.dirname(C.OUTPUT_ROOT) if os.path.basename(C.OUTPUT_ROOT).startswith("seed")
                              else C.OUTPUT_ROOT, f"seed{s}")
            fl = os.path.join(sd, "folds")
            if os.path.isdir(fl):
                k = len([d for d in os.listdir(fl)
                         if os.path.exists(os.path.join(fl, d, "base_model.keras"))])
                print(f"seed folder seed{s}: {k} / 15 base models")
        if n_models == 15 and n_proc == 15:
            print("\nEverything the new experiments need is in place.")
        else:
            print("\nCopy hpc_input.zip into the work folder, or run --stage full-study first.")
        import numpy, pandas, scipy, sklearn, matplotlib
        print(f"\nnumpy {numpy.__version__}, pandas {pandas.__version__}, scipy {scipy.__version__}, "
              f"sklearn {sklearn.__version__}, matplotlib {matplotlib.__version__}")
        return

    gpu_report()

    if a.stage == "smoke":
        # a five-minute rehearsal of both experiments on two subjects
        smoke = os.path.join(C.OUTPUT_ROOT, "robustness_smoke")
        os.makedirs(smoke, exist_ok=True)
        import schedule_robustness as SR
        sys.argv = ["schedule_robustness.py", "--n-schedules", "2", "--subjects", "S1", "S2",
                    "--pers-epochs", "5", "--results", C.OUTPUT_ROOT, "--outdir", smoke]
        SR.main()
        import multiseed as MS
        sys.argv = ["multiseed.py", "--stage", "personalize", "--seeds", "1",
                    "--pers-epochs", "5", "--subjects", "S1", "S2",
                    "--results", C.OUTPUT_ROOT, "--outdir", smoke]
        MS.main()
        print("\nSMOKE TEST PASSED - both experiments run end to end on this machine.")
        print(f"(its throw-away output is in {smoke}; you may delete that folder)")

    elif a.stage == "robustness":
        import schedule_robustness as SR
        sys.argv = ["schedule_robustness.py", "--n-schedules", str(a.n_schedules),
                    "--results", C.OUTPUT_ROOT]
        SR.main()

    elif a.stage in ("multiseed-personalize", "multiseed-full"):
        import multiseed as MS
        st = "personalize" if a.stage.endswith("personalize") else "full"
        sys.argv = ["multiseed.py", "--stage", st, "--seeds"] + [str(s) for s in a.seeds] + \
                   ["--results", C.OUTPUT_ROOT]
        MS.main()

    elif a.stage == "report":
        from ppgp import report as R
        R.build_all()

    elif a.stage == "full-study-seeds":
        # A complete, uniform study for every seed: prepare the windows once,
        # then train + personalize + report separately for each seed.
        import shutil
        from ppgp import data as D
        cfg = dict(C.RUN_MODES["full"])
        roots = {s: os.path.join(C.OUTPUT_ROOT, f"seed{s}") for s in a.seeds}
        first = roots[a.seeds[0]]
        C.OUTPUT_ROOT = first
        os.makedirs(first, exist_ok=True)
        print(f"\n=== preparing windows once, in {first} ===", flush=True)
        D.prepare_all(synthetic=False)
        src = os.path.join(first, "processed")
        for s in a.seeds[1:]:
            dst = os.path.join(roots[s], "processed")
            os.makedirs(dst, exist_ok=True)
            for f in os.listdir(src):
                if not os.path.exists(os.path.join(dst, f)):
                    shutil.copy(os.path.join(src, f), os.path.join(dst, f))
        base_seed = C.SEED
        for s in a.seeds:
            C.OUTPUT_ROOT = roots[s]
            C.SEED = base_seed if s == 42 else 1000 * s
            print(f"\n================ SEED {s}  (config.SEED = {C.SEED}) ================")
            print(f"  folder: {C.OUTPUT_ROOT}", flush=True)
            from ppgp import train as T
            T.train_all(cfg["n_folds"], cfg["epochs"], cfg["batch"], cfg["patience"])
            from ppgp import personalize as P
            P.run_all(cfg["n_folds"], cfg["calib_seconds"], C.METHODS, ["chrono", "spread"],
                      cfg["pers_epochs"], cfg["do_int8"])
            from ppgp import report as R
            R.build_all()
        C.SEED = base_seed
        print("\nAll seeds finished. Primary seed folder:", roots.get(a.primary_seed, first))

    elif a.stage == "derived":
        # everything that is computed from a finished run and quoted in the paper
        primary = os.path.join(C.OUTPUT_ROOT, f"seed{a.primary_seed}")
        if not os.path.isdir(primary):
            primary = C.OUTPUT_ROOT
        print("derived quantities for:", primary, flush=True)
        import subprocess
        for cmd in [[sys.executable, "dataset_summary.py", "--results", primary],
                    [sys.executable, "ba_export.py", "--results", primary],
                    [sys.executable, "tflite_diff_v2.py", "--subject", "S5", "--results", primary]]:
            print("\n$", " ".join(cmd), flush=True)
            subprocess.run(cmd, cwd=HERE, check=False)

    elif a.stage == "numbers":
        primary = os.path.join(C.OUTPUT_ROOT, f"seed{a.primary_seed}")
        if not os.path.isdir(primary):
            primary = C.OUTPUT_ROOT
        import subprocess
        subprocess.run([sys.executable, "manuscript_numbers.py", "--results", primary,
                        "--work", C.OUTPUT_ROOT], cwd=HERE, check=False)

    elif a.stage == "full-study":
        cfg = dict(C.RUN_MODES["full"])
        from ppgp import data as D
        D.prepare_all(synthetic=False)
        from ppgp import train as T
        T.train_all(cfg["n_folds"], cfg["epochs"], cfg["batch"], cfg["patience"])
        from ppgp import personalize as P
        P.run_all(cfg["n_folds"], cfg["calib_seconds"], C.METHODS, ["chrono", "spread"],
                  cfg["pers_epochs"], cfg["do_int8"])
        from ppgp import report as R
        R.build_all()

    print(f"\nDONE in {(time.time()-t0)/60:.1f} min.  Results in {C.OUTPUT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
