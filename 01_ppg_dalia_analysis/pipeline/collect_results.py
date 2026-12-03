"""
collect_results.py  -  pack everything that must come back from the HPC.

    python collect_results.py                  (uses hpc_paths.WORK_ROOT)
    python collect_results.py --work C:\ppg\work --out C:\ppg\hpc_results.zip

Large intermediate files (base_model.keras, processed/*.npz, predictions.csv)
are EXCLUDED by default because they are big and already exist; add --everything
to include them too.
"""
import os, sys, zipfile, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hpc_paths as HP

KEEP_DIRS = ("tables", "figures", "origin_data", "robustness", "paper_pack")
KEEP_FILES = (".csv", ".txt", ".md", ".json", ".png", ".pdf", ".xlsx")
SKIP = ("predictions.csv", "base_model.keras")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=HP.WORK_ROOT)
    ap.add_argument("--out", default=None)
    ap.add_argument("--everything", action="store_true")
    a = ap.parse_args()
    work = os.path.abspath(a.work)
    out = a.out or os.path.join(os.path.dirname(work), "hpc_results.zip")
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for root, dirs, files in os.walk(work):
            rel = os.path.relpath(root, work)
            top = rel.split(os.sep)[0]
            for f in files:
                if not a.everything:
                    if top == "paper_pack":
                        pass                      # the paper pack goes in whole
                    elif f in SKIP or not f.endswith(KEEP_FILES):
                        continue
                    if top not in KEEP_DIRS and rel != "." and not root.endswith("folds") \
                       and "folds" in rel and f not in ("done.json", "cost.csv", "history.json"):
                        continue
                p = os.path.join(root, f)
                z.write(p, os.path.join("hpc_results", rel, f))
                n += 1
    print(f"{n} files -> {out}  ({os.path.getsize(out)/1e6:.1f} MB)")
    print("Copy this one file back and tell Claude it is ready.")


if __name__ == "__main__":
    main()
