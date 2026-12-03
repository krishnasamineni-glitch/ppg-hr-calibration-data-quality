"""
setup_paths.py  -  finds the dataset and writes hpc_paths.py for you.

    python setup_paths.py                       (search this machine)
    python setup_paths.py --data "C:\\ppg\\PPG_FieldStudy" --work "C:\\ppg\\work"

A folder counts as the dataset when it contains S1\\S1.pkl.  The work folder is
created if it does not exist.  Nothing from any other machine is needed.
"""
import os, sys, argparse, string

HERE = os.path.dirname(os.path.abspath(__file__))


def is_dataset(p):
    try:
        return os.path.isfile(os.path.join(p, "S1", "S1.pkl"))
    except Exception:
        return False


def search():
    seen, hits = set(), []
    roots = []
    if os.name == "nt":
        for d in string.ascii_uppercase:
            r = f"{d}:\\"
            if os.path.isdir(r):
                roots.append(r)
    else:
        roots = ["/", os.path.expanduser("~")]
    names = ("ppg", "dataset", "data", "field", "dalia", "veeraswamy", "download", "documents", "home", "users")
    for root in roots:
        for cur, dirs, files in os.walk(root):
            depth = cur.rstrip("\\/").count(os.sep)
            if depth > 5:
                dirs[:] = []
                continue
            # only descend into plausible folders, so the walk stays quick
            dirs[:] = [d for d in dirs
                       if not d.startswith((".", "$")) and
                       (depth < 2 or any(n in d.lower() for n in names) or "ppg" in cur.lower())]
            if cur in seen:
                continue
            seen.add(cur)
            if is_dataset(cur):
                hits.append(cur)
                dirs[:] = []
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--work", default=None)
    a = ap.parse_args()

    data = a.data
    if data and not is_dataset(data):
        print(f"!! {data} does not contain S1\\S1.pkl")
        data = None
    if not data:
        print("searching this machine for the PPG-DaLiA folder (S1\\S1.pkl) ...", flush=True)
        hits = search()
        if not hits:
            print("\n!! dataset not found.")
            print("   Run again with the path, for example:")
            print('   python setup_paths.py --data "C:\\ppg\\PPG_FieldStudy"')
            sys.exit(1)
        for h in hits:
            print("   found:", h)
        data = hits[0]

    work = a.work or os.path.join(os.path.splitdrive(data)[0] or "C:", os.sep, "ppg", "work")
    os.makedirs(work, exist_ok=True)

    with open(os.path.join(HERE, "hpc_paths.py"), "w", encoding="utf-8") as f:
        f.write('"""hpc_paths.py - written by setup_paths.py."""\n')
        f.write(f'DATASET_ROOT = r"{data}"\n')
        f.write(f'WORK_ROOT    = r"{work}"\n')
    print("\nhpc_paths.py written:")
    print("   DATASET_ROOT =", data)
    print("   WORK_ROOT    =", work)
    free = None
    try:
        import shutil
        free = shutil.disk_usage(work).free / 1e9
    except Exception:
        pass
    if free is not None:
        print(f"   free space on that drive: {free:.0f} GB", end="")
        print("   -- at least 30 GB is recommended" if free < 30 else "   (enough)")


if __name__ == "__main__":
    main()
