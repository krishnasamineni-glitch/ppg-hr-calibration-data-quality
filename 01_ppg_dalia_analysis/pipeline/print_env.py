"""Print the exact package versions of this machine (run it on the PC that
trained the models, and install the same versions on the HPC)."""
import sys, platform
print("python  ", sys.version.split()[0], platform.platform())
for m in ["tensorflow", "tf_keras", "numpy", "pandas", "scipy", "sklearn", "matplotlib"]:
    try:
        mod = __import__(m)
        print(f"{m:12s}", getattr(mod, "__version__", "?"))
    except Exception as e:
        print(f"{m:12s} NOT INSTALLED ({e.__class__.__name__})")
try:
    import tensorflow as tf
    print("GPUs:", tf.config.list_physical_devices("GPU"))
except Exception as e:
    print("GPU check failed:", e)
