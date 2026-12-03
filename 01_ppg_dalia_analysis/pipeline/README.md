# Few-Shot Personalization of a Wrist-PPG Heart-Rate CNN — complete, runnable study

This folder contains everything needed to reproduce every table and figure of the paper
*"How Much Calibration Does a Wearable PPG Heart-Rate Network Need? Lightweight Per-Subject
Personalization of a Quantized Residual 1-D CNN"* (target: IEEE Transactions on Instrumentation
and Measurement).

The scientific question is deliberately narrow:

> Starting from a subject-independent (LOSO) residual 1-D CNN, how much accuracy is gained by
> personalizing it with only a few seconds of the new user's own data, which parameters should be
> personalized, is a label-free variant enough, and does the gain survive INT8 quantization?

Nothing here needs a GPU, an FPGA or any special hardware. A normal Windows laptop is enough.

---------------------------------------------------------------------------------------------------

## 1. What is inside

| file / folder | purpose |
|---|---|
| `check_setup.py` | run first — checks Python, libraries and whether the dataset is found |
| `run_all.py` | **one command runs the whole study** (`--mode smoke / quick / full`) |
| `run_all.bat` | Windows double-click version of the above |
| `config.py` | every setting (dataset path, window length, calibration lengths, epochs …) |
| `ppgp/data.py` | loading, filtering, resampling and windowing of PPG-DaLiA |
| `ppgp/model.py` | the residual 1-D CNN (≈295 k parameters, 12 BatchNorm layers) |
| `ppgp/train.py` | leave-one-subject-out training of the base model (resumable) |
| `ppgp/personalize.py` | the 7 personalization operators and the 2 calibration protocols |
| `ppgp/quantize.py` | INT8 TensorFlow-Lite conversion and evaluation |
| `ppgp/report.py` | builds every table (CSV + Markdown) and figure (PNG) of the paper |
| `export_board_package.py` | optional: exports INT8 models + a runner script for a PYNQ / ARM board |
| `tests/smoke_test.py` | runs everything on synthetic data to prove the installation works |
| `requirements.txt` | pinned library versions |

## 2. Install (once)

1. Install **Python 3.11** (3.9 or 3.10 also work; 3.12 does *not* work with TensorFlow 2.15).
2. Open a terminal (Windows: *Command Prompt* or *Anaconda Prompt*) in this folder and run

```
python -m venv venv
venv\Scripts\activate            (Linux/macOS:  source venv/bin/activate)
pip install -r requirements.txt
```

3. Put the PPG-DaLiA dataset folder `PPG_FieldStudy` (containing `S1 … S15`, each with `Sx.pkl`)
   in one of the places listed in `config.py` → `CANDIDATE_DATA_ROOTS`, **or** set the environment
   variable `PPG_DALIA_ROOT` to that folder. The dataset is free:
   https://archive.ics.uci.edu/dataset/495/ppg+dalia

4. Check:

```
python check_setup.py
```

## 3. Run

```
python tests/smoke_test.py          # ~10 min, synthetic data, proves that everything works
python run_all.py --mode quick      # ~1-2 h CPU, 3 subjects on the real data
python run_all.py --mode full       # all 15 subjects, all calibration lengths  (paper results)
```

`full` takes roughly 8-16 hours on a laptop CPU (about 30-45 min per subject for training plus
15-20 min per subject for personalization + INT8 evaluation; a GPU makes training several times
faster). It is **resumable**: if the computer is switched off, run the same command again and
finished subjects are skipped.

Results appear in `results/`:

```
results/paper_tables.md          <- every table of the paper, ready to paste
results/tables/*.csv             <- the same tables as CSV
results/figures/*.png            <- 6 figures (F1-F6), each ONE combined multi-panel
                                     image with every operator plotted together in the
                                     same axes (protocols/precisions are side-by-side
                                     panels inside that one image, not separate files)
results/origin_data/              <- the data behind every panel of every figure, as
                                     one CSV per panel PLUS one Excel workbook
                                     (origin_plot_data.xlsx, one sheet per panel) -
                                     import these into OriginLab (or Excel/any tool) to
                                     redraw the figures in a different style if wanted
results/folds/fold_Sx/           <- per-subject models, predictions, costs
```

F1 = MAE vs calibration length, F2 = per-subject MAE, F3 = Bland-Altman, F4 = per-activity
MAE, F5 = FP32 vs INT8 retention, F6 = LOSO training curves (all folds in one plot).

Optional board latency (PYNQ-Z2 or any ARM Linux board with `tflite-runtime`):

```
python export_board_package.py --subject S1 --methods OFFSET AFP SOA_AFP
# copy results/board_package to the board and run:  python3 pynq_run.py
```

## 4. The experiment in one page

**Data.** PPG-DaLiA, 15 subjects, wrist PPG (64 Hz) + 3-axis wrist accelerometer (32 Hz → 64 Hz),
ECG-derived heart-rate reference every 2 s. 8-s windows, 2-s hop, 4 input channels.
PPG band-pass 0.5–8 Hz. Channel normalisation from the training subjects of each fold only.

**Base model.** Residual 1-D CNN (stem 7-tap conv, four residual stages of 32/64/96/128 channels,
global average pooling, 64-unit head). Loss = MAE. Trained leave-one-subject-out: 13 subjects
train, 1 subject validation (early stopping), 1 subject test. 15 folds.

**Calibration protocols** (how the new user's data is obtained).

* `chrono` — the first C seconds of the recording (C = 30, 60, 120, 180, 300 s). Test = every
  window that starts after 300 s. Realistic "calibrate once when you put the watch on".
* `spread` — C seconds taken as 30-s blocks evenly spread over the recording ("calibrate a few
  times during the day"). Test = all windows outside every candidate block (+8 s guard), identical
  for every C.

**Personalization operators** (all start from the fold's frozen base model).

| name | what is changed | labels needed | parameters |
|---|---|---|---|
| BASE | nothing | – | 0 |
| OFFSET | output bias = mean calibration error | yes | 1 |
| SOA | BatchNorm running mean/variance re-estimated (shrunk toward population stats) | **no** | 0 trainable |
| AFP | BatchNorm scale γ and shift β of all 12 BN layers + output bias, trained by gradient descent | yes | 1 921 (0.65 %) |
| SOA_AFP | SOA followed by AFP | yes | 1 921 |
| HEAD | only the two dense head layers | yes | 8 321 |
| FULL | every weight, small learning rate | yes | 292 737 |

**Deployment.** Every model (base and personalized) is converted to full-INT8 TensorFlow-Lite and
evaluated again with the TFLite interpreter, so every accuracy number exists in FP32 and INT8.

**Metrics / statistics.** MAE and RMSE per subject, Pearson r, Bland-Altman bias and limits of
agreement, % of windows within 5 bpm, per-activity MAE, Wilcoxon signed-rank and paired t-test
against BASE across the 15 subjects, parameters/bytes updated and personalization time.

## 5. Changing things

* Different calibration lengths → `config.CALIB_SECONDS`.
* Faster run → `python run_all.py --mode full --protocols chrono --no-int8`.
* Only one stage → `--stage train`, `--stage personalize`, `--stage report`.
* Re-run personalization with new settings → delete `results/folds/fold_Sx/personalize_done.json`.

## 6. Software versions used for development

Python 3.11, TensorFlow 2.15.1, NumPy 1.26.4, SciPy 1.11, scikit-learn 1.4, pandas 2.2,
matplotlib 3.8. CPU only.
