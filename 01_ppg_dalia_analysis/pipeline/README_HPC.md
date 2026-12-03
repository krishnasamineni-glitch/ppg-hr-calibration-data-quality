# HPC లో Paper-2 experiments — పూర్తి గైడ్

*(ఏమీ తెలియని వ్యక్తి కూడా అనుసరించగలిగేలా. మీ PC తో పని లేదు — నేరుగా HPC లో మొదలుపెట్టవచ్చు.)*

---

## భాగం 0 — ఏమి చేస్తున్నాం, ఎందుకు

**అన్నీ HPC లోనే, మొదటి నుంచి, ఒకే environment లో** run చేస్తున్నాం. మీ PC నుంచి ఏ file, ఏ version కూడా అవసరం లేదు:

| ఏది | ఎక్కడ |
|---|---|
| మొత్తం study — data preparation, LOSO training, personalization, tables, figures | HPC, **seed 42** (ఇదే manuscript లో report చేసే ప్రధాన run) |
| అదే study మళ్ళీ, **seed 1** మరియు **seed 2** తో | HPC (seed robustness కోసం) |
| Schedule robustness — 30 random distributed schedules | HPC, seed 42 models మీద |
| Dataset table, Bland–Altman, TFLite tensor diff | HPC, seed 42 run నుంచి |

**ఎందుకు ఒకే machine లో అన్నీ?** ఒక seed మీ PC లో, మిగిలినవి HPC లో run చేస్తే — రెండు machines లో
processor, TensorFlow build, math libraries వేరు కాబట్టి — results లో వచ్చే తేడా *seed వల్లనా*
లేక *machine వల్లనా* అని చెప్పలేము. Reviewer సరిగ్గా ఈ ప్రశ్నే అడుగుతాడు. అందుకే అన్నీ HPC లోనే.

**Manuscript లో ఏమి మారుతుంది?** — **సంఖ్యలు మాత్రమే.** Paper నిర్మాణం, sections, figures, tables,
వాదన, references అన్నీ అలాగే ఉంటాయి. కొన్ని వాక్యాలు మాత్రం కొత్త సంఖ్యలకు తగ్గట్టు కొద్దిగా
మారతాయి (ఉదా: ఏ subject ఎంత improve అయింది, p-value 0.05 ని దాటిందా లేదా, equivalence నిలిచిందా).
అది నేను చూసుకుంటాను: HPC ఇచ్చే `manuscript_numbers.md` file లో paper లో ఉన్న ప్రతి సంఖ్యా
ఒకచోట ఉంటుంది, దాని ప్రకారం v9 ని తయారుచేస్తాను.

**సమయం:** CPU మీద మొత్తం సుమారు **30–40 గంటలు** (ఒక్కో seed కి 8–10 గంటలు).
Linux + GPU అయితే **4–6 గంటలు**. ఒక్కసారి start చేస్తే మీరు ముందు కూర్చోనవసరం లేదు.

**అన్నీ log లో భద్రంగా ఉంటాయి.** ఏ command ఎప్పుడు run అయింది, ఎంత సేపు పట్టింది, ఏ output
వచ్చింది — అంతా రికార్డు అవుతుంది. Run అయ్యాక `paper_pack` అనే folder తయారవుతుంది; అందులో
paper రాయడానికి కావాల్సినవన్నీ ఒకేచోట ఉంటాయి:

| File / folder | ఏమిటి |
|---|---|
| `manuscript_numbers.md` / `.json` | paper లో quote చేసే **ప్రతి సంఖ్యా** ఒకేచోట |
| `tables/`, `tables_markdown.md` | అన్ని results tables (CSV + markdown) |
| `latex_data/` | figures ని మళ్ళీ గీయడానికి కావాల్సిన `.dat` files |
| `figures/` | ఆ run తయారుచేసిన PNG figures |
| `robustness/` | schedule robustness, seed comparison summaries |
| `00_ENVIRONMENT.txt` | machine, package versions, ఒక్కో seed training సమయం |
| `command_manifest.csv` | run అయిన ప్రతి command, exit code, నిమిషాలు |
| `hpc_run_log.txt` | మొత్తం console output |

## భాగం A — HPC కి కావాల్సినవి (మీ PC అవసరం లేదు)

HPC లో అన్నీ కొత్తగా train అవుతాయి, కాబట్టి **మీ PC నుంచి ఏ file పంపాల్సిన అవసరం లేదు**.
Package versions ఇప్పటికే `requirements_hpc.txt` లో fix చేసి ఉన్నాయి
(python 3.12.4, tensorflow 2.17.0, tf_keras 2.17.0, numpy 1.26.4, pandas 2.2.2,
scipy 1.13.1, scikit-learn 1.4.2, matplotlib 3.8.4) — మీరు ఏమీ చూడక్కర్లేదు.

HPC లో ఉండాల్సినవి రెండే:
1. **`PPG_HPC.zip`** — ఈ package
2. **Dataset** — `S1` … `S15` folders ఉన్న folder (మీరు already పెట్టారు)

---

## భాగం B — C: drive లో folders (5 నిమిషాలు)

### B1. కొత్త folder
File Explorer → `This PC` → `Local Disk (C:)` → ఖాళీ చోట right-click → **New → Folder** →
పేరు **`ppg`**.

### B2. `PPG_HPC.zip` ని `C:\ppg` లోకి copy చేసి unzip
zip మీద right-click → **Extract All...** → path లో `C:\ppg` ఉండేలా చూసి → **Extract**.
ఫలితం: `C:\ppg\PPG_HPC\` (అందులో `START_HERE.bat` కనిపించాలి).

`work` folder గురించి మీరు ఆలోచించక్కర్లేదు — script దానంతట అదే తయారుచేస్తుంది.

> **ఖాళీ స్థలం:** C: drive లో కనీసం **30 GB** ఉండాలి (మూడు seeds × models + predictions).
> Explorer లో C: drive మీద right-click → Properties లో చూడండి.

## భాగం C — Anaconda ఉందా లేదా (5 నిమిషాలు)

Start → `anaconda` అని type చేయండి.
- **Anaconda Prompt కనిపిస్తే** → భాగం D కి వెళ్ళండి.
- కనిపించకపోతే: `https://www.anaconda.com/download` → Windows 64-bit installer →
  double-click → Next → I Agree → **Just Me** → Next → Install → Finish (5–10 నిమి).
  HPC లో admin permission లేకపోతే IT వారిని Anaconda install చేయమని అడగండి.

---

## భాగం D — ఒక్క file — **ఇదే మొత్తం పని**

Start → `anaconda` → **Anaconda Prompt** తెరిచి, ఈ రెండు lines:

```
cd /d C:\ppg\PPG_HPC
START_HERE.bat
```

అంతే. `START_HERE.bat` వరుసగా ఇవన్నీ దానంతట అదే చేస్తుంది:

| దశ | ఏమిటి | సమయం |
|---|---|---|
| 1 | `ppg` అనే conda environment (python 3.12.4) తయారీ | 3–5 నిమి |
| 2 | సరైన versions తో అన్ని packages install | 5–10 నిమి |
| 3 | **Dataset ని దానంతట అదే వెతికి** `hpc_paths.py` రాయడం | 1–2 నిమి |
| 4 | environment check (GPU ఉందా, dataset దొరికిందా) | 1 నిమి |
| 5 | smoke test | 5 నిమి |
| 6 | **మొత్తం study — seeds 42, 1, 2 + robustness + paper pack** | 24–36 గం (CPU) |

మీరు ఏ file నీ edit చేయక్కర్లేదు. ఏ version నీ చూడక్కర్లేదు.

### మూడు ఉపయోగకరమైన రూపాలు

- Dataset ఎక్కడుందో script కి కనబడకపోతే, మీరే చెప్పండి:
  ```
  START_HERE.bat data "D:\మీ\path\PPG_FieldStudy"
  ```
- Setup + smoke test వరకే చేసి ఆగిపోవాలంటే:
  ```
  START_HERE.bat setuponly
  ```
  తరువాత పెద్ద run ని `RUN_EVERYTHING.bat` తో మొదలుపెట్టవచ్చు.
- **HPC Linux అయితే:**
  ```
  bash start_here.sh
  nohup bash start_here.sh > start_here_console.txt 2>&1 &
  ```
  GPU వాడాలంటే ముందు `requirements_hpc.txt` లో మొదటి line ని
  `tensorflow[and-cuda]==2.17.0` గా మార్చండి — అప్పుడు మొత్తం 4–6 గంటల్లో అయిపోతుంది.

---

## భాగం E — దశ 5 (smoke test) దగ్గర ఏమి చూడాలి

Screen మీద ఇవి కనిపించాలి:
- `TensorFlow 2.17.0`
- `dataset : FOUND -> ...` (మీ dataset path)
- `prepared subjects : 0 / 15`, `base models : 0 / 15` — **ఇది సరైనదే**, ఇంకా ఏమీ train కాలేదు.
- Smoke test `base models 0/15` వల్ల ఆగిపోవచ్చు — **అది కూడా సరైనదే**, script అలాగే చెబుతుంది
  మరియు పెద్ద run లోకి వెళ్ళిపోతుంది (అక్కడ ముందు training జరుగుతుంది).

`dataset : NOT FOUND` అని వస్తే మాత్రం ఆగండి — `START_HERE.bat data "path"` రూపం వాడండి.

---

## భాగం F — దశ 6 మొదలయ్యాక వెళ్ళిపోవచ్చు

ఇక మీరు ముందు కూర్చోనవసరం లేదు. దశ 6 లో వరుసగా ఇవి జరుగుతాయి, ప్రతిదీ log అవుతుంది:

| # | command (దానంతట అదే run అవుతుంది) | ఏమిటి | సమయం (CPU) |
|---|---|---|---|
| 1 | `hpc_run.py --stage check` | environment, dataset | 1 నిమి |
| 2 | `hpc_run.py --stage smoke` | చిన్న rehearsal | 5 నిమి |
| 3 | `hpc_run.py --stage full-study-seeds --seeds 42 1 2` | **మొత్తం study × 3 seeds** | 24–30 గం |
| 4 | `hpc_run.py --stage derived` | dataset table, Bland–Altman, TFLite diff | 20 నిమి |
| 5 | `hpc_run.py --stage robustness --n-schedules 30` | 30 random schedules × 15 subjects | 1.5–2 గం |
| 6 | `seed_compare.py` | మూడు seeds పోలిక | 1 నిమి |
| 7 | `hpc_run.py --stage numbers` | `manuscript_numbers.md` | 1 నిమి |
| 8 | `export_latex_data.py` | figures కోసం `.dat` files | 2 నిమి |
| 9 | `paper_pack.py` | paper కి కావాల్సినవన్నీ ఒక folder లో | 1 నిమి |
| 10 | `collect_results.py` | `hpc_results.zip` | 2 నిమి |

**వెళ్ళే ముందు:**
- నల్ల window ని **మూసివేయకండి** (minimize చేయవచ్చు).
- Start → Settings → System → Power & sleep → sleep ని **Never**.
- Remote Desktop అయితే **"Sign out" చేయవద్దు** — X తో మూసేయండి.

**పురోగతి చూడటానికి** (ఎప్పుడైనా, వేరే window లో):
- `C:\ppg\work\hpc_run_log.txt` — మొత్తం output (Notepad లో Ctrl+End)
- `C:\ppg\work\command_manifest.csv` — ఏ దశ అయిపోయింది, ఎంత సేపు, exit code

**ఆగిపోతే:** Anaconda Prompt → `conda activate ppg` → `cd /d C:\ppg\PPG_HPC` →
`RUN_EVERYTHING.bat`. అయిపోయినవి మళ్ళీ చేయదు.

**ఒక దశ మాత్రమే మళ్ళీ చేయాలంటే:**
```
python run_all_stages.py --skip full-study-seeds
```

---

## భాగం G — ఏదైనా ఒక్క దశను విడిగా run చేయాలంటే

```
python hpc_run.py --stage check
python hpc_run.py --stage smoke
python hpc_run.py --stage full-study-seeds --seeds 42 1 2
python hpc_run.py --stage derived --primary-seed 42
python hpc_run.py --stage robustness --n-schedules 30
python seed_compare.py --work C:\ppg\work --seeds 42 1 2
python hpc_run.py --stage numbers --primary-seed 42
python export_latex_data.py --results C:\ppg\work\seed42 --out C:\ppg\work\paper_pack\latex_data
python paper_pack.py --work C:\ppg\work --primary-seed 42 --seeds 42 1 2
python collect_results.py
```

---

## భాగం H — పూర్తయ్యాక

చివర్లో `Finished` అని వచ్చి, ఈ file తయారవుతుంది:

```
C:\ppg\hpc_results.zip
```

అందులో ముఖ్యంగా `paper_pack` folder ఉంటుంది — paper రాయడానికి కావాల్సినవన్నీ అందులోనే:
`manuscript_numbers.md` (ప్రతి సంఖ్యా), `tables/`, `latex_data/` (figures కోసం),
`robustness/` (కొత్త రెండు experiments), `00_ENVIRONMENT.txt` (versions, సమయాలు),
`command_manifest.csv` మరియు `hpc_run_log.txt`.

పెద్ద model files, predictions ఇందులో ఉండవు కాబట్టి file చిన్నదే.

ఆ ఒక్క file ని మీ PC కి copy చేసి నాకు **"hpc results ready"** అని చెప్పండి. అప్పుడు మీరు
ఏది చెబితే అది చేస్తాను — సంఖ్యలు update చేయడం, figures మళ్ళీ గీయడం, robustness sections
చేర్చడం, లేదా ముందు కేవలం ఫలితాల సారాంశం చూపించడం.

**Figures ని మీరే కూడా మళ్ళీ గీయవచ్చు:** `Paper2_LaTeX_Figures.zip` ని unzip చేసి,
`paper_pack\latex_data\` లోని files ని దాని `data\` folder లోకి copy చేసి (ఉన్నవాటిని
replace చేసి), `build.bat` ని double-click చేస్తే కొత్త data తో అన్ని figures తయారవుతాయి.
Bland–Altman panels లో రాసే bias / LoA / MAE విలువలు `latex_data\F3_annotations.txt` లో ఉంటాయి.

---

## ఏదైనా తేడా వస్తే

| ఏమి కనిపిస్తుంది | ఏమి చేయాలి |
|---|---|
| `'python' is not recognized` | `conda activate ppg` చేయడం మర్చిపోయారు |
| Smoke test ఆగిపోయింది (`base models 0/15`) | సరైనదే — script దానంతట పెద్ద run లోకి వెళ్తుంది |
| `dataset : NOT FOUND` | `START_HERE.bat data "FULL\PATH\TO\PPG_FieldStudy"` అని run చేయండి (ఆ folder లో `S1\S1.pkl` ఉండాలి) |
| `conda is not recognized` | Anaconda Prompt కాకుండా మామూలు Command Prompt తెరిచారు. Start → `anaconda` → Anaconda Prompt |
| `base models 0 / 15` (మొదటిసారి) | ఇది సరైనదే — పెద్ద run లో అవి train అవుతాయి |
| `could not be opened` / model load error | packages సరిగ్గా install కాలేదు. `INSTALL_ENV.bat` మళ్ళీ run చేయండి |
| Smoke test లో వేరే ఏదైనా error | log లోని చివరి 30 లైన్లు నాకు పంపండి |
| `No space left` / disk full | C: drive లో 25–30 GB ఖాళీ కావాలి |
| చాలా నెమ్మదిగా ఉంది | GPU వాడటం లేదు. `--stage check` లో `GPUs visible: 0` అని ఉంటే CPU మీదే నడుస్తోంది (Windows లో TensorFlow 2.11+ కి GPU support లేదు) |

---

## గుర్తుంచుకోవాల్సిన మూడు విషయాలు

1. మీ PC లోని ఇప్పటి results, manuscript versions ఏవీ మారవు — HPC అన్నీ `C:\ppg\work` లోనే రాస్తుంది.
2. Manuscript లో **సంఖ్యలు మాత్రమే** మారతాయి; నిర్మాణం, figures, వాదన అలాగే ఉంటాయి.
3. మధ్యలో ఆగినా నష్టం లేదు — ప్రతి దశ resumable, అదే bat file మళ్ళీ run చేస్తే చాలు.

---

## ఏ file ఏమి చేస్తుంది

| File | పని |
|---|---|
| `START_HERE.bat` | **HPC లో run చేయాల్సిన ఒకే ఒక file** — setup నుంచి results వరకు |
| `start_here.sh` | పైదే, Linux కోసం |
| `setup_paths.py` | dataset ని వెతికి `hpc_paths.py` ని దానంతట అదే రాస్తుంది |
| `hpc_paths.py` | dataset / work paths (script రాస్తుంది; చేతితో మార్చాల్సిన అవసరం లేదు) |
| `RUN_EVERYTHING.bat` | అన్ని దశలను వరుసగా, ప్రశ్నలు లేకుండా run చేస్తుంది |
| `run_everything.sh` | పైదే, Linux కోసం (`nohup ./run_everything.sh &`) |
| `run_all_stages.py` | అన్ని దశలను వరుసగా run చేసి, log + command_manifest రాస్తుంది |
| `hpc_run.py` | అన్ని stages కి ఒకే entry point (check, smoke, full-study-seeds, derived, robustness, numbers) |
| `export_latex_data.py` | figures కోసం `.dat` files తయారుచేస్తుంది |
| `paper_pack.py` | paper రాయడానికి కావాల్సినవన్నీ ఒక folder లో పెడుతుంది |
| `schedule_robustness.py` | 30 random distributed schedules, subject వారీగా |
| `multiseed.py` | seed robustness (అదనపు option; ప్రధాన seed పని `full-study-seeds` చేస్తుంది) |
| `seed_compare.py` | మూడు seeds ఫలితాలను పోల్చి summary ఇస్తుంది |
| `manuscript_numbers.py` | paper లో quote చేసే ప్రతి సంఖ్యను ఒక file లో సేకరిస్తుంది |
| `dataset_summary.py`, `ba_export.py`, `tflite_diff_v2.py` | dataset table, Bland–Altman data, TFLite tensor diff |
| `collect_results.py` | తిరిగి తీసుకెళ్ళాల్సిన files ని ఒక zip లో పెడుతుంది |
| `INSTALL_ENV.bat` | environment ని విడిగా తయారుచేయాలంటే |
| `requirements_hpc.txt` | సరిగ్గా ఏ versions కావాలో |
| `print_env.py` | ఏ machine లోనైనా: installed versions చూపుతుంది |
| `Paper2_HPC.ipynb` | పై steps notebook రూపంలో |
| `run_all.py`, `ppgp/` | అసలు study code |
