# Stitch Length Predictor 🧶

[![tests](https://github.com/kamrul12063/stitch-length-predictor/actions/workflows/tests.yml/badge.svg)](https://github.com/kamrul12063/stitch-length-predictor/actions/workflows/tests.yml) ![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white) ![License: MIT](https://img.shields.io/badge/License-MIT-green.svg) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kamrul12063/stitch-length-predictor/blob/main/notebooks/stitch_length_walkthrough.ipynb)

This project uses machine learning to **suggest the stitch length for a new knitting order** from the fabric
type, GSM, machine (diameter × gauge) and yarn count. It can also **import a file of new orders and check it**:
it predicts every row, measures accuracy where the real stitch length is known, and flags rows that look wrong.

## Contents

- [The problem](#the-problem)
- [Results on real production data](#results-on-real-production-data)
- [Quick start](#quick-start)
- [Import and check new data](#import-and-check-new-data)
- [Command reference](#command-reference)
- [Input file format](#input-file-format)
- [How it works](#how-it-works)
- [Notebook walkthrough](#notebook-walkthrough)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Limits and next steps](#limits-and-next-steps)

## The problem

On a circular-knitting floor, the right stitch length is usually found by **trial and error**: knit, test the GSM,
adjust, knit again. Each wrong trial wastes yarn, machine time and a day of lead time. Planners start from an Excel
lookup of past jobs, which is often off and gives nothing for a recipe that has no history.

This model learns from past production, so the first setting is already close.

## Results on real production data

![Model vs today's lookup](docs/results.png)

Tested on **64,565 real records** from a knitting factory in Bangladesh. The data is confidential and is **not**
in this repo. Stitch length is in 1/10 mm (28 = 2.8 mm).

| Test | Model MAE | Excel lookup* MAE | Model within ±0.5 | Model within ±1.0 |
|---|---|---|---|---|
| New orders of **known recipes** | **0.51** (≈ 0.05 mm) | 0.75 | 68% | 88% |
| **Recipes never seen before** | **0.89** | 1.17 | 48% | 72% |
| **Newer data** (trained on the first 80% of the file, checked on the last 20%) | **0.72** | 0.94 | 58% | 80% |

\* *Excel lookup* = the median of past jobs with the same fabric type and yarn count. This is what a planner
uses today.

- **The model is 23–32% more accurate** than the lookup, and it still gives an answer for recipes with no history.
- **It is not overfitting:** on known recipes, training error is 0.48 and test error is 0.51.
- **The average error is about 1.6%** of the stitch length (mean 32.0).
- **The splits are honest:** the "never seen" test holds out whole recipes (fabric + GSM + count + gauge), so
  near-identical orders can't leak between training and test.

> **How high can it go?** In the real data, the same recipe is often recorded with different stitch lengths,
> because setters adjust for the machine and the yarn lot. Even a perfect memory of past jobs gets only 79% of
> rows within ±0.5. To go higher, the data needs the machine number, the yarn lot and the final approved
> stitch length, not a better algorithm.

## Quick start

```bash
git clone https://github.com/kamrul12063/stitch-length-predictor
cd stitch-length-predictor
pip install -r requirements.txt
cd src

python -m stitchlen demo                 # synthetic data: evaluate + one prediction, no factory data needed
```

To try the full workflow with the example files:

```bash
python -c "from stitchlen.synthetic import generate; generate(20000).to_csv('history.csv', index=False)"
python -m stitchlen train  --data history.csv --out model.joblib
python -m stitchlen sample --out new_orders.xlsx
python -m stitchlen check  --model model.joblib --data new_orders.xlsx --out checked.xlsx
```

## Import and check new data

`check` takes **any new file of orders** (`.xlsx` or `.csv`) and runs it through a trained model.

![check command output](docs/check.png)

**It works for two kinds of file:**

| Your file | What you get |
|---|---|
| **Upcoming orders** (no stitch length yet) | A suggested stitch length for every row, to use as the first trial setting |
| **Finished orders** (with the actual stitch length) | The model's accuracy on *your new data*, compared with the Excel lookup, plus a status for each row that points to likely entry mistakes |

**What it checks on every row:**

- the required columns are present (header spellings like `fabric type`, `M/C Dia` and `Stitch Length` are recognised)
- GSM, yarn count and machine can be read
- the fabric type and GSM are inside what the model was trained on
- the recipe is known (it has history) or new (expect a larger error)
- the actual stitch length is readable and in a sane range (15–60), which catches typos like `82` for `28`

**Status of each row:**

| Status | Meaning | What to do |
|---|---|---|
| 🟩 **OK** | The actual is within ±1.0 (0.1 mm) of the prediction | Nothing |
| 🟨 **Review** | It is off by 1.0–2.5 | Check the machine setting or the recipe |
| 🟥 **Suspect entry** | It is off by more than 2.5 | It is likely a typo or the wrong recipe, so check the entry |
| 🟥 **Check St.Len** | The actual stitch length is unreadable or out of range | Correct the entry |
| ⬜ **Invalid input** | The GSM, yarn count or fabric type can't be read | Fix the row; it gets no prediction |
| **Predicted** | No actual was given | Use the prediction as the first trial setting |

**The Excel report (`--out checked.xlsx`) has two sheets:**

- **Summary:** row counts, the model and lookup accuracy, accuracy for known vs new recipes, status counts
  and the meaning of each status
- **Orders:** your rows plus `predicted_st_len`, `predicted_mm`, `known_recipe`, `actual_st_len`, `error`,
  `status` and `notes`, with rows coloured by status

On the newest 12,913 real records, `check` marked 81% of rows OK and 4% as Suspect entry.

## Command reference

Run these from the `src/` folder.

| Command | What it does |
|---|---|
| `python -m stitchlen demo` | Trains and evaluates on synthetic data and prints an example prediction |
| `python -m stitchlen evaluate --data FILE [--no-buyer]` | Runs both honest tests (known / unseen recipes) against the Excel lookup |
| `python -m stitchlen train --data FILE --out model.joblib [--no-buyer]` | Trains on all rows and saves the model with its training ranges |
| `python -m stitchlen predict --model M --fabric F --gsm G --mc-dia D --yarn Y [--composition C] [--buyer B]` | Predicts one order |
| `python -m stitchlen check --model M --data FILE [--out checked.xlsx]` | Imports new orders, then predicts, checks and writes the Excel report |
| `python -m stitchlen sample [--out new_orders.xlsx] [--no-actual]` | Writes an example import file with a few deliberate mistakes |

`--no-buyer` trains without the buyer column, for a model that is used across buyers.

Example of a single prediction:

```bash
python -m stitchlen predict --model model.joblib --fabric "S/JERSEY LYCRA" --gsm 180 \
    --mc-dia 34X24 --yarn "30S1-COTTON-100%-CH BCI,20D-LYCRA"
# Suggested main stitch length: 27.4  (≈2.74 mm). Confirm with a trial roll.   (model trained on the synthetic history.csv)
```

## Input file format

`.xlsx` and `.csv` are both accepted (UTF-8 or Latin-1). Extra columns are ignored.

| Column | Required | Example | Also accepted as |
|---|---|---|---|
| `Fabric Type` | ✅ | `2X1 FULL FEEDER LYCRA RIB` | `fabric`, `fabric name` |
| `GSM` | ✅ | `220` | `finish gsm`, `req gsm` |
| `Mc Dia` | ✅ | `34X24` (diameter × gauge) | `M/C Dia`, `machine dia`, `dia gauge` |
| `Yarn Count` | ✅ | `30S1-COTTON-100%-CH BCI,20D-LYCRA` | `count`, `yarn` |
| `Composition` | | `95% COTTON 5% ELASTANE` | `comp` |
| `Buyer` | | `Buyer B` | `buyer name` |
| `St.Len` | for `train`, `evaluate`, and accuracy in `check` | `29,9.3` (one value per yarn) | `Stitch Length`, `SL` |

Yarn counts can be written as `30S`, `30S1`, `2/40S` (plied) or `150D` (filament, in denier).

## How it works

```
Raw export (free text)                 Features                         Model
-----------------------------------    -----------------------------    ---------------------------
Fabric Type  2X1 FULL FEEDER LYCRA RIB -> fabric family + type      ┐
GSM          220                       -> gsm                       │
Mc Dia       34X24                     -> diameter 34, gauge 24     ├─> Gradient boosting
Yarn Count   30S1-COTTON..,40D-LYCRA   -> Ne 30, tex, √tex, 2 yarns │   (absolute-error loss)
Composition  95% COTTON 5% ELASTANE    -> lycra / poly / organic    │
Buyer        (optional)                -> buyer handfeel habits     ┘
St.Len       29,9.3                    -> target: main yarn = 29
```

- **√tex** is included because knitting physics links loop length to yarn thickness through the tightness
  factor `K = √tex / l`.
- **200+ free-text fabric names** are grouped into families (jersey, rib, fleece, tuck…) that a machine setter
  thinks in.
- **Colour and lot number are dropped,** since they are noise for stitch length.
- **Typos (0, 1, 82…) are filtered out** of training; multi-yarn values like `29,9.3` are parsed per yarn.
- **The model is `HistGradientBoostingRegressor`** with absolute-error loss, which is robust to the remaining
  bad entries, with native categorical handling.
- **The saved model also stores** the known recipes, fabric types, GSM range and the Excel-lookup table, so
  `check` can flag new recipes and compare against today's method.

## Notebook walkthrough

[`notebooks/stitch_length_walkthrough.ipynb`](notebooks/stitch_length_walkthrough.ipynb) goes through the
project step by step:

- the raw export
- target cleaning
- feature engineering, with the √tex physics check
- the model vs today's lookup
- feature importance
- a prediction for a new order

Open it on GitHub to see the charts, or run it in
[Google Colab](https://colab.research.google.com/github/kamrul12063/stitch-length-predictor/blob/main/notebooks/stitch_length_walkthrough.ipynb)
with one click (synthetic data, no setup).

## Project structure

```
stitch-length-predictor/
├── src/stitchlen/
│   ├── features.py     # parse fabric, GSM, machine, yarn count, stitch length -> features
│   ├── model.py        # pipeline, honest evaluation, Excel-lookup baseline, train / load model
│   ├── check.py        # import new data: column mapping, input checks, predictions, Excel report
│   ├── synthetic.py    # fake data in the factory export format + an example import file
│   └── cli.py          # demo / evaluate / train / predict / check / sample
├── notebooks/          # step-by-step walkthrough (runs in Colab)
├── tests/              # pytest: parsing, model vs baseline, import checks, CLI round trip
└── docs/               # README images
```

## Testing

```bash
python -m pytest
```

There are 12 tests, covering:

- parsing
- the model beating the baseline
- header mapping
- clear errors for missing columns
- each mistake in the sample file being flagged
- a full `train` → `sample` → `check` run
- loading older model files

They run on GitHub Actions for Python 3.11 and 3.12.

Factory files and trained models are never committed: `*.csv`, `*.xlsx` and `*.joblib` are in `.gitignore`.

## Limits and next steps

**Limits:**

- The suggestion is a **starting point for the trial roll**, not a replacement for it.
- It predicts the **main yarn** only. Lycra and loop/binder yarn lengths in fleece are a next step.
- **New recipes are much harder:** an MAE of 2.5 on the newest real data, against 0.5 for known recipes. That is
  why `check` marks every row as a known or new recipe.
- Accuracy depends on the factory's own history, so **retrain per factory** and retrain regularly with `train`.

**Next steps:**

- Add the machine number, the yarn lot and the final approved stitch length to the export, to cut the noise in
  the data.
- Predict all yarn lengths for fleece and terry.
- Show the 5 most similar past jobs next to each prediction.
- Add a small web form so the knitting in-charge can import a file without the command line.

## License

MIT © 2026 Kamrul Hasan
