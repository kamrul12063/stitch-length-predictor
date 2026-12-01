# Stitch Length Predictor 🧶

[![tests](https://github.com/kamrul12063/stitch-length-predictor/actions/workflows/tests.yml/badge.svg)](https://github.com/kamrul12063/stitch-length-predictor/actions/workflows/tests.yml) ![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white) ![License: MIT](https://img.shields.io/badge/License-MIT-green.svg) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kamrul12063/stitch-length-predictor/blob/main/notebooks/stitch_length_walkthrough.ipynb)

Machine learning that **suggests the stitch length for a new knitting order** from
the fabric type, GSM, machine (diameter × gauge) and yarn count.

On a circular-knitting floor, the right stitch length is usually found by **trial
and error**: knit, test GSM, adjust, knit again. Each wrong trial wastes yarn,
machine time and a day of lead time. This model learns from past production so
the first setting is already close.

## Results on real production data

![Model vs today's lookup](docs/results.png)

Trained and tested on **64,565 real records** from a knitting factory in Bangladesh
(the data is confidential and **not** in this repo). Stitch length is in 1/10 mm (28 = 2.8 mm).

| Test | Model MAE | Today's method* MAE | Model within ±0.5 |
|---|---|---|---|
| New orders of **known recipes** | **0.51** (≈0.05 mm) | 0.75 | 68% |
| **Recipes never seen before** | **0.89** | 1.17 | 48% |

\* *Today's method* = median of past jobs with the same fabric type and yarn count, which is what a planner looks up in Excel.

**The model is 24–32% more accurate** than the lookup, and it still gives an
answer for recipes that have no history. The "never seen" test splits data **by
recipe** (fabric + GSM + count + gauge), so near-identical orders can't leak
between training and test and inflate the score.

## Notebook walkthrough

[`notebooks/stitch_length_walkthrough.ipynb`](notebooks/stitch_length_walkthrough.ipynb) goes step by step through
the raw export, target cleaning, feature engineering (with the √tex physics check), the model vs today's lookup,
feature importance and a prediction for a new order. Open it on GitHub to see the charts, or run it in
[Google Colab](https://colab.research.google.com/github/kamrul12063/stitch-length-predictor/blob/main/notebooks/stitch_length_walkthrough.ipynb)
with one click (synthetic data, no setup).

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

- **√tex** is included because knitting physics links loop length to yarn thickness: tightness factor `K = √tex / l`
- Colour and lot number are dropped, since they're noise for stitch length
- Typos (0, 1, 82…) are filtered out; multi-yarn values like `29,9.3` are parsed per yarn

## Run it

```bash
pip install -r requirements.txt
cd src
python -m stitchlen demo                          # synthetic data, no factory data needed
python -m stitchlen evaluate --data your_export.csv
python -m stitchlen train --data your_export.csv --out model.joblib
python -m stitchlen predict --model model.joblib --fabric "S/JERSEY LYCRA" --gsm 180 \
    --mc-dia 34X24 --yarn "30S1-COTTON-100%-CH BCI,20D-LYCRA"
cd .. && python -m pytest
```

Your export needs the columns `Fabric Type, Composition, GSM, Mc Dia, Yarn Count, St.Len`
(`Buyer` is optional). `src/stitchlen/synthetic.py` creates fake data in the same format.

## Limits

- The suggestion is a **starting point for the trial roll**, not a replacement for it
- It predicts the **main yarn**. Lycra and loop/binder yarn lengths in fleece are a next step
- Accuracy depends on the factory's own history; retrain per factory

## Next steps

- Predict all yarn lengths for fleece / terry
- Show the 5 most similar past jobs next to each prediction
- Add it to the planning MIS or a small web form for the knitting in-charge
