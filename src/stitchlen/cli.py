"""Command line.

    python -m stitchlen demo                         # synthetic data: evaluate + example prediction
    python -m stitchlen evaluate --data your_export.csv      # your own factory export
    python -m stitchlen train --data your_export.csv --out model.joblib
    python -m stitchlen predict --model model.joblib --fabric "S/JERSEY LYCRA" --gsm 180 \
        --mc-dia 34X24 --yarn "30S1-COTTON-100%-CH BCI,20D-LYCRA"
"""
from __future__ import annotations

import argparse
import sys

import joblib
import pandas as pd

from .model import evaluate, predict_one, train
from .synthetic import generate


def _load(path: str) -> pd.DataFrame:
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"Cannot read {path}")


def _report(res: dict) -> None:
    print(f"rows used: {res['rows']:,}  (stitch length in 1/10 mm, e.g. 28 = 2.8 mm)")
    for k, label in (("random", "known recipes"), ("unseen", "new recipes ")):
        print(f"  {label}  model    {res[k]['model'].row()}")
        print(f"  {label}  baseline {res[k]['baseline'].row()}")


def main(argv=None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="stitchlen")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo")
    e = sub.add_parser("evaluate")
    e.add_argument("--data", required=True)
    e.add_argument("--no-buyer", action="store_true")
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--out", default="model.joblib")
    t.add_argument("--no-buyer", action="store_true")
    q = sub.add_parser("predict")
    q.add_argument("--model", required=True)
    q.add_argument("--fabric", required=True)
    q.add_argument("--gsm", required=True)
    q.add_argument("--mc-dia", required=True)
    q.add_argument("--yarn", required=True)
    q.add_argument("--composition", default="")
    q.add_argument("--buyer", default="")
    a = p.parse_args(argv)

    if a.cmd == "demo":
        df = generate(20000)
        _report(evaluate(df))
        pipe = train(df)
        job = dict(fabric_type="S/JERSEY LYCRA", gsm=180, mc_dia="34X24",
                   yarn_count="30S1-COTTON-100%-CH BCI,20D-LYCRA", buyer="Buyer B")
        print(f"\nExample: {job['fabric_type']}, {job['gsm']} GSM, {job['mc_dia']}, 30s -> "
              f"stitch length {predict_one(pipe, **job):.1f} (≈{predict_one(pipe, **job) / 10:.2f} mm)")
    elif a.cmd == "evaluate":
        _report(evaluate(_load(a.data), use_buyer=not a.no_buyer))
    elif a.cmd == "train":
        joblib.dump(train(_load(a.data), use_buyer=not a.no_buyer), a.out)
        print(f"saved {a.out}")
    elif a.cmd == "predict":
        pipe = joblib.load(a.model)
        v = predict_one(pipe, fabric_type=a.fabric, gsm=a.gsm, mc_dia=a.mc_dia, yarn_count=a.yarn,
                        composition=a.composition, buyer=a.buyer)
        print(f"Suggested main stitch length: {v:.1f}  (≈{v / 10:.2f} mm). Confirm with a trial roll.")


if __name__ == "__main__":
    main()
