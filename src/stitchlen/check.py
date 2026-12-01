"""Import a new file of orders and check it against a trained model.

Works for two kinds of file:

* **Upcoming orders** (no `St.Len` column): every row gets a suggested stitch length.
* **Finished orders** (with `St.Len`): every row is also compared with what was actually
  knitted, so you can see how accurate the model is on *your* new data and spot
  entries that look wrong (typos, wrong recipe, unusual machine setting).

Every row also gets input checks: unreadable GSM / yarn count / machine, a fabric or GSM
the model never saw, a recipe with no history.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .features import build_features, main_stitch_length
from .model import VALID_RANGE, apply_lookup, recipe_key, score

REQUIRED = ["Fabric Type", "GSM", "Mc Dia", "Yarn Count"]
OPTIONAL = ["Composition", "Buyer", "St.Len"]

# Header spellings seen in real exports -> the name the code uses
ALIASES = {
    "fabrictype": "Fabric Type", "fabric": "Fabric Type", "fabricname": "Fabric Type",
    "gsm": "GSM", "finishgsm": "GSM", "reqgsm": "GSM",
    "mcdia": "Mc Dia", "machinedia": "Mc Dia", "diagauge": "Mc Dia", "mcdiagauge": "Mc Dia", "machine": "Mc Dia",
    "yarncount": "Yarn Count", "count": "Yarn Count", "yarn": "Yarn Count",
    "composition": "Composition", "comp": "Composition",
    "buyer": "Buyer", "buyername": "Buyer",
    "stlen": "St.Len", "stitchlength": "St.Len", "sl": "St.Len", "stitchlen": "St.Len",
}

# Status thresholds on |actual - predicted|, in 1/10 mm
OK_LIMIT = 1.0          # 0.1 mm: normal floor variation
SUSPECT_LIMIT = 2.5     # 0.25 mm: more than this is usually an entry mistake or a different recipe
MIN_GROUP = 30          # smallest group worth reporting a separate accuracy for


class ImportProblem(ValueError):
    """The file can't be used at all (missing columns, empty)."""


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename headers like 'fabric type', 'M/C Dia', 'Stitch Length' to the expected names."""
    rename = {}
    for col in df.columns:
        key = re.sub(r"[^a-z]", "", str(col).lower())
        target = ALIASES.get(key)
        if target and target not in df.columns and target not in rename.values():
            rename[col] = target
    return df.rename(columns=rename)


def read_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Clean an imported table. Raises ImportProblem with a plain message if it can't be used."""
    df = normalize_columns(df).dropna(how="all")
    if df.empty:
        raise ImportProblem("The file has no rows.")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ImportProblem(f"Missing column(s): {', '.join(missing)}. "
                           f"Required: {', '.join(REQUIRED)}. Optional: {', '.join(OPTIONAL)}.")
    for c in ("Composition", "Buyer"):
        if c not in df:
            df[c] = ""
    return df.fillna({c: "" for c in REQUIRED + ["Composition", "Buyer"]}).reset_index(drop=True)


@dataclass
class CheckResult:
    rows: pd.DataFrame                      # one row per imported order, with prediction and status
    summary: dict = field(default_factory=dict)

    def print(self) -> None:
        s = self.summary
        print(f"rows imported: {s['rows']:,} | predicted: {s['predicted']:,} | "
              f"input problems: {s['invalid']:,} | warnings: {s['with_warnings']:,}")
        if s.get("with_actual"):
            print(f"rows with actual stitch length: {s['with_actual']:,}")
            print(f"  model         {s['model'].row()}")
            if "lookup" in s:
                print(f"  Excel lookup  {s['lookup'].row()}")
            for k in ("known_recipes", "new_recipes"):
                if k in s:
                    print(f"  {k.replace('_', ' '):13} {s[k].row()}  ({s[k + '_n']:,} rows)")
        counts = self.rows["status"].value_counts()
        print("status: " + " | ".join(f"{k}: {v:,}" for k, v in counts.items()))


def check(bundle: dict, raw: pd.DataFrame) -> CheckResult:
    df = read_orders(raw)
    pipe = bundle["pipe"]
    X = build_features(df)
    cols = list(pipe.feature_names_in_)
    for c in cols:
        if c not in X:
            X[c] = ""
    X = X[cols]

    notes: list[list[str]] = [[] for _ in range(len(df))]
    invalid = np.zeros(len(df), dtype=bool)

    def flag(mask, text, hard=False):
        for i in np.flatnonzero(np.asarray(mask)):
            notes[i].append(text)
        if hard:
            invalid[np.asarray(mask)] = True

    flag(df["Fabric Type"].astype(str).str.strip() == "", "fabric type is empty", hard=True)
    flag(X["gsm"].isna(), "GSM unreadable", hard=True)
    flag(X["yarn_ne"].isna(), "yarn count unreadable (expected e.g. 30S1-COTTON...)", hard=True)
    flag(X["gauge"].isna(), "machine unreadable (expected e.g. 34X24)")
    flag(X["fabric_family"] == "other", "fabric family not recognised")
    if "fabric_types" in bundle:
        flag(~X["fabric_type"].isin(bundle["fabric_types"]) & ~invalid, "fabric type not in training data")
    if "gsm_range" in bundle:
        lo, hi = bundle["gsm_range"]
        flag(X["gsm"].notna() & ~X["gsm"].between(lo, hi), f"GSM outside training range {lo:g}-{hi:g}")
    known = recipe_key(X).isin(bundle["recipes"]) if "recipes" in bundle else pd.Series(np.nan, index=X.index)

    pred = np.full(len(df), np.nan)
    ok = ~invalid
    if ok.any():
        pred[ok] = pipe.predict(X[ok])

    out = df[[c for c in REQUIRED + OPTIONAL if c in df.columns]].copy()
    out["predicted_st_len"] = np.round(pred, 1)
    out["predicted_mm"] = np.round(pred / 10, 2)
    out["known_recipe"] = known.map({True: "yes", False: "no"}).fillna("")

    has_actual = "St.Len" in df.columns and df["St.Len"].astype(str).str.strip().ne("").any()
    status = np.where(invalid, "Invalid input", "Predicted").astype(object)
    if has_actual:
        actual = df["St.Len"].map(main_stitch_length)
        given = df["St.Len"].astype(str).str.strip().ne("") & df["St.Len"].notna()
        bad_actual = given & ~actual.between(*VALID_RANGE)
        flag(bad_actual, f"St.Len unreadable or outside {VALID_RANGE[0]:g}-{VALID_RANGE[1]:g}")
        err = actual - pred
        out["actual_st_len"] = actual.where(~bad_actual)
        out["error"] = np.round(err.where(~bad_actual), 2)
        usable = ok & given.to_numpy() & ~bad_actual.to_numpy()
        a = np.abs(err.to_numpy()).round(2)          # 1.0000001 must count as 1.0
        status = np.where(ok & bad_actual.to_numpy(), "Check St.Len", status)
        status = np.where(usable & (a <= OK_LIMIT), "OK", status)
        status = np.where(usable & (a > OK_LIMIT) & (a <= SUSPECT_LIMIT), "Review", status)
        status = np.where(usable & (a > SUSPECT_LIMIT), "Suspect entry", status)
    else:
        usable = np.zeros(len(df), dtype=bool)

    out["status"] = status
    out["notes"] = ["; ".join(n) for n in notes]

    summary = {"rows": len(df), "predicted": int(ok.sum()), "invalid": int(invalid.sum()),
               "with_warnings": int(sum(bool(n) for n, bad in zip(notes, invalid) if not bad)),
               "with_actual": int(usable.sum())}
    if usable.any():
        y = out.loc[usable, "actual_st_len"]
        summary["model"] = score(y, pred[usable])
        if "lookup" in bundle:
            summary["lookup"] = score(y, apply_lookup(bundle["lookup"], X[usable]))
        if "recipes" in bundle:
            for name, m in (("known_recipes", known.to_numpy()), ("new_recipes", ~known.to_numpy())):
                sel = usable & m
                if sel.sum() >= MIN_GROUP:       # an MAE on 3 rows means nothing
                    summary[name] = score(out.loc[sel, "actual_st_len"], pred[sel])
                    summary[name + "_n"] = int(sel.sum())
    return CheckResult(out, summary)


STATUS_FILL = {"OK": "DCEFD9", "Review": "FFF1C2", "Suspect entry": "F9D3CF", "Check St.Len": "F9D3CF",
               "Invalid input": "E5E4DF"}


def write_report(result: CheckResult, path: str) -> None:
    """Excel report: Summary sheet + Orders sheet with coloured status."""
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    s = result.summary
    lines = [("Rows imported", s["rows"]), ("Rows predicted", s["predicted"]),
             ("Rows with input problems", s["invalid"]), ("Rows with warnings", s["with_warnings"]),
             ("Rows with actual stitch length", s["with_actual"])]
    for key, label in (("model", "Model"), ("lookup", "Excel lookup"),
                       ("known_recipes", "Model, known recipes"), ("new_recipes", "Model, new recipes")):
        if key in s:
            lines += [(f"{label}: MAE (1/10 mm)", round(s[key].mae, 2)),
                      (f"{label}: within ±0.5", f"{s[key].within_05:.0%}"),
                      (f"{label}: within ±1.0", f"{s[key].within_10:.0%}")]
    for k, v in result.rows["status"].value_counts().items():
        lines.append((f"Status: {k}", int(v)))
    lines += [("", ""), ("Status meaning", ""),
              ("OK", f"actual within ±{OK_LIMIT:g} of the prediction"),
              ("Review", f"off by {OK_LIMIT:g}-{SUSPECT_LIMIT:g}: check the machine setting or recipe"),
              ("Suspect entry", f"off by more than {SUSPECT_LIMIT:g}: likely a typo or a different recipe"),
              ("Check St.Len", f"actual stitch length unreadable or outside {VALID_RANGE[0]:g}-{VALID_RANGE[1]:g}"),
              ("Invalid input", "GSM, yarn count or fabric type could not be read"),
              ("Predicted", "no actual given: use the prediction as the first trial setting")]

    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame(lines, columns=["Item", "Value"]).to_excel(xw, sheet_name="Summary", index=False)
        result.rows.to_excel(xw, sheet_name="Orders", index=False)
        bold = Font(bold=True)
        for ws in xw.book.worksheets:
            for cell in ws[1]:
                cell.font = bold
            ws.freeze_panes = "A2"
            for i, col in enumerate(ws.columns, 1):
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[get_column_letter(i)].width = min(max(10, width + 2), 60)
        ws = xw.book["Orders"]
        status_col = list(result.rows.columns).index("status") + 1
        for row in ws.iter_rows(min_row=2):
            fill = STATUS_FILL.get(row[status_col - 1].value)
            if fill:
                for cell in row:
                    cell.fill = PatternFill("solid", fgColor=fill)
