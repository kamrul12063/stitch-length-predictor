"""Turn messy knitting-floor text into model features.

Factory records look like this:

    Fabric Type : 2X1 FULL FEEDER LYCRA RIB
    GSM         : 220
    Mc Dia      : 34X24            (machine diameter in inch x gauge)
    Yarn Count  : 30S1-COTTON-100%-CH BCI, 20D-LYCRA
    St.Len      : 29,9.3           (one stitch length per yarn, x10 mm -> 2.9 mm)
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

NE_TO_TEX = 590.5          # tex = 590.5 / Ne (English cotton count)
DENIER_TO_TEX = 1 / 9.0


def stitch_lengths(raw) -> list[float]:
    """'29,9.3' -> [29.0, 9.3]. Unreadable parts are dropped."""
    out = []
    for part in str(raw).replace(";", ",").split(","):
        try:
            out.append(float(part.strip()))
        except ValueError:
            continue
    return out


def main_stitch_length(raw) -> float:
    """Stitch length of the main (first) yarn, the value a planner sets first."""
    vals = stitch_lengths(raw)
    return vals[0] if vals else np.nan


def yarn_count_ne(raw) -> float:
    """First yarn's English count: '30S1-COTTON...' -> 30, '2/40S' -> 20 (resultant), '150D' -> Ne equivalent."""
    first = str(raw).split(",")[0].upper()
    m = re.search(r"(\d+)\s*/\s*(\d+)\s*S", first)          # 2/40S plied
    if m:
        return float(m.group(2)) / float(m.group(1))
    m = re.search(r"(\d+(?:\.\d+)?)\s*S", first)             # 30S, 30S1
    if m:
        return float(m.group(1))
    m = re.search(r"(\d+(?:\.\d+)?)\s*D", first)             # 150D filament
    if m:
        return NE_TO_TEX / (float(m.group(1)) * DENIER_TO_TEX)
    return np.nan


def machine(raw) -> tuple[float, float]:
    """'34X24' -> (34 inch diameter, 24 gauge)."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*[Xx*]\s*(\d+)", str(raw))
    return (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)


def gsm(raw) -> float:
    m = re.search(r"\d+(?:\.\d+)?", str(raw))
    return float(m.group()) if m else np.nan


def fabric_family(fabric_type: str) -> str:
    """Group 200+ free-text fabric names into families the machine setter thinks in."""
    f = str(fabric_type).upper()
    for key, fam in [
        ("FLEECE", "fleece"), ("TERRY", "terry"), ("TUCK", "tuck"), ("WAFFLE", "waffle"),
        ("PIQUE", "pique"), ("LACOSTE", "pique"), ("INTERLOCK", "interlock"), ("RIB", "rib"),
        ("JACQUARD", "jacquard"), ("S/J", "single_jersey"), ("SINGLE JERSEY", "single_jersey"), ("JERSEY", "single_jersey"),
    ]:
        if key in f:
            return fam
    return "other"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw factory columns -> numeric + categorical features. Colour and lot number are left out (noise)."""
    out = pd.DataFrame(index=df.index)
    ft = df["Fabric Type"].astype(str).str.upper().str.strip()
    comp = df["Composition"].astype(str).str.upper()
    yarn = df["Yarn Count"].astype(str).str.upper()
    out["fabric_family"] = ft.map(fabric_family)
    out["fabric_type"] = ft
    out["gsm"] = df["GSM"].map(gsm)
    dia_gauge = df["Mc Dia"].map(machine)
    out["dia"] = dia_gauge.map(lambda t: t[0])
    out["gauge"] = dia_gauge.map(lambda t: t[1])
    out["yarn_ne"] = df["Yarn Count"].map(yarn_count_ne)
    out["tex"] = NE_TO_TEX / out["yarn_ne"]
    out["sqrt_tex"] = np.sqrt(out["tex"])
    out["n_yarns"] = yarn.str.count(",") + 1
    out["lycra"] = (ft.str.contains("LYCRA|SPANDEX|ELAST") | comp.str.contains("ELAST|SPANDEX|LYCRA")).astype(int)
    out["polyester"] = (ft.str.contains("POLY") | comp.str.contains("POLY")).astype(int)
    out["organic"] = (comp.str.contains("ORGANIC") | yarn.str.contains("ORGANIC")).astype(int)
    out["melange"] = yarn.str.contains("MEL|SLUB|VISCOSE").astype(int)
    if "Buyer" in df:
        out["buyer"] = df["Buyer"].astype(str).str.upper().str.strip()
    return out


CATEGORICAL = ["fabric_family", "fabric_type", "buyer"]
NUMERIC = ["gsm", "dia", "gauge", "yarn_ne", "tex", "sqrt_tex", "n_yarns", "lycra", "polyester", "organic", "melange"]
