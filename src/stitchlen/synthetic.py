"""Synthetic knitting records in the same messy format as a real factory export.

The main stitch length follows the knitting tightness-factor relation
    K = sqrt(tex) / l      (l = stitch length in mm)
with a K typical for each fabric, plus buyer habits and floor noise.
No real buyer, order, colour or lot data is used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

#                 fabric type, K (tightness), gsm range, counts (Ne), gauges, extra yarns
FABRICS = [
    ("S/JERSEY", 1.52, (120, 200), [24, 26, 28, 30, 32, 34, 40], [24, 28], ""),
    ("S/JERSEY LYCRA", 1.62, (160, 240), [24, 26, 28, 30, 32], [24, 28], "20D-LYCRA"),
    ("1X1 RIB", 1.62, (180, 260), [24, 26, 28, 30], [18, 20], ""),
    ("2X1 FULL FEEDER LYCRA RIB", 1.70, (220, 300), [26, 28, 30], [18, 20], "40D-LYCRA"),
    ("INTERLOCK", 1.55, (200, 260), [32, 34, 40], [24], ""),
    ("PIQUE", 1.50, (180, 240), [24, 26, 28], [24], ""),
    ("3TH NORMAL FLEECE", 0.98, (260, 340), [24, 26, 28, 30], [20, 24], "16S1-COTTON,150D-POLYESTER"),
    ("3TH 50% TUCK (WITH POLYESTER)", 1.02, (260, 320), [26, 28, 30], [20, 24], "150D-POLYESTER"),
    ("2 THREAD TERRY", 1.45, (220, 300), [26, 28, 30], [20, 24], "20S1-COTTON"),
]
WEIGHTS = np.array([36, 12, 6, 4, 3, 1, 8, 9, 5], dtype=float)
BUYERS = {f"Buyer {c}": off for c, off in zip("ABCDEFGH", [0.0, 0.3, -0.2, 0.5, -0.4, 0.1, 0.0, 0.2])}
COMPOSITIONS = ["100% COTTON", "100% BCI COTTON", "100% ORGANIC COTTON", "60% COTTON 40% POLYESTER"]


def generate(n: int = 20000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(FABRICS), size=n, p=WEIGHTS / WEIGHTS.sum())
    buyers = rng.choice(list(BUYERS), size=n)
    rows = []
    for i, b in zip(idx, buyers):
        name, k, (g_lo, g_hi), counts, gauges, extra = FABRICS[i]
        ne = int(rng.choice(counts))
        tex = 590.5 / ne
        gauge = int(rng.choice(gauges))
        dia = int(rng.choice([30, 32, 34, 36, 38]))
        lycra = "LYCRA" in name
        comp = "95% COTTON 5% ELASTANE" if lycra else str(rng.choice(COMPOSITIONS))
        # finer gauge -> slightly shorter loop; buyer handfeel standard shifts it a little
        l_mm = np.sqrt(tex) / k * (1 - 0.004 * (gauge - 24)) + BUYERS[b] / 10
        main = round(float(l_mm * 10 + rng.normal(0, 0.35)) * 2) / 2          # floor records to 0.5
        gsm = int(np.clip(g_lo + (g_hi - g_lo) * (1.6 - k) / 0.7 + rng.normal(0, 12), g_lo, g_hi) // 10 * 10)
        yarn = f"{ne}S1-COTTON-100%-CH {'ORGANIC' if 'ORGANIC' in comp else 'BCI'}"
        stl = f"{main:g}"
        if extra:
            yarn += "," + extra
            stl += ",".join([""] + [f"{rng.uniform(9, 12):.1f}" if "D-" in e else f"{main * 0.6:.1f}" for e in extra.split(",")])
        rows.append({
            "Buyer": b, "Color": f"{rng.integers(1, 99):02d}-{rng.integers(100, 999)}", "Fabric Type": name,
            "Composition": comp, "GSM": gsm, "Mc Dia": f"{dia}X{gauge}", "Yarn Count": yarn,
            "Yarn Brand": str(rng.choice(["Spinner 1", "Spinner 2", "Spinner 3"])),
            "Lot No": str(rng.integers(1, 999)), "St.Len": stl,
        })
    return pd.DataFrame(rows)


def sample_import(n: int = 300, seed: int = 7, with_actual: bool = True) -> pd.DataFrame:
    """A small 'new data' file to try `check` with: real-looking rows plus the usual mistakes."""
    df = generate(n, seed=seed)[["Buyer", "Fabric Type", "Composition", "GSM", "Mc Dia", "Yarn Count", "St.Len"]]
    df = df.rename(columns={"Fabric Type": "fabric type", "Mc Dia": "M/C Dia", "St.Len": "Stitch Length"})
    df = df.astype(object)
    df.loc[3, "Stitch Length"] = "82"                 # typo: 28 typed as 82
    df.loc[11, "Stitch Length"] = str(float(str(df.loc[11, "Stitch Length"]).split(",")[0]) + 4)  # wrong recipe
    df.loc[17, "GSM"] = "N/A"                         # missing GSM
    df.loc[23, "Yarn Count"] = "COTTON"               # count not written
    df.loc[29, "fabric type"] = "DOUBLE CROSS TUCK"   # fabric the model never saw
    df.loc[29, "Stitch Length"] = ""                  # new development: no actual yet
    if not with_actual:
        df = df.drop(columns="Stitch Length")
    return df
