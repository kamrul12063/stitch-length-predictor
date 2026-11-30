import math

import pandas as pd

from stitchlen.features import (build_features, fabric_family, machine, main_stitch_length,
                                stitch_lengths, yarn_count_ne)
from stitchlen.model import evaluate, predict_one, train
from stitchlen.synthetic import generate


def test_stitch_length_parsing():
    assert stitch_lengths("29,9.3") == [29.0, 9.3]
    assert main_stitch_length("28.5") == 28.5
    assert math.isnan(main_stitch_length("n/a"))


def test_yarn_count_parsing():
    assert yarn_count_ne("30S1-COTTON-100%-CH BCI") == 30
    assert yarn_count_ne("2/40S COTTON") == 20
    assert round(yarn_count_ne("150D-POLYESTER"), 1) == round(590.5 / (150 / 9), 1)


def test_machine_and_family():
    assert machine("34X24") == (34.0, 24.0)
    assert fabric_family("3TH 50% TUCK (WITH POLYESTER)") == "tuck"
    assert fabric_family("S/JERSEY LYCRA") == "single_jersey"


def test_features_flag_lycra_and_skip_noise_columns():
    df = pd.DataFrame([{"Buyer": "B", "Color": "RED", "Fabric Type": "S/JERSEY LYCRA", "Composition": "95% COTTON 5% ELASTANE",
                        "GSM": "180", "Mc Dia": "34X24", "Yarn Count": "30S1-COTTON,20D-LYCRA", "Yarn Brand": "X",
                        "Lot No": "7", "St.Len": "28,9"}])
    X = build_features(df)
    assert X.loc[0, "lycra"] == 1 and X.loc[0, "n_yarns"] == 2
    assert "Color" not in X and "Lot No" not in X


def test_model_beats_baseline_on_synthetic_data():
    res = evaluate(generate(6000, seed=1))
    assert res["random"]["model"].mae < res["random"]["baseline"].mae
    assert res["unseen"]["model"].mae < 0.6


def test_predict_one_is_in_a_sane_range():
    pipe = train(generate(4000, seed=2))
    v = predict_one(pipe, fabric_type="S/JERSEY", gsm=160, mc_dia="34X24", yarn_count="30S1-COTTON-100%-CH BCI")
    assert 24 < v < 32
