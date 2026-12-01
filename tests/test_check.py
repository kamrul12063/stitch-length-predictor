import joblib
import pandas as pd
import pytest

from stitchlen.check import ImportProblem, check, normalize_columns, write_report
from stitchlen.cli import main
from stitchlen.model import load_bundle, train, train_bundle
from stitchlen.synthetic import generate, sample_import


@pytest.fixture(scope="module")
def bundle():
    return train_bundle(generate(5000, seed=3))


def test_headers_are_normalised():
    df = normalize_columns(pd.DataFrame(columns=["fabric type", "M/C Dia", "Stitch Length", "GSM ", "yarn count"]))
    assert {"Fabric Type", "Mc Dia", "St.Len", "GSM", "Yarn Count"} <= set(df.columns)


def test_missing_columns_give_a_clear_message(bundle):
    with pytest.raises(ImportProblem, match="Missing column.*Yarn Count"):
        check(bundle, pd.DataFrame([{"Fabric Type": "S/JERSEY", "GSM": 160, "Mc Dia": "34X24"}]))


def test_upcoming_orders_get_predictions(bundle):
    res = check(bundle, sample_import(60, with_actual=False))
    assert res.summary["with_actual"] == 0
    assert set(res.rows["status"]) == {"Predicted", "Invalid input"}
    assert res.rows.loc[res.rows["status"] == "Predicted", "predicted_st_len"].between(15, 60).all()


def test_mistakes_in_new_data_are_flagged(bundle):
    res = check(bundle, sample_import(60))
    status, notes = res.rows["status"], res.rows["notes"]
    assert status[3] == "Check St.Len"                  # 82 typed instead of 28
    assert status[11] in ("Review", "Suspect entry")    # 0.4 mm away from the prediction
    assert status[17] == "Invalid input" and "GSM" in notes[17]
    assert status[23] == "Invalid input" and "yarn count" in notes[23]
    assert "not in training data" in notes[29]
    assert (status == "OK").mean() > 0.8
    assert res.summary["model"].mae < 1.0


def test_report_and_cli_round_trip(tmp_path):
    hist, model, new, out = (tmp_path / n for n in ("hist.csv", "m.joblib", "new.xlsx", "out.xlsx"))
    generate(3000, seed=4).to_csv(hist, index=False)
    main(["train", "--data", str(hist), "--out", str(model)])
    main(["sample", "--out", str(new)])
    main(["check", "--model", str(model), "--data", str(new), "--out", str(out)])
    sheets = pd.read_excel(out, sheet_name=None)
    assert list(sheets) == ["Summary", "Orders"]
    assert len(sheets["Orders"]) == 300 and "predicted_st_len" in sheets["Orders"]


def test_old_model_files_still_load(tmp_path):
    path = tmp_path / "old.joblib"
    joblib.dump(train(generate(2000, seed=5)), path)          # bare pipeline, as saved before bundles
    res = check(load_bundle(str(path)), sample_import(40))
    assert res.summary["predicted"] == 38
    write_report(res, str(tmp_path / "r.xlsx"))
