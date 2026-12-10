"""Checks for the interface helpers. Run from the repo root:  python -m pytest interface"""
import pytest

import components as ui
from explain import TRAINING_RISK, eligibility_problems, explain, model_results, models_in_order, predict_risk

KEYS = [k for k, _ in models_in_order()]
HIGH = {"age": 75, "sex": "M", "eor": "non-GTR", "mgmt": "unmethylated"}
LOW = {"age": 50, "sex": "F", "eor": "GTR", "mgmt": "methylated"}


def test_default_model_first():
    assert KEYS[0] == "logreg"


@pytest.mark.parametrize("key", KEYS)
def test_risk_is_a_probability(key):
    assert 0 <= predict_risk(key, {"age": 65, "sex": "M", "eor": "unknown", "mgmt": "unknown"}) <= 1


@pytest.mark.parametrize("key", KEYS)
def test_high_risk_profile_scores_higher(key):
    assert predict_risk(key, HIGH) > predict_risk(key, LOW)


@pytest.mark.parametrize("bad", [{"age": 5, "sex": "M"}, {"age": "abc", "sex": "M"}, {"age": 60, "sex": "X"},
                                 {"age": 60, "sex": "M", "eor": "total"}])
def test_bad_input_gives_readable_error(bad):
    with pytest.raises(ValueError):
        predict_risk(KEYS[0], bad)


@pytest.mark.parametrize("key", KEYS)
def test_explanation(key):
    e = explain(key, HIGH)
    assert list(e.factor) == ["Age", "Sex", "Extent of resection", "MGMT promoter"]
    at_reference = explain(key, {"age": 70, "sex": "F", "eor": "GTR", "mgmt": "unknown"})
    assert (at_reference.set_index("factor").loc[["Sex", "Extent of resection", "MGMT promoter"],
                                                 "change in risk"] == 0).all()


@pytest.mark.parametrize("key", KEYS)
def test_panels_render(key):
    risk = predict_risk(key, HIGH)
    html = ui.risk_card(risk, TRAINING_RISK, key) + ui.drivers(explain(key, HIGH))
    r = model_results(key)
    html += ui.reliability(r["auroc"], r["oe"])
    assert f"{round(risk * 100)}%" in html and html.count('class="gbm-row"') == 4


def test_eligibility_checks():
    assert eligibility_problems(True, True) == []
    assert len(eligibility_problems(False, True)) == 1
    assert len(eligibility_problems(True, False)) == 1
    assert len(eligibility_problems(False, False)) == 2
