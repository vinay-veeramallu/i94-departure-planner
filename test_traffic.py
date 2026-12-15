from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from explain import explanation, local_llm_focus
from traffic import CalendarAverage, calendar_features, chronological_split, departure_decision, one_row_per_hour


def make_rows(dates, counts):
    return pd.DataFrame({"date_time": pd.to_datetime(dates, format="mixed"), "traffic_volume": counts})


def test_duplicate_hours_kept_once_and_conflicts_are_counted():
    rows = make_rows(["2018-01-01 17:00", "2017-01-01", "2018-01-01 17:00"], [100, 22, 120])
    clean, audit = one_row_per_hour(rows)
    assert clean["traffic_volume"].tolist() == [22, 110]
    assert audit["duplicate_rows_removed"] == 1
    assert audit["conflicting_hours_aggregated_by_median"] == 1


def test_invalid_counts_are_rejected():
    rows = make_rows(["2018-01-01"], [-1])
    with pytest.raises(ValueError):
        one_row_per_hour(rows)


def test_split_is_strictly_chronological_and_base_does_not_see_future_values():
    rows = make_rows(["2016-01-04 16:00", "2016-01-11 16:00", "2017-01-02 16:00", "2018-01-01 16:00"], [100, 200, 8000, 9000])
    train, validation, test = chronological_split(rows)
    assert train["date_time"].max() < validation["date_time"].min() < test["date_time"].min()
    assert CalendarAverage(train).predict(test["date_time"]).tolist() == [150]


def test_calendar_features_wrap_at_midnight():
    dates = pd.Series(pd.to_datetime(["2018-01-01 23:00", "2018-01-01 00:00", "2018-01-01 12:00"]))
    x = calendar_features(dates)
    assert x.shape == (3, 11)
    assert np.linalg.norm(x[0, :2] - x[1, :2]) < np.linalg.norm(x[1, :2] - x[2, :2])


def test_departure_choice_ignores_actual_values_and_flags_near_ties():
    hours = make_rows(["2018-01-01 16:00", "2018-01-01 17:00"], [1, 9000])
    hours["forecast"] = [2200, 2000]
    assert departure_decision(hours, 100)["hour"] == "17:00"
    assert departure_decision(hours, 100)["too_close"] is False
    assert departure_decision(hours, 200)["too_close"] is True
    assert "no clear winner" in explanation(departure_decision(hours, 200))


def test_local_llm_schema_and_invalid_output_rejection():
    decision = {"hour": "17:00", "volume": 2000, "difference": 200, "too_close": False}

    def mock_post(request, timeout):
        assert request.full_url == "http://127.0.0.1:11434/api/chat"
        assert timeout == 8
        assert json.loads(request.data)["stream"] is False
        return BytesIO(json.dumps({"message": {"content": json.dumps({"focus": "scope"})}}).encode())

    assert local_llm_focus(decision, "local-test-model", post=mock_post) == "scope"
    with pytest.raises(ValueError):
        local_llm_focus(decision, "bad", post=lambda *args, **kw: BytesIO(b'{"message":{"content":"{}"}}'))


def test_dashboard_smoke(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    stub = make_rows(["2018-01-01 16:00", "2018-01-01 17:00", "2018-01-01 18:00"], [6600, 5400, 4100])
    stub.rename(columns={"traffic_volume": "actual"}, inplace=True)
    stub["baseline"] = [6500, 5300, 4000]
    stub["keras"] = [6300, 5200, 4200]
    stub["forecast"] = stub["keras"]
    stub.to_csv(tmp_path / "replay.csv", index=False)
    (tmp_path / "metrics.json").write_text(json.dumps({
        "selected_model": "keras", "near_tie_margin_vehicles": 200,
        "test": {"baseline": {"mae": 100, "rmse": 100}, "keras": {"mae": 200, "rmse": 216}},
    }))
    monkeypatch.setenv("TRAFFIC_ARTIFACT_DIR", str(tmp_path))
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    app = AppTest.from_file(str(Path(__file__).with_name("app.py"))).run()
    assert not app.exception
    assert any("Lowest estimated volume: 18:00" in h.value for h in app.subheader)
    app.multiselect[0].set_value([16]).run()
    assert not app.exception
    assert any("Choose at least two" in w.value for w in app.warning)
