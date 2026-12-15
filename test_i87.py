"""Data checks and regression coverage for the new corridor toggle."""
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from train_i87 import prepare_trips, split_i87


def examples():
    return [
        {"date": "2019-11-01", "beginning_time": "16", "trips": "50"},
        {"date": "2019-01-01", "beginning_time": "17", "trips": "10"},
        {"date": "2019-09-01", "beginning_time": "18", "trips": "30"},
    ]


def test_i87_uses_reported_hours_and_chronological_holds():
    rows, stats = prepare_trips(examples())
    train, validation, test = split_i87(rows)
    assert [part.iloc[0]["traffic_volume"] for part in (train, validation, test)] == [10, 30, 50]
    assert train.iloc[0]["date_time"] == pd.Timestamp("2019-01-01 17:00")
    assert stats["observed_hours"] == 3
    assert stats["missing_hours_not_imputed"] == 8757


def test_i87_refuses_duplicates_and_out_of_range_hours():
    with pytest.raises(ValueError):
        prepare_trips(examples() + examples())
    bad = [dict(examples()[0], beginning_time="24")]
    with pytest.raises(ValueError):
        prepare_trips(bad)


def test_both_routes_render_and_keep_distinct_targets(monkeypatch):
    monkeypatch.delenv("I87_ARTIFACT_DIR", raising=False)
    monkeypatch.delenv("TRAFFIC_ARTIFACT_DIR", raising=False)
    app = AppTest.from_file("app.py", default_timeout=15).run()
    assert not app.exception
    assert app.selectbox[0].value.year == 2018

    app.radio[0].set_value("New York · I-87 northbound (Exit 18 → 19)").run()
    assert not app.exception
    assert app.selectbox[0].value.year == 2019
    assert any("not all through traffic" in entry.value for entry in app.caption)
    assert any("511NY" in getattr(entry, "label", "") for entry in app.get("link_button"))
    app.multiselect[0].set_value([16]).run()
    assert any("Choose at least two" in entry.value for entry in app.warning)

    app.radio[0].set_value("Minnesota · I-94 westbound").run()
    assert not app.exception
    assert app.selectbox[0].value.year == 2018
