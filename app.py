"""Streamlit front end for a held-out historical traffic replay."""
import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from explain import explanation, local_llm_focus
from traffic import departure_decision


@st.cache_data
def read_artifacts(replay_path: str, metrics_path: str):
    rows = pd.read_csv(replay_path, parse_dates=["date_time"])
    report = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    return rows, report


st.set_page_config(page_title="I-94 Departure Planner", page_icon="🚘")
st.title("I-94 Departure Planner")
st.caption("Historical replay · Westbound I-94 between Minneapolis and St. Paul · Vehicle counts, not travel time")
st.info("This is a prototype using held-out 2018 observations. It does not report live traffic or recommend routes.")

try:
    override = os.environ.get("TRAFFIC_ARTIFACT_DIR")
    generated = Path(override) if override else Path("artifacts")
    if override or ((generated / "replay.csv").is_file() and (generated / "metrics.json").is_file()):
        rows, summary = read_artifacts(str(generated / "replay.csv"), str(generated / "metrics.json"))
    else:
        rows, summary = read_artifacts("demo_replay.csv", "demo_metrics.json")
        st.caption("Using a bundled sample of complete 2018 replay days. Train locally for the full held-out set.")
except FileNotFoundError:
    st.warning("No replay data yet. Run python train.py, then restart this app.")
    st.stop()

rows["day"] = rows["date_time"].dt.date
days = rows.groupby("day").size()
available_days = days[days >= 2].index.tolist()
if not available_days:
    st.error("No replay day contains two usable hours.")
    st.stop()

day = st.selectbox("Replay date (local Minnesota time)", available_days)
today = rows[rows["day"] == day].copy()
hours = today["date_time"].dt.hour.tolist()
common_hours = [h for h in hours if 16 <= h <= 18]
initial = common_hours if len(common_hours) >= 2 else hours[:3]
choices = st.multiselect("Candidate departure hours", hours, default=initial, format_func=lambda h: f"{h:02}:00")
planner, replay = st.tabs(["Departure comparison", "Forecast vs. actual"])
with planner:
    if len(choices) < 2:
        st.warning("Choose at least two departure hours to compare.")
    else:
        options = today[today["date_time"].dt.hour.isin(choices)]
        decision = departure_decision(options, summary["near_tie_margin_vehicles"])
        title = "No clear winner" if decision["too_close"] else f"Lowest estimated volume: {decision['hour']}"
        st.subheader(title)
        st.write(explanation(decision))
        st.bar_chart(options.set_index("date_time")[["forecast"]].rename(columns={"forecast": "Estimated vehicles"}))
        st.caption(f"Forecast source: {summary['selected_model']}. Near-tie threshold: {summary['near_tie_margin_vehicles']:,} vehicles (validation MAE).")
        local_model = os.environ.get("OLLAMA_MODEL", "").strip()
        if local_model and st.button("Add context with a local LLM"):
            try:
                with st.spinner("Choosing what context to show…"):
                    focus = local_llm_focus(decision, local_model)
                st.write(explanation(decision, focus))
            except (OSError, ValueError, TypeError, KeyError):
                st.warning("The local LLM response was unavailable or invalid. The forecast above is unchanged.")
        elif not local_model:
            st.caption("Optional local LLM context is off. No API or model server is needed to use the dashboard.")

with replay:
    st.line_chart(today.set_index("date_time")[["actual", "keras", "baseline"]].rename(
        columns={"actual": "Observed", "keras": "Keras", "baseline": "Calendar average"}))
    st.caption("Observed counts are displayed here for evaluation only. They are never used to choose a departure hour.")
    scores = pd.DataFrame(summary["test"]).T.rename(columns={"mae": "MAE", "rmse": "RMSE"})
    st.subheader("Full held-out test period")
    st.dataframe(scores.round(1), width="stretch")
    st.caption("Lower is better. MAE is the typical absolute miss in vehicles per hour.")
