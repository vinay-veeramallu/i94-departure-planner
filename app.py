"""Streamlit front end for held-out traffic forecasts on two corridors."""
import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from explain import explanation, local_llm_focus
from traffic import departure_decision

I94 = "Minnesota · I-94 westbound"
I87 = "New York · I-87 northbound (Exit 18 → 19)"
ROUTES = {
    I94: {
        "location": "Westbound I-94 between Minneapolis and St. Paul",
        "scope": "one westbound I-94 sensor",
        "target": "counted vehicles at one detector",
        "units": "vehicles",
        "timezone": "Minnesota local time",
        "year": 2018,
        "env": "TRAFFIC_ARTIFACT_DIR",
        "generated": Path("artifacts"),
        "demo": ("demo_replay.csv", "demo_metrics.json"),
        "live": "https://511mn.org/",
        "live_name": "Open Minnesota 511",
    },
    I87: {
        "location": "New Paltz to Kingston · New York State Thruway",
        "scope": "reported northbound trips entering at Exit 18 and exiting at Exit 19",
        "target": "reported trips between these two exits, not all through traffic",
        "units": "trips",
        "timezone": "New York local time",
        "year": 2019,
        "env": "I87_ARTIFACT_DIR",
        "generated": Path("artifacts/i87"),
        "demo": ("i87_replay.csv", "i87_metrics.json"),
        "live": "https://511ny.org/",
        "live_name": "Open 511NY",
    },
}


@st.cache_data
def read_artifacts(replay_path: str, metrics_path: str):
    rows = pd.read_csv(replay_path, parse_dates=["date_time"])
    report = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    return rows, report


st.set_page_config(page_title="Traffic Departure Planner", page_icon="🚘")
st.title("Traffic Departure Planner")
route = st.radio("Choose a route", list(ROUTES))
cfg = ROUTES[route]
st.caption(f"{cfg['location']} · {cfg['target']}")
st.info(f"Historical replay from {cfg['year']}. This app does not report live traffic or travel times.")
st.link_button(cfg["live_name"], cfg["live"], help="Opens the official live conditions map in a separate page.")

try:
    override = os.environ.get(cfg["env"])
    generated = Path(override) if override else cfg["generated"]
    if override or ((generated / "replay.csv").is_file() and (generated / "metrics.json").is_file()):
        rows, summary = read_artifacts(str(generated / "replay.csv"), str(generated / "metrics.json"))
    else:
        rows, summary = read_artifacts(*cfg["demo"])
        st.caption(f"Using a bundled sample of complete {cfg['year']} replay days.")
except FileNotFoundError:
    command = "python train_i87.py" if route == I87 else "python train.py"
    st.warning(f"No replay data yet. Run {command}, then restart this app.")
    st.stop()

rows["day"] = rows["date_time"].dt.date
days = rows.groupby("day").size()
available_days = days[days >= 2].index.tolist()
if not available_days:
    st.error("No replay day contains two usable hours.")
    st.stop()

day = st.selectbox(f"Replay date ({cfg['timezone']})", available_days, key=f"day-{route}")
today = rows[rows["day"] == day].copy()
hours = today["date_time"].dt.hour.tolist()
common_hours = [h for h in hours if 16 <= h <= 18]
initial = common_hours if len(common_hours) >= 2 else hours[:3]
choices = st.multiselect("Candidate departure hours", hours, default=initial, format_func=lambda h: f"{h:02}:00", key=f"hours-{route}-{day}")
planner, replay = st.tabs(["Departure comparison", "Forecast vs. actual"])
with planner:
    if len(choices) < 2:
        st.warning("Choose at least two departure hours to compare.")
    else:
        options = today[today["date_time"].dt.hour.isin(choices)]
        decision = departure_decision(options, summary["near_tie_margin_vehicles"])
        title = "No clear winner" if decision["too_close"] else f"Lowest estimated volume: {decision['hour']}"
        st.subheader(title)
        words = {"units": cfg["units"], "scope": cfg["scope"]}
        st.write(explanation(decision, **words))
        st.bar_chart(options.set_index("date_time")[["forecast"]].rename(columns={"forecast": f"Estimated {cfg['units']}"}))
        st.caption(f"Forecast source: {summary['selected_model']}. Near-tie threshold: {summary['near_tie_margin_vehicles']:,} {cfg['units']} (validation MAE).")
        local_model = os.environ.get("OLLAMA_MODEL", "").strip()
        if local_model and st.button("Add context with a local LLM"):
            try:
                with st.spinner("Choosing what context to show…"):
                    focus = local_llm_focus(decision, local_model)
                st.write(explanation(decision, focus, **words))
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
    st.caption(f"Lower is better. MAE is the average absolute miss in {cfg['units']} per hour.")
