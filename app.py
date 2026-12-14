"""Streamlit demo for continuous authentication."""
import os
import sys
import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from trust_engine import TrustEngine  # noqa: E402

ROOT = os.path.dirname(__file__)
DATA = os.path.join(ROOT, "data")
MODELS = os.path.join(ROOT, "models")
RES = os.path.join(ROOT, "results")

st.set_page_config(page_title="Continuous Auth", layout="wide")


@st.cache_data
def load_features():
    """Load the pre-computed feature table."""
    return pd.read_csv(os.path.join(DATA, "features.csv"))


@st.cache_resource
def load_model(owner):
    """Load trained pipeline bundle for the chosen owner."""
    return joblib.load(os.path.join(MODELS, f"model_{owner}.joblib"))


def pick_stream(df, owner, scenario, n_switch, feats):
    """Build the ordered stream of windows for the chosen scenario."""
    test = df[df["session"].isin([6, 7])].reset_index(drop=True)
    owner_w = test[test["user"] == owner].reset_index(drop=True)
    others = test[test["user"] != owner].reset_index(drop=True)
    if scenario == "Owner uses phone the whole time":
        return owner_w
    if scenario == "Impostor takes over at window N":
        n_switch = min(n_switch, len(owner_w))
        return pd.concat([owner_w.iloc[:n_switch],
                          others.sample(frac=1, random_state=1)],
                         ignore_index=True)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(test))
    return test.iloc[idx].reset_index(drop=True)


def tab_live(df, owner):
    """Live simulation tab."""
    st.sidebar.header("Simulation")
    scenario = st.sidebar.selectbox("Scenario", [
        "Owner uses phone the whole time",
        "Impostor takes over at window N",
        "Random mixed session"])
    n_switch = st.sidebar.slider("N (switch window)", 1, 40, 10)
    start = st.sidebar.button("Start simulation")
    reset = st.sidebar.button("Reset")

    if "engine" not in st.session_state or reset:
        st.session_state.engine = TrustEngine()
        st.session_state.rows = []
        st.session_state.locked = False

    bundle = load_model(owner)
    model, feats = bundle["model"], bundle["features"]

    badge = st.empty()
    col1, col2 = st.columns(2)
    trust_plot = col1.empty()
    accel_plot = col2.empty()
    table = st.empty()
    pin_box = st.empty()

    if start:
        stream = pick_stream(df, owner, scenario, n_switch, feats)
        for i, row in stream.iterrows():
            if st.session_state.locked:
                break
            p = float(model.predict_proba(row[feats].values.reshape(1, -1))[0, 1])
            trust, status, _ = st.session_state.engine.update(p)
            st.session_state.rows.append({
                "window": i, "user_true": row["user"],
                "prob_owner": round(p, 3),
                "trust": round(trust, 3), "status": status,
                "amag_mean": round(row["amag_mean"], 3)})
            render(badge, trust_plot, accel_plot, table, status)
            if status == "LOCKED":
                st.session_state.locked = True
                break
            time.sleep(0.5)

    render(badge, trust_plot, accel_plot, table,
           st.session_state.engine.status())

    if st.session_state.locked:
        with pin_box.form("pin"):
            pin = st.text_input("Enter PIN to unlock", type="password")
            if st.form_submit_button("Unlock") and pin == "1234":
                st.session_state.engine.reset()
                st.session_state.locked = False
                st.success("Unlocked. Trust reset to 1.0")


def render(badge, trust_plot, accel_plot, table, status):
    """Redraw dashboard widgets from current session state."""
    colors = {"AUTHENTICATED": "#16a34a",
              "WARNING": "#eab308", "LOCKED": "#dc2626"}
    badge.markdown(
        f"<div style='padding:14px;border-radius:10px;background:{colors[status]};"
        f"color:white;font-size:28px;text-align:center;'>{status}</div>",
        unsafe_allow_html=True)
    rows = st.session_state.rows
    if not rows:
        return
    rdf = pd.DataFrame(rows)
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=rdf["trust"], mode="lines+markers", name="trust"))
    fig.add_hline(y=0.7, line_dash="dash", line_color="green")
    fig.add_hline(y=0.4, line_dash="dash", line_color="red")
    fig.update_layout(title="Trust score", yaxis_range=[0, 1], height=320)
    trust_plot.plotly_chart(fig, use_container_width=True)

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(y=rdf["amag_mean"], mode="lines", name="|a|"))
    fig2.update_layout(title="Accel magnitude (per window)", height=320)
    accel_plot.plotly_chart(fig2, use_container_width=True)
    table.dataframe(rdf.tail(8), use_container_width=True)


def tab_results():
    """Metrics / plots / comparison."""
    st.subheader("Metrics")
    m = os.path.join(RES, "metrics.csv")
    if os.path.exists(m):
        st.dataframe(pd.read_csv(m))
    c1, c2 = st.columns(2)
    for img, col in [("roc_curve.png", c1), ("confusion_matrix.png", c2)]:
        p = os.path.join(RES, img)
        if os.path.exists(p):
            col.image(p)
    cmp = os.path.join(RES, "model_comparison.csv")
    if os.path.exists(cmp):
        st.subheader("Model comparison")
        st.dataframe(pd.read_csv(cmp))


def tab_how():
    """Plain-English explanation."""
    st.markdown("""
### How it works

1. **Collect** phone sensors (accelerometer, gyroscope) and touch events (taps, swipes).
2. **Window** the stream into short 5-second slices with 50% overlap.
3. **Extract features** per window — mean, std, RMS, dominant walking frequency, tap duration, pressure, etc.
4. **Classify** each window with a Random Forest: is this the owner or not? Output a probability.
5. **Smooth** with a trust score (exponential moving average). High trust = AUTHENTICATED; drops → WARNING; low → LOCKED → ask for PIN.
""")


def main():
    """Streamlit entry point."""
    st.title("Continuous User Authentication (mobile sensors)")
    df = load_features()
    users = sorted(df["user"].unique())
    owner = st.sidebar.selectbox("Owner user", users, index=0)
    if not os.path.exists(os.path.join(MODELS, f"model_{owner}.joblib")):
        st.warning(f"Train a model first:  python src/train.py --owner {owner}")
        return
    t1, t2, t3 = st.tabs(["Live demo", "Model Results", "How it works"])
    with t1:
        tab_live(df, owner)
    with t2:
        tab_results()
    with t3:
        tab_how()


if __name__ == "__main__":
    main()
