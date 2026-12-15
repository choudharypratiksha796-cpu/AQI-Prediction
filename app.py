from chatbot import render_chatbot
import os
from datetime import date

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# =====================================================
# CONFIG
# =====================================================

MODEL_PATH = "aqi_rf_model.pkl"
STATE_ENCODER_PATH = "state_encoder.pkl"
AREA_ENCODER_PATH = "area_encoder.pkl"
POLLUTANT_ENCODER_PATH = "pollutant_encoder.pkl"

DATA_PATH = "aqi.csv"
DATE_FORMAT = "%d-%m-%Y"          # the CSV stores dates like 30-04-2025

COL_DATE = "date"
COL_STATE = "state"
COL_AREA = "area"
COL_STATIONS = "number_of_monitoring_stations"
COL_POLL = "prominent_pollutants"
COL_AQI = "aqi_value"

# Must match the column order used when the model was trained
FEATURES = [
    "state",
    "area",
    "number_of_monitoring_stations",
    "prominent_pollutants",
    "year",
    "month",
    "day",
]

# Replace with your real test-set scores
MODEL_METRICS = {"R2 score": "0.00", "MAE": "0.00", "RMSE": "0.00"}

SINGLE_POLLUTANTS = ["PM2.5", "PM10", "O3", "CO", "NO2", "SO2", "NH3"]

# =====================================================
# HEALTH RECOMMENDATIONS (general guidance, CPCB categories)
# =====================================================

HEALTH = {
    "Good": {
        "icon": "😊",
        "summary": "Air quality is good and poses little or no risk to health.",
        "outdoor": "Enjoy outdoor activities, sports and exercise as normal.",
        "vulnerable": "No special precautions needed for children and older adults.",
        "conditions": "No special precautions needed. Keep regular medication as prescribed.",
        "home": "Open windows to ventilate your home freely.",
        "mask": "Not needed.",
    },
    "Satisfactory": {
        "icon": "🙂",
        "summary": "Air quality is acceptable. Unusually sensitive people may notice minor discomfort.",
        "outdoor": "Fine for most people. If you are unusually sensitive, go easy on long, intense workouts.",
        "vulnerable": "Normal activity is fine. Watch for coughing or throat irritation.",
        "conditions": "Carry your usual medication. Reduce prolonged heavy exertion if you feel symptoms.",
        "home": "Normal ventilation is fine.",
        "mask": "Not needed for most people.",
    },
    "Moderate": {
        "icon": "😐",
        "summary": "People with lung or heart disease, children and older adults may feel breathing discomfort.",
        "outdoor": "Cut back on prolonged or heavy outdoor exertion. Short walks are fine.",
        "vulnerable": "Limit long periods outdoors and strenuous play or exercise.",
        "conditions": "Limit outdoor exertion and keep quick-relief medication (such as an inhaler) within reach.",
        "home": "Ventilate during the cleaner hours of the day (usually midday). Consider an air purifier.",
        "mask": "Optional. A well-fitted N95/FFP2 is a good idea for sensitive people.",
    },
    "Poor": {
        "icon": "😷",
        "summary": "Breathing discomfort is likely for most people on prolonged exposure.",
        "outdoor": "Avoid prolonged outdoor exertion. Move exercise indoors or to a cleaner time of day.",
        "vulnerable": "Keep children and older adults indoors as much as possible.",
        "conditions": "Stay indoors, keep medication handy and follow your doctor's action plan.",
        "home": "Keep windows closed during peak pollution hours and run an air purifier if you have one.",
        "mask": "Wear an N95/FFP2 mask when you must go outside.",
    },
    "Very Poor": {
        "icon": "🚨",
        "summary": "Respiratory illness is likely with prolonged exposure. Everyone should take care.",
        "outdoor": "Avoid outdoor exercise. Keep trips outside short and only when necessary.",
        "vulnerable": "Children and older adults should stay indoors.",
        "conditions": "Stay indoors. See a doctor if you have breathlessness, chest tightness or worsening cough.",
        "home": "Keep windows closed, use an air purifier and avoid smoke, incense and frying fumes indoors.",
        "mask": "Wear an N95/FFP2 mask whenever you are outdoors.",
    },
    "Severe": {
        "icon": "☠️",
        "summary": "Serious health impact on everyone, especially people with existing illness.",
        "outdoor": "Avoid all outdoor physical activity. Reconsider outdoor events and school sports.",
        "vulnerable": "Children and older adults should stay indoors in a clean-air room.",
        "conditions": "Stay indoors and contact your doctor early if symptoms appear or worsen.",
        "home": "Seal gaps where you can, run purifiers continuously and avoid anything that adds indoor smoke.",
        "mask": "Wear an N95/FFP2 mask any time you step outside.",
    },
}

POLLUTANT_TIPS = {
    "PM2.5": "Very fine particles that reach deep into the lungs. N95/FFP2 masks help; cloth and surgical masks filter far less.",
    "PM10": "Dust and coarse particles that irritate eyes, nose and throat. Avoid construction and dusty roads and wet-clean surfaces at home.",
    "O3": "Ozone is highest on sunny afternoons. Exercise outdoors in the early morning or evening. Masks do not filter ozone.",
    "CO": "A colourless gas. Never run engines, generators or coal fires in closed spaces, and keep rooms ventilated.",
    "NO2": "Mostly from traffic. Avoid exercising along busy roads. It can aggravate asthma.",
    "SO2": "Comes from coal and industry. It can trigger throat irritation and asthma, so keep away from industrial areas.",
    "SO3": "An acidic irritant linked to industrial emissions. Stay away from industrial areas and ventilate your home.",
    "NH3": "An irritant to eyes and airways, linked to fertiliser, farming and industry. Avoid areas with a strong odour.",
}

# =====================================================
# PAGE SETTINGS
# =====================================================

st.set_page_config(
    page_title="India AQI Prediction System",
    page_icon="🌍",
    layout="wide",
)

st.markdown(
    """
    <style>
    .badge {
        display:inline-block; padding:8px 22px; border-radius:30px;
        color:white; font-size:22px; font-weight:700; margin:6px 0 10px 0;
    }
    .advice-box {
        padding:14px 18px; border-radius:10px;
        background:rgba(128,128,128,0.12); border-left:6px solid;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =====================================================
# LOADERS (cached)
# =====================================================


@st.cache_resource
def load_assets():
    return (
        joblib.load(MODEL_PATH),
        joblib.load(STATE_ENCODER_PATH),
        joblib.load(AREA_ENCODER_PATH),
        joblib.load(POLLUTANT_ENCODER_PATH),
    )


@st.cache_data(show_spinner="Loading dataset...")
def load_data(known_areas: tuple):
    """Returns (dataframe, {state: [areas]}, pollutants ordered by frequency)."""
    if not os.path.exists(DATA_PATH):
        return None, {}, []

    wanted = {COL_DATE, COL_STATE, COL_AREA, COL_STATIONS, COL_POLL, COL_AQI}
    df = pd.read_csv(DATA_PATH, usecols=lambda c: c in wanted)

    if COL_DATE in df.columns:
        df[COL_DATE] = pd.to_datetime(df[COL_DATE], format=DATE_FORMAT, errors="coerce")

    known = set(known_areas)
    state_area_map = {}
    if {COL_STATE, COL_AREA}.issubset(df.columns):
        for s, areas in df.groupby(COL_STATE)[COL_AREA]:
            state_area_map[s] = sorted(a for a in areas.unique() if a in known)

    poll_order = []
    if COL_POLL in df.columns:
        poll_order = df[COL_POLL].value_counts().index.tolist()

    return df, state_area_map, poll_order


try:
    model, state_encoder, area_encoder, pollutant_encoder = load_assets()
except Exception as e:
    st.error(f"Could not load the model or encoders: {e}")
    st.stop()

data, STATE_AREA_MAP, POLL_ORDER = load_data(tuple(area_encoder.classes_))
REQUIRED = {COL_STATE, COL_AREA, COL_AQI}
data_ok = data is not None and REQUIRED.issubset(data.columns)

if data_ok and COL_DATE in data.columns and data[COL_DATE].notna().any():
    DATA_MIN, DATA_MAX = data[COL_DATE].min().date(), data[COL_DATE].max().date()
else:
    DATA_MIN, DATA_MAX = None, None

# =====================================================
# HELPERS
# =====================================================


def plot(fig, key):
    """Works on both older and newer Streamlit versions."""
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key)


def get_category(aqi):
    """CPCB (India) AQI categories: label and colour."""
    if aqi <= 50:
        return "Good", "#2ecc71"
    if aqi <= 100:
        return "Satisfactory", "#9ACD32"
    if aqi <= 200:
        return "Moderate", "#f1c40f"
    if aqi <= 300:
        return "Poor", "#e67e22"
    if aqi <= 400:
        return "Very Poor", "#e74c3c"
    return "Severe", "#7b0000"


def areas_for_state(state):
    """Areas that belong to the chosen state, sorted A-Z."""
    areas = STATE_AREA_MAP.get(state)
    if areas:
        return areas
    return sorted(area_encoder.classes_)


def pollutant_options():
    """All encoder pollutants, most common (in your data) first."""
    classes = list(pollutant_encoder.classes_)
    ordered = [p for p in POLL_ORDER if p in classes]
    rest = sorted(p for p in classes if p not in ordered)
    return ordered + rest


def area_defaults(state, area):
    """Most common station count and pollutant for this area in the data."""
    if not data_ok or COL_STATIONS not in data.columns or COL_POLL not in data.columns:
        return 5, None
    sub = data[(data[COL_STATE] == state) & (data[COL_AREA] == area)]
    if sub.empty:
        return 5, None
    return int(sub[COL_STATIONS].mode().iloc[0]), sub[COL_POLL].mode().iloc[0]


def build_input(state, area, pollutant, stations, d):
    return pd.DataFrame(
        {
            "state": [state_encoder.transform([state])[0]],
            "area": [area_encoder.transform([area])[0]],
            "number_of_monitoring_stations": [stations],
            "prominent_pollutants": [pollutant_encoder.transform([pollutant])[0]],
            "year": [d.year],
            "month": [d.month],
            "day": [d.day],
        }
    )[FEATURES]


def predict_aqi(state, area, pollutant, stations, d):
    return float(model.predict(build_input(state, area, pollutant, stations, d))[0])


def prediction_range(state, area, pollutant, stations, d):
    """Middle 80% of the individual trees: a rough idea of uncertainty."""
    if not hasattr(model, "estimators_"):
        return None
    X = build_input(state, area, pollutant, stations, d).values
    preds = np.array([t.predict(X)[0] for t in model.estimators_])
    return float(np.percentile(preds, 10)), float(np.percentile(preds, 90))


def gauge_chart(value, title="AQI Level"):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            title={"text": title},
            gauge={
                "axis": {"range": [0, 500]},
                "bar": {"color": "#2c3e50"},
                "steps": [
                    {"range": [0, 50], "color": "#2ecc71"},
                    {"range": [50, 100], "color": "#9ACD32"},
                    {"range": [100, 200], "color": "#f1c40f"},
                    {"range": [200, 300], "color": "#e67e22"},
                    {"range": [300, 400], "color": "#e74c3c"},
                    {"range": [400, 500], "color": "#7b0000"},
                ],
            },
        )
    )
    fig.update_layout(height=320, margin=dict(l=20, r=20, t=60, b=10))
    return fig


def category_badge(aqi):
    label, colour = get_category(aqi)
    st.markdown(
        f"<span class='badge' style='background:{colour};'>{label}</span>",
        unsafe_allow_html=True,
    )
    return label, colour


def render_health(aqi, pollutant_str):
    label, colour = get_category(aqi)
    h = HEALTH[label]

    st.markdown(
        f"<div class='advice-box' style='border-color:{colour};'>"
        f"<b>{h['icon']} {label}:</b> {h['summary']}</div>",
        unsafe_allow_html=True,
    )
    st.write("")

    items = [
        ("🏃 Outdoor activity", h["outdoor"]),
        ("👶 Children & older adults", h["vulnerable"]),
        ("🫁 Asthma, heart or lung conditions", h["conditions"]),
        ("🏠 At home", h["home"]),
        ("😷 Mask", h["mask"]),
    ]
    cols = st.columns(3)
    for i, (title, text) in enumerate(items):
        with cols[i % 3]:
            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.write(text)

    pollutants = [p.strip() for p in str(pollutant_str).split(",")]
    tips = [(p, POLLUTANT_TIPS[p]) for p in pollutants if p in POLLUTANT_TIPS]
    if tips:
        st.markdown("**About the main pollutant(s)**")
        for p, tip in tips:
            st.markdown(f"- **{p}:** {tip}")

    st.caption(
        "General guidance based on the AQI category, not medical advice. "
        "If you have a health condition, follow your doctor's advice."
    )


# =====================================================
# HEADER
# =====================================================

st.markdown(
    "<h1 style='text-align:center;color:#2E86C1;'>🌍 India AQI Prediction System</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<div style='text-align:center'>Predict air quality for an Indian state and area, "
    "get health recommendations, and explore trends.</div>",
    unsafe_allow_html=True,
)
st.write("---")

# =====================================================
# SIDEBAR INPUTS
# =====================================================

st.sidebar.header("🔧 Enter AQI Inputs")

state = st.sidebar.selectbox("Select State", sorted(state_encoder.classes_))

area_list = areas_for_state(state)
area = st.sidebar.selectbox(
    f"Select Area ({len(area_list)} in {state})",
    area_list,
    key=f"area_{state}",
)

default_stations, default_poll = area_defaults(state, area)
poll_list = pollutant_options()
poll_index = poll_list.index(default_poll) if default_poll in poll_list else 0

pollutant = st.sidebar.selectbox(
    "Prominent Pollutant",
    poll_list,
    index=poll_index,
    key=f"poll_{state}_{area}",
)
stations = st.sidebar.number_input(
    "Number of Monitoring Stations",
    min_value=1,
    value=max(1, default_stations),
    key=f"stn_{state}_{area}",
)
if data_ok:
    st.sidebar.caption("Pollutant and stations default to this area's most common values.")

chosen_date = st.sidebar.date_input("Date", value=date.today())

predict_clicked = st.sidebar.button("🚀 Predict AQI", type="primary")

if not data_ok:
    st.sidebar.warning(
        f"'{DATA_PATH}' was not found next to app.py. Areas will not be filtered by state "
        "and the Trends/Insights charts are disabled."
    )

if predict_clicked:
    try:
        with st.spinner("Predicting..."):
            value = predict_aqi(state, area, pollutant, stations, chosen_date)
            rng = prediction_range(state, area, pollutant, stations, chosen_date)
            by_pollutant = {
                p: predict_aqi(state, area, p, stations, chosen_date)
                for p in SINGLE_POLLUTANTS
                if p in pollutant_encoder.classes_
            }
        st.session_state["result"] = {
            "state": state,
            "area": area,
            "pollutant": pollutant,
            "stations": stations,
            "date": chosen_date,
            "aqi": value,
            "range": rng,
            "by_pollutant": by_pollutant,
        }
        st.session_state["messages"] = []
    except Exception as e:
        st.error(f"Prediction failed: {e}")

# =====================================================
# TABS
# =====================================================

tab_pred, tab_compare, tab_trends = st.tabs(
    ["🎯 Prediction", "⚖️ Compare Areas", "📈 Trends"]
)

# -----------------------------------------------------
# TAB 1: PREDICTION
# -----------------------------------------------------
with tab_pred:
    result = st.session_state.get("result")

    if result is None:
        st.info("Choose your inputs in the sidebar and click **Predict AQI**.")
    else:
        aqi = result["aqi"]
        label, colour = get_category(aqi)

        st.success(
            f"Prediction for {result['area']}, {result['state']} "
            f"on {result['date'].strftime('%d %b %Y')}"
        )

        if DATA_MIN and not (DATA_MIN <= result["date"] <= DATA_MAX):
            st.caption(
                f"Note: the data covers {DATA_MIN:%d %b %Y} to {DATA_MAX:%d %b %Y}. "
                "For dates outside it, the estimate relies mostly on location, pollutant "
                "and time of year."
            )

        # Compare with this area's historical average
        hist_avg = None
        if data_ok:
            sub = data[(data[COL_STATE] == result["state"]) & (data[COL_AREA] == result["area"])]
            if not sub.empty:
                hist_avg = float(sub[COL_AQI].mean())

        col1, col2 = st.columns([1, 1.4])
        with col1:
            if hist_avg is not None:
                st.metric(
                    "Predicted AQI",
                    round(aqi, 1),
                    delta=f"{aqi - hist_avg:+.1f} vs area average ({hist_avg:.0f})",
                    delta_color="inverse",
                )
            else:
                st.metric("Predicted AQI", round(aqi, 1))
            category_badge(aqi)
            if result["range"]:
                low, high = result["range"]
                st.caption(
                    f"Likely range (middle 80% of the model's trees): **{low:.0f} to {high:.0f}**"
                )
        with col2:
            plot(gauge_chart(aqi), key="gauge_main")

        st.write("---")
        st.subheader("🩺 Health recommendations")
        render_health(aqi, result["pollutant"])

        st.write("---")
        st.subheader("Predicted AQI by pollutant")
        poll_df = (
            pd.DataFrame(
                {
                    "Pollutant": list(result["by_pollutant"].keys()),
                    "Predicted AQI": list(result["by_pollutant"].values()),
                }
            )
            .sort_values("Predicted AQI", ascending=False)
            .reset_index(drop=True)
        )
        poll_df["Color"] = poll_df["Predicted AQI"].apply(lambda v: get_category(v)[1])
        fig_poll = px.bar(
            poll_df, x="Pollutant", y="Predicted AQI",
            color="Color", color_discrete_map="identity",
        )
        fig_poll.update_layout(showlegend=False, height=340)
        plot(fig_poll, key="poll_bar")

        out = pd.DataFrame(
            [
                {
                    "state": result["state"],
                    "area": result["area"],
                    "date": result["date"],
                    "pollutant": result["pollutant"],
                    "stations": result["stations"],
                    "predicted_aqi": round(aqi, 2),
                    "category": label,
                    "main_advice": HEALTH[label]["summary"],
                }
            ]
        )
        st.download_button(
            "⬇️ Download result (CSV)",
            out.to_csv(index=False).encode("utf-8"),
            file_name="aqi_prediction.csv",
            mime="text/csv",
        )

# -----------------------------------------------------
# TAB 2: COMPARE AREAS
# -----------------------------------------------------
with tab_compare:
    st.subheader("Compare two locations")
    st.caption("Uses the pollutant, stations and date chosen in the sidebar.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Location A**")
        state_a = st.selectbox("State", sorted(state_encoder.classes_), key="state_a")
        area_a = st.selectbox("Area", areas_for_state(state_a), key=f"area_a_{state_a}")
    with c2:
        st.markdown("**Location B**")
        state_b = st.selectbox("State", sorted(state_encoder.classes_), key="state_b")
        area_b = st.selectbox("Area", areas_for_state(state_b), key=f"area_b_{state_b}")

    if st.button("Compare", key="compare_btn"):
        try:
            aqi_a = predict_aqi(state_a, area_a, pollutant, stations, chosen_date)
            aqi_b = predict_aqi(state_b, area_b, pollutant, stations, chosen_date)

            g1, g2 = st.columns(2)
            with g1:
                plot(gauge_chart(aqi_a, area_a), key="gauge_a")
                lab_a, _ = category_badge(aqi_a)
                st.caption(HEALTH[lab_a]["summary"])
            with g2:
                plot(gauge_chart(aqi_b, area_b), key="gauge_b")
                lab_b, _ = category_badge(aqi_b)
                st.caption(HEALTH[lab_b]["summary"])

            diff = abs(aqi_a - aqi_b)
            if diff < 0.05:
                st.info("Both locations have about the same predicted AQI.")
            else:
                cleaner = f"{area_a}, {state_a}" if aqi_a < aqi_b else f"{area_b}, {state_b}"
                st.info(f"{cleaner} is predicted to have cleaner air, by {diff:.1f} AQI points.")
        except Exception as e:
            st.error(f"Comparison failed: {e}")

# -----------------------------------------------------
# TAB 3: TRENDS
# -----------------------------------------------------
with tab_trends:
    st.subheader(f"Historical AQI: {area}, {state}")

    if not data_ok or COL_DATE not in data.columns:
        st.info("Add aqi.csv next to app.py to see historical trends.")
    else:
        hist = (
            data[(data[COL_STATE] == state) & (data[COL_AREA] == area)]
            .dropna(subset=[COL_DATE, COL_AQI])
            .sort_values(COL_DATE)
        )
        if hist.empty:
            st.warning("No historical records found for this area.")
        else:
            hist = hist.assign(rolling=hist[COL_AQI].rolling(30, min_periods=5).mean())

            fig_t = go.Figure()
            fig_t.add_trace(go.Scatter(
                x=hist[COL_DATE], y=hist[COL_AQI], mode="lines",
                name="Daily AQI", line=dict(color="rgba(46,134,193,0.35)"),
            ))
            fig_t.add_trace(go.Scatter(
                x=hist[COL_DATE], y=hist["rolling"], mode="lines",
                name="30-day average", line=dict(color="#e67e22", width=3),
            ))
            for y in (100, 200, 300):
                fig_t.add_hline(y=y, line_dash="dot", line_color="gray")
            fig_t.update_layout(height=400, yaxis_title="AQI", xaxis_title="Date",
                                legend=dict(orientation="h", y=1.1))
            plot(fig_t, key="trend_line")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Average AQI", f"{hist[COL_AQI].mean():.1f}")
            m2.metric("Best (lowest)", f"{hist[COL_AQI].min():.0f}")
            m3.metric("Worst (highest)", f"{hist[COL_AQI].max():.0f}")
            m4.metric("Records", f"{len(hist):,}")

            st.markdown("**Average AQI by month (seasonal pattern)**")
            monthly = (
                hist.groupby(hist[COL_DATE].dt.month)[COL_AQI].mean().reset_index()
            )
            monthly.columns = ["month", "avg_aqi"]
            monthly["Month"] = monthly["month"].apply(
                lambda m: pd.Timestamp(2000, int(m), 1).strftime("%b")
            )
            monthly["Color"] = monthly["avg_aqi"].apply(lambda v: get_category(v)[1])
            fig_m = px.bar(monthly, x="Month", y="avg_aqi", color="Color",
                           color_discrete_map="identity")
            fig_m.update_layout(showlegend=False, height=320, yaxis_title="Average AQI")
            plot(fig_m, key="trend_month")

# =====================================================
# CHATBOT
# =====================================================

result = st.session_state.get("result")
if result:
    render_chatbot({
        **result,
        "date": str(result["date"]),
        "category": get_category(result["aqi"])[0],
    })