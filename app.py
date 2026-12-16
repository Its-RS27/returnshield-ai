import csv
import io
from collections import Counter

import plotly.graph_objects as go
import streamlit as st

from ie_engine import (
    DEFAULT_WORKERS,
    STATIONS,
    _erlang_c_metrics,
    calculate_arrival_rate,
    calculate_station_metrics,
    load_returns_data,
    optimize_staffing,
)
from ai_advisor import (
    generate_floor_brief,
    triage_return_note,
)


DISPOSITIONS = ("Restock", "Refurbish", "Liquidate", "Scrap")
WORKER_SLIDER_KEYS = {
    station: f"workers_{station.lower()}" for station in STATIONS
}


@st.cache_data
def get_returns_data():
    return load_returns_data()


def calculate_dashboard_metrics(workers, volume_multiplier, baseline_metrics):
    stations = {}
    for station in STATIONS:
        baseline = baseline_metrics["stations"][station]
        arrival_rate = (
            baseline["arrival_rate_boxes_per_hour"] * volume_multiplier
        )
        capacity, utilization, wip, lead_time = _erlang_c_metrics(
            arrival_rate,
            baseline["average_processing_mins"],
            workers[station],
        )
        stations[station] = {
            "workers": workers[station],
            "arrival_rate_boxes_per_hour": arrival_rate,
            "average_processing_mins": baseline["average_processing_mins"],
            "capacity_boxes_per_hour": capacity,
            "utilization_pct": utilization * 100.0,
            "wip_boxes": wip,
            "lead_time_hours": lead_time,
        }

    bottleneck = max(
        STATIONS, key=lambda station: stations[station]["utilization_pct"]
    )
    refurbish_fraction = baseline_metrics["refurbish_fraction"]
    total_lead_time = sum(
        stations[station]["lead_time_hours"]
        * (refurbish_fraction if station == "Refurbish" else 1.0)
        for station in STATIONS
    )
    return {
        "stations": stations,
        "primary_bottleneck_station": bottleneck,
        "total_lead_time_hours": total_lead_time,
        "total_wip_boxes": sum(
            station["wip_boxes"] for station in stations.values()
        ),
    }


def format_hours(value):
    return "Unstable" if value == float("inf") else f"{value:.2f}"


def build_simulation_report_csv(metrics):
    report = io.StringIO(newline="")
    writer = csv.writer(report)
    writer.writerow(
        [
            "Station",
            "Workers",
            "Capacity/hr",
            "Utilization %",
            "WIP",
            "Lead Time (hrs)",
        ]
    )
    for station in STATIONS:
        station_metrics = metrics["stations"][station]
        utilization = station_metrics["utilization_pct"]
        writer.writerow(
            [
                station,
                station_metrics["workers"],
                f"{station_metrics['capacity_boxes_per_hour']:.2f}",
                "Unstable" if utilization == float("inf") else f"{utilization:.2f}",
                format_hours(station_metrics["wip_boxes"]),
                format_hours(station_metrics["lead_time_hours"]),
            ]
        )
    return report.getvalue()


def optimize_staffing_sliders():
    total_workers = sum(
        st.session_state[WORKER_SLIDER_KEYS[station]] for station in STATIONS
    )
    recommendation = optimize_staffing(total_workers=total_workers)
    for station in STATIONS:
        st.session_state[WORKER_SLIDER_KEYS[station]] = recommendation[station]
    st.session_state["optimized_staffing"] = recommendation


st.set_page_config(
    page_title="ReturnShield | Operations",
    page_icon="📦",
    layout="wide",
)

st.markdown(
    """
    <style>
        .stApp { background: #0E1117; color: #F8FAFC; }
        [data-testid="stSidebar"] {
            background: #0E1117;
            color: #F8FAFC;
        }
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p,
        [data-testid="stWidgetLabel"] p,
        [data-testid="stMetricLabel"],
        [data-testid="stMetricValue"],
        [data-testid="stMetricDelta"],
        [data-testid="stCaptionContainer"] *,
        .stCaption,
        h1, h2, h3 {
            color: #F8FAFC !important;
        }
        [data-testid="stMetric"] {
            background: #161B22;
            border: 1px solid #30363D;
            border-radius: 12px;
            padding: 18px 20px;
        }
        div.stButton > button,
        div.stDownloadButton > button {
            background-color: #FF4B4B;
            border-color: #FF4B4B;
            color: #FFFFFF !important;
        }
        div.stButton > button:hover,
        div.stButton > button:focus,
        div.stButton > button:active,
        div.stDownloadButton > button:hover,
        div.stDownloadButton > button:focus,
        div.stDownloadButton > button:active {
            background-color: #E03E3E;
            border-color: #E03E3E;
            color: #FFFFFF !important;
        }
        div.stButton > button *,
        div.stDownloadButton > button * {
            color: #FFFFFF !important;
        }
        h1 { letter-spacing: -0.035em; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Returns Operations")
st.caption("Reverse-logistics performance and staffing overview")

with st.sidebar:
    st.header("Scenario controls")
    volume_multiplier = st.slider(
        "Return Volume Multiplier",
        min_value=1.0,
        max_value=10.0,
        value=1.0,
        step=0.1,
        format="%.1fx",
    )

    st.subheader("Workers per station")
    for station in STATIONS:
        worker_key = WORKER_SLIDER_KEYS[station]
        st.session_state.setdefault(worker_key, DEFAULT_WORKERS[station])
        st.session_state[worker_key] = min(
            max(st.session_state[worker_key], 1), 20
        )
    workers = {
        station: st.slider(
            station,
            min_value=1,
            max_value=20,
            step=1,
            key=WORKER_SLIDER_KEYS[station],
        )
        for station in STATIONS
    }

    optimize_clicked = st.button(
        "Auto-Optimize Staffing",
        width="stretch",
        on_click=optimize_staffing_sliders,
    )
    if optimize_clicked:
        recommendation = st.session_state["optimized_staffing"]
        split = " · ".join(
            f"{station} {recommendation[station]}" for station in STATIONS
        )
        st.success(f"Recommended split ({sum(recommendation.values())} workers)\n\n{split}")

rows = get_returns_data()
baseline_metrics = calculate_station_metrics(workers)
metrics = calculate_dashboard_metrics(
    workers, volume_multiplier, baseline_metrics
)
rate = calculate_arrival_rate(rows) * volume_multiplier
overloaded = any(
    metrics["stations"][station]["utilization_pct"] >= 100
    for station in STATIONS
)

kpi_columns = st.columns(4)
kpi_columns[0].metric("Arrival Rate (boxes/hr)", f"{rate:.2f}")
kpi_columns[1].metric(
    "Primary Bottleneck", metrics["primary_bottleneck_station"]
)
kpi_columns[2].metric(
    "Dock-to-Stock Lead Time",
    (
        "Overloaded (∞)"
        if overloaded
        else f"{format_hours(metrics['total_lead_time_hours'])} hrs"
    ),
)
if overloaded:
    kpi_columns[3].metric("Total Floor WIP", "Queue Growing")
else:
    kpi_columns[3].metric(
        "Total Floor WIP",
        format_hours(metrics["total_wip_boxes"]),
        "boxes",
    )

st.divider()
chart_columns = st.columns((1.25, 1))

station_utilizations = [
    metrics["stations"][station]["utilization_pct"] for station in STATIONS
]
utilization_colors = [
    "#FF4B4B" if utilization > 85 else "#4F7DF3"
    for utilization in station_utilizations
]
utilization_chart = go.Figure(
    go.Bar(
        x=list(STATIONS),
        y=station_utilizations,
        marker_color=utilization_colors,
        text=[
            "Unstable" if value == float("inf") else f"{value:.1f}%"
            for value in station_utilizations
        ],
        textposition="outside",
        cliponaxis=False,
    )
)
utilization_chart.add_hline(
    y=100,
    line_dash="dash",
    line_color="#CBD5E1",
    annotation_text="100% capacity",
    annotation_position="top right",
    annotation_font_color="#F8FAFC",
)
utilization_chart.update_layout(
    title=dict(text="Station Utilization", font=dict(color="#F8FAFC")),
    font=dict(color="#F8FAFC"),
    template="plotly_dark",
    yaxis_title=dict(text="Utilization (%)", font=dict(color="#CBD5E1")),
    xaxis_title=None,
    xaxis=dict(tickfont=dict(color="#CBD5E1"), gridcolor="#30363D"),
    yaxis=dict(
        rangemode="tozero",
        tickfont=dict(color="#CBD5E1"),
        gridcolor="#30363D",
    ),
    plot_bgcolor="#0E1117",
    paper_bgcolor="#0E1117",
    margin=dict(l=20, r=20, t=55, b=20),
    height=390,
    showlegend=False,
)

disposition_counts = Counter(row["true_disposition"] for row in rows)
disposition_values = [disposition_counts.get(name, 0) for name in DISPOSITIONS]
disposition_chart = go.Figure(
    go.Pie(
        labels=list(DISPOSITIONS),
        values=disposition_values,
        hole=0.62,
        marker_colors=["#4f7df3", "#31a88a", "#f0a43c", "#e55353"],
        textinfo="label+percent",
        textposition="outside",
        textfont=dict(color="#F8FAFC"),
        automargin=True,
        sort=False,
    )
)
disposition_chart.update_layout(
    title=dict(text="Disposition Breakdown", font=dict(color="#F8FAFC")),
    font=dict(color="#F8FAFC"),
    template="plotly_dark",
    plot_bgcolor="#0E1117",
    paper_bgcolor="#0E1117",
    margin=dict(l=65, r=65, t=70, b=100),
    height=430,
    legend=dict(
        orientation="h",
        y=-0.18,
        x=0.5,
        xanchor="center",
        yanchor="top",
        bgcolor="rgba(0,0,0,0)",
        font=dict(color="#F8FAFC"),
    ),
)

with chart_columns[0]:
    st.plotly_chart(utilization_chart, width="stretch")
with chart_columns[1]:
    st.plotly_chart(disposition_chart, width="stretch")

st.divider()
st.header("AI Floor Assistant")
triage_tab, copilot_tab = st.tabs(
    ["Live AI Return Triage", "AI Operations Copilot"]
)

with triage_tab:
    customer_note = st.text_area(
        "Customer return note",
        placeholder="Paste the customer's note about the returned item...",
        key="ai_customer_note",
    )
    triage_columns = st.columns(2)
    with triage_columns[0]:
        category = st.selectbox(
            "Product category",
            ("Electronics", "Apparel", "Home & Kitchen", "Footwear"),
            key="ai_return_category",
        )
    with triage_columns[1]:
        item_value_inr = st.number_input(
            "Item value (INR)",
            min_value=0.0,
            value=5000.0,
            step=500.0,
            key="ai_item_value",
        )

    if st.button("Triage Package", key="triage_package"):
        if not customer_note.strip():
            st.warning("Enter a customer note before triaging the package.")
        else:
            try:
                triage = triage_return_note(
                    customer_note, category, item_value_inr
                )
            except Exception as error:
                st.error(f"AI return triage failed: {error}")
            else:
                st.subheader(triage["recommended_disposition"])
                st.metric(
                    "Estimated Inspection Time Saved",
                    f"{triage['estimated_inspection_time_saved_mins']} mins",
                )
                st.write(triage["floor_routing_reason"])

with copilot_tab:
    st.caption(
        "Recommendations use the current scenario controls and live floor metrics."
    )
    if st.button("Analyze Current Floor", key="analyze_current_floor"):
        bottleneck = metrics["primary_bottleneck_station"]
        bottleneck_utilization = metrics["stations"][bottleneck]["utilization_pct"]
        utilization_summary = (
            "Unstable"
            if bottleneck_utilization == float("inf")
            else round(bottleneck_utilization, 1)
        )
        metrics_summary = {
            "arrival_rate_boxes_per_hour": round(rate, 2),
            "bottleneck_station": bottleneck,
            "bottleneck_utilization_pct": utilization_summary,
            "total_wip_boxes": format_hours(metrics["total_wip_boxes"]),
            "total_lead_time_hours": format_hours(
                metrics["total_lead_time_hours"]
            ),
        }
        try:
            recommendations = generate_floor_brief(metrics_summary)
        except Exception as error:
            st.error(f"AI operations analysis failed: {error}")
        else:
            for index, recommendation in enumerate(recommendations, start=1):
                st.markdown(f"{index}. {recommendation}")

st.divider()
st.download_button(
    "Download Simulation Report (CSV)",
    data=build_simulation_report_csv(metrics),
    file_name="returnshield_simulation_report.csv",
    mime="text/csv",
    width="stretch",
)
