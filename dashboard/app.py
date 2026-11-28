
import streamlit as st
import pandas as pd
import plotly.express as px
import json
import sys

from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Auto Threat Fusion SOC",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE))

from fusion.fusion_engine import (
    fuse_alert,
    correlate_alerts
)

ALERTS = BASE / "alerts_final"

TI_PATH = (
    BASE / "threat_intelligence"
    / "threat_database.json"
)

# ==========================================
# DESIGN
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #e2e8f0;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stMetric"] {
    background-color: #172337;
    border: 1px solid #334155;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #38bdf8;
}

h1, h2, h3 {
    color: #e2e8f0;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# CHARGEMENT THREAT INTELLIGENCE
# ==========================================

with open(TI_PATH, encoding="utf-8") as f:
    threats = json.load(f)["threats"]

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("🛡️ AUTO THREAT FUSION")

st.sidebar.caption(
    "Manufacturer Security Operations Center"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "IDS Analytics",
        "Threat Intelligence",
        "Security Incidents",
        "System Architecture"
    ]
)

st.sidebar.divider()

mode = st.sidebar.radio(
    "Data source",
    [
        "CARLA Demo",
        "Import Simulation Data"
    ]
)

st.sidebar.info(
    "Rule-Based Detection\n\n"
    "Deterministic Fusion\n\n"
    "No Machine Learning"
)

# ==========================================
# CHARGEMENT DES ALERTES
# ==========================================

sources = {}

if mode == "CARLA Demo":

    for path in sorted(
        ALERTS.glob("alerts_*.json")
    ):

        scenario = path.stem.replace(
            "alerts_", "", 1
        )

        with open(path, encoding="utf-8") as f:
            sources[scenario] = json.load(f)

else:

    uploads = st.sidebar.file_uploader(
        "Upload IDS JSON alerts",
        type=["json"],
        accept_multiple_files=True
    )

    for uploaded in uploads:

        try:

            data = json.load(uploaded)

            if not isinstance(data, list):
                raise ValueError(
                    "Expected a JSON list"
                )

            required = {
                "vehicle_id",
                "timestamp",
                "detected_type",
                "risk_score"
            }

            for alert in data:

                if not isinstance(alert, dict):
                    raise ValueError("Invalid alert")

                if not required.issubset(alert):
                    raise ValueError(
                        "Missing IDS fields"
                    )

                if not 0 <= float(
                    alert["risk_score"]
                ) <= 100:
                    raise ValueError(
                        "Invalid risk score"
                    )

                float(alert["timestamp"])

            scenario = Path(
                uploaded.name
            ).stem.replace("alerts_", "", 1)

            sources[scenario] = data

        except Exception as error:

            st.sidebar.error(
                f"{uploaded.name}: {error}"
            )

# ==========================================
# CLOUD THREAT INTELLIGENCE FUSION
# ==========================================

all_incidents = []
all_fused = []
summary = []

for scenario, alerts in sources.items():

    fused = []
    unknown = 0

    for alert in alerts:

        enriched = fuse_alert(
            alert, threats
        )

        if enriched is None:
            unknown += 1
        else:
            enriched["scenario"] = scenario
            fused.append(enriched)

    incidents = correlate_alerts(
        fused, scenario
    )

    for incident in incidents:
        incident["scenario"] = scenario

    all_incidents.extend(incidents)
    all_fused.extend(fused)

    summary.append({
        "scenario": scenario,
        "ids_alerts": len(alerts),
        "fused_alerts": len(fused),
        "unknown_alerts": unknown,
        "incidents": len(incidents)
    })

summary_df = pd.DataFrame(summary)
incidents_df = pd.DataFrame(all_incidents)
fused_df = pd.DataFrame(all_fused)

total_alerts = sum(
    len(a) for a in sources.values()
)

total_incidents = len(all_incidents)

total_unknown = sum(
    s["unknown_alerts"] for s in summary
)

enrichment_rate = (
    len(all_fused) / total_alerts * 100
    if total_alerts else 0
)

reduction = (
    (len(all_fused) - total_incidents)
    / len(all_fused) * 100
    if all_fused else 0
)

vehicles = {
    a["vehicle_id"]
    for alerts in sources.values()
    for a in alerts
}

# ==========================================
# HEADER
# ==========================================

st.title("🛡️ Automotive Cybersecurity SOC")

st.caption(
    "Threat Intelligence Fusion "
    "in Autonomous Vehicles"
)

if sources:
    st.success("Simulation data loaded")
else:
    st.warning("No simulation data loaded")

# ==========================================
# PAGE 1 : OVERVIEW
# ==========================================

if page == "Overview":

    st.header("Security Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "IDS Alerts", total_alerts
    )

    c2.metric(
        "Security Incidents", total_incidents
    )

    c3.metric(
        "Enrichment Rate",
        f"{enrichment_rate:.2f}%"
    )

    c4.metric(
        "Alert Reduction",
        f"{reduction:.2f}%"
    )

    c5, c6, c7 = st.columns(3)

    c5.metric(
        "Vehicles with Alerts",
        len(vehicles)
    )

    c6.metric(
        "Known Threat Profiles",
        len(threats)
    )

    c7.metric(
        "Unknown Alerts",
        total_unknown
    )

    st.divider()

    if not summary_df.empty:

        left, right = st.columns(2)

        with left:

            fig = px.bar(
                summary_df,
                x="scenario",
                y="ids_alerts",
                color="scenario",
                title="IDS Alerts by Scenario",
                text_auto=True,
                template="plotly_dark"
            )

            fig.update_layout(
                showlegend=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with right:

            if total_incidents:

                fig = px.pie(
                    summary_df,
                    names="scenario",
                    values="incidents",
                    hole=0.55,
                    title="Correlated Incidents",
                    template="plotly_dark"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:
                st.info("No incidents")

        st.subheader("Fusion Summary")

        st.dataframe(
            summary_df,
            use_container_width=True,
            hide_index=True
        )

    if not incidents_df.empty:

        st.subheader("Incident Severity")

        severity_df = (
            incidents_df["severity"]
            .value_counts()
            .rename_axis("severity")
            .reset_index(name="count")
        )

        fig = px.bar(
            severity_df,
            x="severity",
            y="count",
            color="severity",
            color_discrete_map={
                "CRITICAL": "#dc2626",
                "HIGH": "#f97316",
                "MEDIUM": "#eab308",
                "LOW": "#22c55e"
            },
            template="plotly_dark",
            text_auto=True
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

# ==========================================
# PAGE 2 : IDS ANALYTICS
# ==========================================

elif page == "IDS Analytics":

    st.header("IDS Performance Analysis")

    st.info(
        "Offline evaluation on three attacked "
        "CARLA scenarios. These are historical "
        "benchmark results, not live metrics."
    )

    # Measured results from the three versions

    comparison = pd.DataFrame([
        {
            "IDS": "V1",
            "TP": 551,
            "TN": 1665,
            "FP": 45,
            "FN": 1249
        },
        {
            "IDS": "V2",
            "TP": 1790,
            "TN": 21,
            "FP": 1689,
            "FN": 10
        },
        {
            "IDS": "Final",
            "TP": 1768,
            "TN": 1070,
            "FP": 640,
            "FN": 32
        }
    ])

    comparison["Accuracy"] = (
        (comparison.TP + comparison.TN)
        / (
            comparison.TP + comparison.TN
            + comparison.FP + comparison.FN
        ) * 100
    )

    comparison["Precision"] = (
        comparison.TP
        / (comparison.TP + comparison.FP)
        * 100
    )

    comparison["Recall"] = (
        comparison.TP
        / (comparison.TP + comparison.FN)
        * 100
    )

    comparison["F1 Score"] = (
        2 * comparison.TP
        / (
            2 * comparison.TP
            + comparison.FP
            + comparison.FN
        ) * 100
    )

    comparison["False Positive Rate"] = (
        comparison.FP
        / (comparison.FP + comparison.TN)
        * 100
    )

    comparison = comparison.round(2)

    st.subheader("IDS Version Comparison")

    fig = px.bar(
        comparison,
        x="IDS",
        y=[
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ],
        barmode="group",
        template="plotly_dark",
        labels={"value": "Performance (%)"}
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("False Positive Rate")

    fig = px.bar(
        comparison,
        x="IDS",
        y="False Positive Rate",
        color="IDS",
        text_auto=True,
        template="plotly_dark"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Confusion Matrix")

    selected_ids = st.selectbox(
        "Select IDS version",
        comparison["IDS"].tolist()
    )

    row = comparison[
        comparison["IDS"] == selected_ids
    ].iloc[0]

    matrix = [
        [int(row.TN), int(row.FP)],
        [int(row.FN), int(row.TP)]
    ]

    fig = px.imshow(
        matrix,
        x=["Normal", "Attack"],
        y=["Normal", "Attack"],
        text_auto=True,
        color_continuous_scale="Blues",
        labels={
            "x": "Predicted",
            "y": "Actual",
            "color": "Samples"
        },
        template="plotly_dark"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Final IDS — Attack Analysis")

    evaluation_path = (
        ALERTS / "evaluation_summary.csv"
    )

    evaluation_upload = st.file_uploader(
        "Optional: upload evaluation_summary.csv",
        type=["csv"]
    )

    evaluation = None

    if evaluation_upload:
        evaluation = pd.read_csv(
            evaluation_upload
        )

    elif mode == "CARLA Demo" and evaluation_path.exists():
        evaluation = pd.read_csv(
            evaluation_path
        )

    if evaluation is not None:

        st.dataframe(
            evaluation,
            use_container_width=True,
            hide_index=True
        )

    st.warning(
        "High recall does not guarantee "
        "low false positives. The final IDS "
        "still generates false alerts in "
        "attacked scenarios."
    )

# ==========================================
# PAGE 3 : THREAT INTELLIGENCE
# ==========================================

elif page == "Threat Intelligence":

    st.header("Threat Intelligence Database")

    st.caption(
        "Local curated threat knowledge base"
    )

    for attack_type, threat in threats.items():

        with st.expander(
            f"{threat['threat_id']} — "
            f"{threat['name']}",
            expanded=True
        ):

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Threat Score",
                threat["threat_score"]
            )

            c2.metric(
                "Severity",
                threat["severity"]
            )

            c3.metric(
                "Category",
                threat["category"]
            )

            st.write(threat["description"])

            st.markdown("**Target**")

            st.write(threat["target"])

            st.markdown("**Indicators**")

            for indicator in threat["indicators"]:
                st.write("•", indicator)

            st.markdown("**Affected Systems**")

            for system in threat["affected_systems"]:
                st.write("•", system)

            st.markdown("**Potential Impact**")

            for impact in threat["potential_impact"]:
                st.write("•", impact)

            st.markdown("**Recommendations**")

            for recommendation in threat["recommendations"]:
                st.write("•", recommendation)

# ==========================================
# PAGE 4 : SECURITY INCIDENTS
# ==========================================

elif page == "Security Incidents":

    st.header("Correlated Security Incidents")

    if incidents_df.empty:

        st.info("No security incidents")

    else:

        c1, c2 = st.columns(2)

        scenario_filter = c1.selectbox(
            "Scenario",
            ["All"] + sorted(
                incidents_df["scenario"]
                .unique().tolist()
            )
        )

        severity_filter = c2.selectbox(
            "Severity",
            ["All", "CRITICAL", "HIGH",
             "MEDIUM", "LOW"]
        )

        filtered = incidents_df.copy()

        if scenario_filter != "All":

            filtered = filtered[
                filtered["scenario"]
                == scenario_filter
            ]

        if severity_filter != "All":

            filtered = filtered[
                filtered["severity"]
                == severity_filter
            ]

        columns = [
            "incident_id",
            "vehicle_id",
            "attack_name",
            "severity",
            "max_fusion_score",
            "alert_count",
            "duration_seconds"
        ]

        st.dataframe(
            filtered[columns],
            use_container_width=True,
            hide_index=True
        )

        if not filtered.empty:

            st.subheader("Incident Timeline")

            fig = px.scatter(
                filtered,
                x="start_time",
                y="scenario",
                size="alert_count",
                color="severity",
                hover_name="incident_id",
                hover_data=[
                    "end_time",
                    "attack_name",
                    "max_fusion_score"
                ],
                labels={
                    "start_time": "Simulation time (s)"
                },
                template="plotly_dark"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            selected = st.selectbox(
                "Select Incident",
                filtered["incident_id"].tolist()
            )

            incident = filtered[
                filtered["incident_id"] == selected
            ].iloc[0]

            st.subheader(incident["attack_name"])

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Risk Score",
                incident["max_fusion_score"]
            )

            c2.metric(
                "Severity",
                incident["severity"]
            )

            c3.metric(
                "Alert Count",
                int(incident["alert_count"])
            )

            st.write(
                "Vehicle:",
                incident["vehicle_id"]
            )

            st.write(
                "Start:",
                incident["start_time"],
                "seconds"
            )

            st.write(
                "End:",
                incident["end_time"],
                "seconds"
            )

            st.markdown("**Potential Impact**")

            for impact in incident["potential_impact"]:
                st.write("•", impact)

            st.markdown("**Recommended Actions**")

            for action in incident["recommendations"]:
                st.write("•", action)

        st.download_button(
            "Download Filtered Incidents",
            data=filtered.to_json(
                orient="records",
                indent=2
            ),
            file_name="security_incidents.json",
            mime="application/json"
        )

# ==========================================
# PAGE 5 : SYSTEM ARCHITECTURE
# ==========================================

elif page == "System Architecture":

    st.header("Edge–Cloud Architecture")

    st.graphviz_chart("""
    digraph {
        rankdir=TB;
        node [
            shape=box,
            style="rounded,filled",
            fillcolor="#172337",
            fontcolor="white",
            color="#38bdf8"
        ];

        edge [color="#94a3b8"];

        CARLA [label="CARLA Simulator"];
        Sensors [label="GPS / IMU / Speed"];
        Attack [label="GPS Spoofing"];
        IDS [label="Rule-Based IDS - Edge"];
        Export [label="JSON Security Alerts"];
        TI [label="Threat Intelligence Database"];
        Fusion [label="Cloud Fusion Engine"];
        SOC [label="Hosted SOC Dashboard"];

        CARLA -> Sensors;
        Sensors -> Attack;
        Attack -> IDS;
        IDS -> Export;
        Export -> Fusion;
        TI -> Fusion;
        Fusion -> SOC;
    }
    """)

    st.subheader("Academic Simulation")

    st.write(
        "CARLA generates sensor data. "
        "GPS spoofing is simulated offline. "
        "The IDS detects anomalies and exports "
        "security alerts. The web application "
        "performs threat enrichment and "
        "temporal correlation."
    )

    st.subheader("Real-World Industrial Vision")

    st.write(
        "In a production vehicle, embedded IDS "
        "alerts would be transmitted automatically "
        "through a secure telematics gateway "
        "to the manufacturer's cloud platform."
    )

    st.subheader("Privacy")

    st.write(
        "Raw GPS coordinates and complete vehicle "
        "trajectories remain at the Edge. "
        "Only security alerts and pseudonymous "
        "vehicle identifiers are processed here."
    )

    st.subheader("Fusion Method")

    st.latex(
        r"S_{fusion}=0.7S_{IDS}+0.3S_{TI}"
    )

    st.write(
        "Deterministic weighted fusion and "
        "temporal correlation with a maximum "
        "gap of two seconds."
    )

    st.warning(
        "The current prototype uses file-based "
        "simulation, not live vehicle telemetry. "
        "Fusion scores are experimental and "
        "do not independently confirm attacks."
    )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "AUTO THREAT FUSION | "
    "Autonomous Vehicles Cybersecurity | "
    "Rule-Based IDS | Edge–Cloud Architecture"
)
