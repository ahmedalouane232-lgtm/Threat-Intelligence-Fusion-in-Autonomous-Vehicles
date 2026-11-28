import json
from pathlib import Path
import pandas as pd

# ==========================================
# CONFIGURATION
# ==========================================

BASE = Path(__file__).resolve().parent.parent

ALERTS = BASE / "alerts_final"

TI_DATABASE = (
    BASE / "threat_intelligence"
    / "threat_database.json"
)

OUTPUT = BASE / "incidents"

OUTPUT.mkdir(exist_ok=True)

IDS_WEIGHT = 0.7
TI_WEIGHT = 0.3

# Intervalle maximal entre alertes
# appartenant au meme incident

MAX_ALERT_GAP = 2.0


# ==========================================
# 1. CHARGEMENT THREAT INTELLIGENCE
# ==========================================

def load_threat_intelligence():

    with open(TI_DATABASE, "r", encoding="utf-8") as f:
        database = json.load(f)

    threats = database["threats"]

    print("[OK] Threat Intelligence chargee")
    print("Menaces connues :", len(threats))

    return threats


# ==========================================
# 2. CLASSIFICATION DE LA SEVERITE
# ==========================================

def classify_severity(score):

    if score >= 90:
        return "CRITICAL"

    if score >= 75:
        return "HIGH"

    if score >= 60:
        return "MEDIUM"

    return "LOW"


# ==========================================
# 3. FUSION ET ENRICHISSEMENT
# ==========================================

def fuse_alert(alert, threats):

    attack_type = alert["detected_type"]

    threat = threats.get(attack_type)

    if threat is None:
        return None

    ids_score = float(alert["risk_score"])

    ti_score = float(threat["threat_score"])

    fusion_score = round(
        IDS_WEIGHT * ids_score
        + TI_WEIGHT * ti_score,
        2
    )

    return {
        "vehicle_id": alert["vehicle_id"],
        "timestamp": float(alert["timestamp"]),
        "source": "THREAT_INTELLIGENCE_FUSION",
        "threat_id": threat["threat_id"],
        "attack_type": attack_type,
        "attack_name": threat["name"],
        "category": threat["category"],
        "target": threat["target"],
        "ids_score": ids_score,
        "ti_score": ti_score,
        "fusion_score": fusion_score,
        "severity": classify_severity(fusion_score),
        "affected_systems": threat["affected_systems"],
        "potential_impact": threat["potential_impact"],
        "recommendations": threat["recommendations"],
        "status": "DETECTED"
    }


# ==========================================
# 4. REGROUPEMENT DES ALERTES
# ==========================================

def correlate_alerts(alerts, scenario):

    incidents = []

    groups = {}

    for alert in alerts:

        key = (
            alert["vehicle_id"],
            alert["attack_type"]
        )

        groups.setdefault(key, []).append(alert)

    for key, group in groups.items():

        group.sort(key=lambda x: x["timestamp"])

        current = None

        for alert in group:

            timestamp = alert["timestamp"]

            if (
                current is None
                or timestamp - current["end_time"]
                > MAX_ALERT_GAP
            ):

                if current is not None:
                    incidents.append(current)

                current = {
                    "vehicle_id": alert["vehicle_id"],
                    "threat_id": alert["threat_id"],
                    "attack_type": alert["attack_type"],
                    "attack_name": alert["attack_name"],
                    "category": alert["category"],
                    "target": alert["target"],
                    "start_time": timestamp,
                    "end_time": timestamp,
                    "duration_seconds": 0.0,
                    "alert_count": 1,
                    "max_fusion_score": alert["fusion_score"],
                    "severity": alert["severity"],
                    "affected_systems": alert["affected_systems"],
                    "potential_impact": alert["potential_impact"],
                    "recommendations": alert["recommendations"],
                    "status": "OPEN"
                }

            else:

                current["end_time"] = timestamp

                current["alert_count"] += 1

                current["duration_seconds"] = round(
                    timestamp - current["start_time"],
                    2
                )

                current["max_fusion_score"] = max(
                    current["max_fusion_score"],
                    alert["fusion_score"]
                )

                current["severity"] = classify_severity(
                    current["max_fusion_score"]
                )

        if current is not None:
            incidents.append(current)

    incidents.sort(key=lambda x: x["start_time"])

    for i, incident in enumerate(incidents, start=1):

        incident["incident_id"] = (
            f"INC-{scenario}-{i:04d}"
        )

    return incidents


# ==========================================
# 5. TRAITEMENT D'UN FICHIER IDS
# ==========================================

def process_file(filepath, threats):

    print("\n" + "=" * 50)
    print("Analyse :", filepath.name)
    print("=" * 50)

    with open(filepath, "r", encoding="utf-8") as f:
        alerts = json.load(f)

    fused_alerts = []

    unknown_alerts = []

    for alert in alerts:

        enriched = fuse_alert(alert, threats)

        if enriched is not None:
            fused_alerts.append(enriched)
        else:
            unknown_alerts.append(alert)

    scenario = filepath.stem.replace(
        "alerts_", ""
    )

    incidents = correlate_alerts(
        fused_alerts,
        scenario
    )

    # Export des alertes enrichies

    with open(
        OUTPUT / f"fused_{scenario}.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(fused_alerts, f, indent=4)

    # Export des incidents correles

    with open(
        OUTPUT / f"incidents_{scenario}.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(incidents, f, indent=4)

    # Conservation des alertes non reconnues

    with open(
        OUTPUT / f"unknown_{scenario}.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(unknown_alerts, f, indent=4)

    print("Alertes IDS :", len(alerts))
    print("Alertes enrichies :", len(fused_alerts))
    print("Alertes inconnues :", len(unknown_alerts))
    print("Incidents correles :", len(incidents))

    for incident in incidents:

        print("\nIncident :", incident["incident_id"])

        print("Menace :", incident["attack_name"])

        print("Severite :", incident["severity"])

        print("Score :", incident["max_fusion_score"])

        print("Alertes :", incident["alert_count"])

        print(
            "Duree :",
            incident["duration_seconds"],
            "secondes"
        )

    return {
        "scenario": scenario,
        "ids_alerts": len(alerts),
        "fused_alerts": len(fused_alerts),
        "unknown_alerts": len(unknown_alerts),
        "incidents": len(incidents)
    }


# ==========================================
# 6. PROGRAMME PRINCIPAL
# ==========================================

if __name__ == "__main__":

    print("=" * 55)
    print("AUTOMOTIVE THREAT INTELLIGENCE FUSION")
    print("RULE-BASED FUSION ENGINE")
    print("=" * 55)

    threats = load_threat_intelligence()

    results = []

    files = sorted(
        ALERTS.glob("alerts_*.json")
    )

    if not files:
        raise FileNotFoundError(
            "Aucune alerte IDS trouvee"
        )

    for filepath in files:

        results.append(
            process_file(filepath, threats)
        )

    summary = pd.DataFrame(results)

    summary.to_csv(
        OUTPUT / "fusion_summary.csv",
        index=False
    )

    print("\n--- RESUME GLOBAL ---")

    print(summary.to_string(index=False))

    print("\n[OK] Threat Intelligence Fusion terminee")