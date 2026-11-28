import pandas as pd
import numpy as np
from pathlib import Path

# Chemins du projet
BASE = Path(__file__).resolve().parent.parent
DATASETS = BASE / "datasets"
ALERTS = BASE / "alerts"

ALERTS.mkdir(exist_ok=True)

# Constantes et seuils de detection
EARTH_RADIUS = 6371000

JUMP_THRESHOLD = 10.0       # metres
DRIFT_THRESHOLD = 5.0      # metres
DRIFT_WINDOW = 5.0          # secondes
FREEZE_THRESHOLD = 0.05     # metres
FREEZE_DURATION = 2.0       # secondes
MIN_SPEED = 2.0             # m/s


# Calcul de distance GPS : formule de Haversine
def haversine(lat1, lon1, lat2, lon2):

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2)**2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2)**2
    )

    a = np.clip(a, 0, 1)

    return 2 * EARTH_RADIUS * np.arcsin(np.sqrt(a))


# Recuperation de la vitesse en m/s
def get_speed(df):

    if "speed_mps" in df.columns:
        return df["speed_mps"]

    if "speed_ms" in df.columns:
        return df["speed_ms"]

    if "speed_m_s" in df.columns:
        return df["speed_m_s"]

    if "speed_kmh" in df.columns:
        return df["speed_kmh"] / 3.6

    if "speed_kph" in df.columns:
        return df["speed_kph"] / 3.6

    if all(c in df.columns for c in ["vx", "vy", "vz"]):
        return np.sqrt(
            df["vx"]**2
            + df["vy"]**2
            + df["vz"]**2
        )

    raise ValueError(
        f"Colonne vitesse non reconnue : {df.columns.tolist()}"
    )


# Analyse d'un dataset
def detect_attacks(filename):

    print("\n" + "=" * 50)
    print("Analyse :", filename)
    print("=" * 50)

    df = pd.read_csv(DATASETS / filename)

    df = df.sort_values("timestamp").reset_index(drop=True)

    # Intervalle entre deux mesures
    df["dt"] = df["timestamp"].diff().fillna(0)

    # Vitesse du vehicule
    df["vehicle_speed"] = get_speed(df)

    # Distance calculee depuis le GPS
    df["gps_distance"] = haversine(
        df["gps_lat"].shift(1),
        df["gps_lon"].shift(1),
        df["gps_lat"],
        df["gps_lon"]
    ).fillna(0)

    # Vitesse estimee par le GPS
    df["gps_speed"] = (
        df["gps_distance"]
        / df["dt"].replace(0, np.nan)
    ).fillna(0)

    # Distance attendue selon la vitesse du vehicule
    df["expected_distance"] = (
        df["vehicle_speed"] * df["dt"]
    )

    # Initialisation des alertes
    df["R01_jump"] = 0
    df["R02_drift"] = 0
    df["R03_freeze"] = 0

    # =========================================
    # REGLE R01 : GPS JUMP
    # =========================================

    jump_error = (
        df["gps_distance"]
        - df["expected_distance"]
    )

    df.loc[
        (jump_error > JUMP_THRESHOLD)
        & (df["dt"] > 0),
        "R01_jump"
    ] = 1

    # =========================================
    # REGLE R02 : GPS DRIFT
    # =========================================

    df["distance_error"] = (
        df["gps_distance"]
        - df["expected_distance"]
    )

    # Ignorer les sauts brutaux dans cette regle
    drift_error = df["distance_error"].where(
        df["R01_jump"] == 0, 0
    )

    sample_interval = df.loc[
        df["dt"] > 0, "dt"
    ].median()

    if pd.isna(sample_interval):
        raise ValueError("Timestamp invalide")

    window = max(
        1, round(DRIFT_WINDOW / sample_interval)
    )

    df["drift_error"] = (
        drift_error
        .rolling(window, min_periods=window)
        .sum()
        .abs()
        .fillna(0)
    )

    df.loc[
        df["drift_error"] >= DRIFT_THRESHOLD,
        "R02_drift"
    ] = 1

    # =========================================
    # REGLE R03 : GPS FREEZE
    # =========================================

    freeze_time = 0.0

    for i in range(len(df)):

        if (
            df.loc[i, "gps_distance"] < FREEZE_THRESHOLD
            and df.loc[i, "vehicle_speed"] > MIN_SPEED
            and df.loc[i, "dt"] > 0
        ):
            freeze_time += df.loc[i, "dt"]

        else:
            freeze_time = 0.0

        if freeze_time >= FREEZE_DURATION:
            df.loc[i, "R03_freeze"] = 1

    # =========================================
    # DECISION FINALE
    # =========================================

    df["ids_detected"] = (
        (df["R01_jump"] == 1)
        | (df["R02_drift"] == 1)
        | (df["R03_freeze"] == 1)
    ).astype(int)

    df["severity"] = "NORMAL"

    df.loc[
        df["R02_drift"] == 1,
        "severity"
    ] = "MEDIUM"

    df.loc[
        (df["R01_jump"] == 1)
        | (df["R03_freeze"] == 1),
        "severity"
    ] = "HIGH"

    df["vehicle_id"] = "CARLA_001"
    df["source"] = "Rule_Based_IDS"

    # Affichage des resultats
    print("Total mesures :", len(df))

    print("GPS Jump :", df["R01_jump"].sum())
    print("GPS Drift :", df["R02_drift"].sum())
    print("GPS Freeze :", df["R03_freeze"].sum())

    print("Total alertes :", df["ids_detected"].sum())

    # =========================================
    # EVALUATION DE L'IDS
    # =========================================

    if "attack_label" in df.columns:
        actual = df["attack_label"]
    else:
        actual = pd.Series(0, index=df.index)

    predicted = df["ids_detected"]

    TP = ((actual == 1) & (predicted == 1)).sum()
    TN = ((actual == 0) & (predicted == 0)).sum()
    FP = ((actual == 0) & (predicted == 1)).sum()
    FN = ((actual == 1) & (predicted == 0)).sum()

    accuracy = (TP + TN) / len(df)

    precision = TP / (TP + FP) if TP + FP else 0
    recall = TP / (TP + FN) if TP + FN else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print("\n--- Evaluation ---")

    print("True Positive  :", TP)
    print("True Negative  :", TN)
    print("False Positive :", FP)
    print("False Negative :", FN)

    print(f"Accuracy  : {accuracy:.2%}")
    print(f"Precision : {precision:.2%}")
    print(f"Recall    : {recall:.2%}")
    print(f"F1 Score  : {f1:.2%}")

    # =========================================
    # SAUVEGARDE DES RESULTATS
    # =========================================

    name = Path(filename).stem

    output = ALERTS / f"ids_{name}.csv"

    df.to_csv(output, index=False)

    # Export uniquement des alertes detectees
    alert_columns = [
        "vehicle_id",
        "timestamp",
        "source",
        "R01_jump",
        "R02_drift",
        "R03_freeze",
        "gps_speed",
        "vehicle_speed",
        "severity",
        "ids_detected"
    ]

    detected_alerts = df.loc[
        df["ids_detected"] == 1,
        alert_columns
    ]

    detected_alerts.to_csv(
        ALERTS / f"alerts_{name}.csv",
        index=False
    )

    print("\n[OK] Resultats :", output)


# =============================================
# PROGRAMME PRINCIPAL
# =============================================

if __name__ == "__main__":

    files = [
        "normal_clean.csv",
        "spoofing_sudden.csv",
        "spoofing_gradual.csv",
        "spoofing_freeze.csv"
    ]

    for filename in files:
        detect_attacks(filename)

    print("\n[OK] Analyse IDS terminee")