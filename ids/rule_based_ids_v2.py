import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATASETS = BASE / "datasets"
ALERTS = BASE / "alerts_v2"

ALERTS.mkdir(exist_ok=True)

EARTH_RADIUS = 6371000

# Seuils experimentaux
JUMP_THRESHOLD = 10.0
POSITION_THRESHOLD = 8.0
RECOVERY_THRESHOLD = 4.0

FREEZE_THRESHOLD = 0.05
FREEZE_DURATION = 2.0
MIN_SPEED = 2.0

IMU_THRESHOLD = 5.0
RECOVERY_DURATION = 2.0


def detect_attacks(filename):

    print("\n" + "=" * 50)
    print("IDS V2 :", filename)
    print("=" * 50)

    df = pd.read_csv(DATASETS / filename)

    df = df.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    # =====================================
    # 1. PREPARATION DES DONNEES
    # =====================================

    df["dt"] = df["timestamp"].diff().fillna(0)

    df["vehicle_speed"] = df["speed_kmh"] / 3.6

    # CARLA compass : radians
    # Nord = 0, Est = pi/2

    heading = df["compass"].to_numpy()

    # Conversion GPS vers coordonnees locales

    lat0 = np.radians(df["gps_lat"].iloc[0])
    lon0 = np.radians(df["gps_lon"].iloc[0])

    lat = np.radians(df["gps_lat"])
    lon = np.radians(df["gps_lon"])

    df["gps_east"] = (
        EARTH_RADIUS
        * (lon - lon0)
        * np.cos(lat0)
    )

    df["gps_north"] = (
        EARTH_RADIUS * (lat - lat0)
    )

    # =====================================
    # 2. DEAD RECKONING
    # =====================================

    speed = df["vehicle_speed"].to_numpy()
    dt = df["dt"].to_numpy()

    gps_east = df["gps_east"].to_numpy()
    gps_north = df["gps_north"].to_numpy()

    estimated_east = np.zeros(len(df))
    estimated_north = np.zeros(len(df))

    for i in range(1, len(df)):

        mean_speed = (
            speed[i - 1] + speed[i]
        ) / 2

        estimated_east[i] = (
            estimated_east[i - 1]
            + mean_speed
            * np.sin(heading[i])
            * dt[i]
        )

        estimated_north[i] = (
            estimated_north[i - 1]
            + mean_speed
            * np.cos(heading[i])
            * dt[i]
        )

    df["estimated_east"] = estimated_east
    df["estimated_north"] = estimated_north

    # Erreur de position GPS

    df["position_error"] = np.sqrt(
        (gps_east - estimated_east)**2
        + (gps_north - estimated_north)**2
    )

    # =====================================
    # 3. DISTANCE ET VITESSE GPS
    # =====================================

    df["gps_distance"] = np.sqrt(
        df["gps_east"].diff().fillna(0)**2
        + df["gps_north"].diff().fillna(0)**2
    )

    df["gps_speed"] = (
        df["gps_distance"]
        / df["dt"].replace(0, np.nan)
    ).fillna(0)

    df["expected_distance"] = (
        df["vehicle_speed"] * df["dt"]
    )

    # =====================================
    # 4. COHERENCE IMU
    # =====================================

    df["speed_acceleration"] = (
        df["vehicle_speed"].diff()
        / df["dt"].replace(0, np.nan)
    ).fillna(0)

    df["imu_error"] = (
        df["accel_x"]
        - df["speed_acceleration"]
    ).abs()

    df["imu_inconsistency"] = (
        df["imu_error"] > IMU_THRESHOLD
    ).astype(int)

    # =====================================
    # 5. INITIALISATION DES REGLES
    # =====================================

    df["R01_jump"] = 0
    df["R02_drift"] = 0
    df["R03_freeze"] = 0

    df["jump_event"] = 0

    # =====================================
    # 6. GPS JUMP AVEC PERSISTANCE
    # =====================================

    jump_active = False
    recovery_time = 0.0

    for i in range(1, len(df)):

        distance_error = (
            df.loc[i, "gps_distance"]
            - df.loc[i, "expected_distance"]
        )

        position_error = df.loc[
            i, "position_error"
        ]

        if distance_error > JUMP_THRESHOLD:

            df.loc[i, "jump_event"] = 1

            if position_error > POSITION_THRESHOLD:
                jump_active = True

        if jump_active:

            if position_error < RECOVERY_THRESHOLD:

                recovery_time += dt[i]

            else:

                recovery_time = 0.0

            if recovery_time >= RECOVERY_DURATION:

                jump_active = False
                recovery_time = 0.0

        df.loc[i, "R01_jump"] = int(jump_active)

    # =====================================
    # 7. GPS DRIFT
    # =====================================

    df.loc[
        (df["position_error"] > POSITION_THRESHOLD)
        & (df["R01_jump"] == 0),
        "R02_drift"
    ] = 1

    # =====================================
    # 8. GPS FREEZE
    # =====================================

    freeze_time = 0.0

    for i in range(1, len(df)):

        if (
            df.loc[i, "gps_distance"]
            < FREEZE_THRESHOLD
            and speed[i] > MIN_SPEED
        ):

            freeze_time += dt[i]

        else:

            freeze_time = 0.0

        if freeze_time >= FREEZE_DURATION:

            df.loc[i, "R03_freeze"] = 1

    # =====================================
    # 9. DECISION FINALE
    # =====================================

    df["ids_detected"] = (
        (df["R01_jump"] == 1)
        | (df["R02_drift"] == 1)
        | (df["R03_freeze"] == 1)
        | (df["jump_event"] == 1)
    ).astype(int)

    df["severity"] = "NORMAL"

    df.loc[
        df["R02_drift"] == 1,
        "severity"
    ] = "MEDIUM"

    df.loc[
        (df["R01_jump"] == 1)
        | (df["R03_freeze"] == 1)
        | (df["jump_event"] == 1),
        "severity"
    ] = "HIGH"

    df["vehicle_id"] = "CARLA_001"
    df["source"] = "Rule_Based_IDS_V2"

    # =====================================
    # 10. EVALUATION
    # =====================================

    actual = df["attack_label"]
    predicted = df["ids_detected"]

    TP = ((actual == 1) & (predicted == 1)).sum()
    TN = ((actual == 0) & (predicted == 0)).sum()
    FP = ((actual == 0) & (predicted == 1)).sum()
    FN = ((actual == 1) & (predicted == 0)).sum()

    accuracy = (TP + TN) / len(df)

    precision = TP / (TP + FP) if TP + FP else 0

    recall = TP / (TP + FN) if TP + FN else 0

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall else 0
    )

    print("Total mesures :", len(df))
    print("GPS Jump :", df["R01_jump"].sum())
    print("GPS Drift :", df["R02_drift"].sum())
    print("GPS Freeze :", df["R03_freeze"].sum())

    print(
        "Erreur position maximale :",
        round(df["position_error"].max(), 2),
        "m"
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

    # Delai de detection

    attacks = df[df["attack_label"] == 1]

    detected = df[
        (df["attack_label"] == 1)
        & (df["ids_detected"] == 1)
    ]

    delay = None

    if not attacks.empty:

        if not detected.empty:

            delay = (
                detected["timestamp"].iloc[0]
                - attacks["timestamp"].iloc[0]
            )

            print(
                f"Delai de detection : {delay:.2f} s"
            )

        else:

            print("Attaque non detectee")

    # =====================================
    # 11. EXPORTATION
    # =====================================

    name = Path(filename).stem

    df.to_csv(
        ALERTS / f"ids_{name}.csv",
        index=False
    )

    alert_columns = [
        "vehicle_id",
        "timestamp",
        "source",
        "R01_jump",
        "R02_drift",
        "R03_freeze",
        "jump_event",
        "position_error",
        "imu_inconsistency",
        "gps_speed",
        "vehicle_speed",
        "severity",
        "ids_detected"
    ]

    df.loc[
        df["ids_detected"] == 1,
        alert_columns
    ].to_csv(
        ALERTS / f"alerts_{name}.csv",
        index=False
    )

    return {
        "dataset": filename,
        "TP": TP,
        "TN": TN,
        "FP": FP,
        "FN": FN,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "detection_delay": delay
    }


# =====================================
# PROGRAMME PRINCIPAL
# =====================================

if __name__ == "__main__":

    files = [
        "normal_clean.csv",
        "spoofing_sudden.csv",
        "spoofing_gradual.csv",
        "spoofing_freeze.csv"
    ]

    results = []

    for filename in files:

        results.append(
            detect_attacks(filename)
        )

    summary = pd.DataFrame(results)

    summary.to_csv(
        ALERTS / "evaluation_summary.csv",
        index=False
    )

    print("\n--- RESUME GLOBAL ---")

    print(summary.to_string(index=False))

    print("\n[OK] Analyse IDS V2 terminee")