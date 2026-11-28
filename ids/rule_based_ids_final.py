import pandas as pd
import numpy as np
from pathlib import Path
import json

# ==========================================
# CONFIGURATION
# ==========================================

BASE = Path(__file__).resolve().parent.parent

DATASETS = BASE / "datasets"
OUTPUT = BASE / "alerts_final"

OUTPUT.mkdir(exist_ok=True)

EARTH_RADIUS = 6371000

VEHICLE_ID = "CARLA_001"

JUMP_THRESHOLD = 10.0
FREEZE_THRESHOLD = 0.05
FREEZE_DURATION = 2.0
MIN_SPEED = 2.0

WINDOW_SECONDS = 10.0
MIN_DRIFT_THRESHOLD = 3.0
RECOVERY_DURATION = 2.0
IMU_THRESHOLD = 5.0


# ==========================================
# 1. PREPARATION DES CAPTEURS
# ==========================================

def prepare_data(df):

    df = df.sort_values(
        "timestamp"
    ).reset_index(drop=True).copy()

    df["dt"] = df["timestamp"].diff().fillna(0)

    df["vehicle_speed"] = df["speed_kmh"] / 3.6

    lat = np.radians(df["gps_lat"])
    lon = np.radians(df["gps_lon"])

    lat0 = lat.iloc[0]
    lon0 = lon.iloc[0]

    df["gps_east"] = (
        EARTH_RADIUS
        * (lon - lon0)
        * np.cos(lat0)
    )

    df["gps_north"] = (
        EARTH_RADIUS * (lat - lat0)
    )

    df["gps_dx"] = (
        df["gps_east"].diff().fillna(0)
    )

    df["gps_dy"] = (
        df["gps_north"].diff().fillna(0)
    )

    df["gps_distance"] = np.sqrt(
        df["gps_dx"]**2
        + df["gps_dy"]**2
    )

    df["gps_speed"] = (
        df["gps_distance"]
        / df["dt"].replace(0, np.nan)
    ).fillna(0)

    df["expected_distance"] = (
        (
            df["vehicle_speed"]
            + df["vehicle_speed"].shift(1)
        ) / 2 * df["dt"]
    ).fillna(0)

    return df


# ==========================================
# 2. CALIBRATION DU COMPASS
# ==========================================

def calibrate():

    print("\n[INFO] Calibration des capteurs")

    normal = pd.read_csv(
        DATASETS / "normal_clean.csv"
    )

    normal = prepare_data(normal)

    raw_heading = normal["compass"].to_numpy()

    degrees = (
        np.max(np.abs(raw_heading))
        > 2 * np.pi + 0.1
    )

    heading = (
        np.radians(raw_heading)
        if degrees else raw_heading
    )

    gps_heading = np.arctan2(
        normal["gps_dx"],
        normal["gps_dy"]
    ).to_numpy()

    moving = (
        (normal["vehicle_speed"] > MIN_SPEED)
        & (normal["gps_distance"] > 0.1)
        & (normal["dt"] > 0)
    ).to_numpy()

    if moving.sum() < 20:
        raise ValueError(
            "Pas assez de mesures en mouvement"
        )

    best_error = float("inf")
    best_sign = 1
    best_offset = 0.0

    # Recherche de la convention d'orientation

    for sign in [1, -1]:

        difference = (
            gps_heading[moving]
            - sign * heading[moving]
        )

        offset = np.arctan2(
            np.mean(np.sin(difference)),
            np.mean(np.cos(difference))
        )

        error = np.angle(
            np.exp(
                1j * (difference - offset)
            )
        )

        mean_error = np.mean(
            np.abs(error)
        )

        if mean_error < best_error:

            best_error = mean_error
            best_sign = sign
            best_offset = offset

    calibration = {
        "degrees": bool(degrees),
        "sign": best_sign,
        "offset": float(best_offset)
    }

    normal = calculate_residuals(
        normal, calibration
    )

    # Seuil base sur le comportement normal

    drift_threshold = max(
        MIN_DRIFT_THRESHOLD,
        float(
            normal["drift_error"].quantile(0.995)
        ) * 1.2
    )

    calibration["drift_threshold"] = drift_threshold

    print(
        "Compass en degres :", degrees
    )

    print(
        "Orientation :", best_sign
    )

    print(
        "Correction angulaire :",
        round(np.degrees(best_offset), 2)
    )

    print(
        "Erreur angulaire moyenne :",
        round(np.degrees(best_error), 2)
    )

    print(
        "Seuil Drift :",
        round(drift_threshold, 2),
        "m"
    )

    with open(
        OUTPUT / "calibration.json", "w"
    ) as f:

        json.dump(calibration, f, indent=4)

    return calibration


# ==========================================
# 3. ANALYSE DE COHERENCE
# ==========================================

def calculate_residuals(df, calibration):

    heading = df["compass"].to_numpy()

    if calibration["degrees"]:
        heading = np.radians(heading)

    heading = (
        calibration["sign"] * heading
        + calibration["offset"]
    )

    df["expected_dx"] = (
        df["expected_distance"]
        * np.sin(heading)
    )

    df["expected_dy"] = (
        df["expected_distance"]
        * np.cos(heading)
    )

    df["residual_x"] = (
        df["gps_dx"] - df["expected_dx"]
    )

    df["residual_y"] = (
        df["gps_dy"] - df["expected_dy"]
    )

    df["step_error"] = np.sqrt(
        df["residual_x"]**2
        + df["residual_y"]**2
    )

    sample_interval = df.loc[
        df["dt"] > 0, "dt"
    ].median()

    if pd.isna(sample_interval):
        raise ValueError("Timestamp invalide")

    window = max(
        1,
        round(WINDOW_SECONDS / sample_interval)
    )

    # Analyse sur une fenetre glissante

    residual_x = (
        df["residual_x"]
        .rolling(window, min_periods=window)
        .sum()
        .fillna(0)
    )

    residual_y = (
        df["residual_y"]
        .rolling(window, min_periods=window)
        .sum()
        .fillna(0)
    )

    df["drift_error"] = np.sqrt(
        residual_x**2 + residual_y**2
    )

    # Indicateur de coherence IMU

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

    return df


# ==========================================
# 4. MOTEUR DE DETECTION
# ==========================================

def detect(df, calibration):

    df = prepare_data(df)

    df = calculate_residuals(
        df, calibration
    )

    drift_threshold = calibration[
        "drift_threshold"
    ]

    df["R01_jump"] = 0
    df["R02_drift"] = 0
    df["R03_freeze"] = 0
    df["jump_event"] = 0

    jump_active = False
    jump_vector = None

    freeze_time = 0.0
    freeze_active = False
    recovery_time = 0.0

    for i in range(1, len(df)):

        dt = df.loc[i, "dt"]

        if dt <= 0:
            continue

        # ----------------------------------
        # R01 : GPS JUMP
        # ----------------------------------

        residual = np.array([
            df.loc[i, "residual_x"],
            df.loc[i, "residual_y"]
        ])

        jump_size = np.linalg.norm(residual)

        if jump_size > JUMP_THRESHOLD:

            df.loc[i, "jump_event"] = 1

            if not jump_active:

                jump_active = True
                jump_vector = residual.copy()

            else:

                # Recherche d'un saut inverse

                remaining = np.linalg.norm(
                    jump_vector + residual
                )

                tolerance = max(
                    5.0,
                    0.25 * np.linalg.norm(
                        jump_vector
                    )
                )

                if remaining < tolerance:

                    jump_active = False
                    jump_vector = None

                else:

                    jump_vector += residual

        df.loc[i, "R01_jump"] = int(
            jump_active
        )

        # ----------------------------------
        # R02 : GPS DRIFT
        # ----------------------------------

        if (
            df.loc[i, "drift_error"]
            > drift_threshold
            and not jump_active
        ):

            df.loc[i, "R02_drift"] = 1

        # ----------------------------------
        # R03 : GPS FREEZE
        # ----------------------------------

        stationary_gps = (
            df.loc[i, "gps_distance"]
            < FREEZE_THRESHOLD
        )

        moving_vehicle = (
            df.loc[i, "vehicle_speed"]
            > MIN_SPEED
        )

        if stationary_gps and moving_vehicle:

            freeze_time += dt
            recovery_time = 0.0

            if freeze_time >= FREEZE_DURATION:
                freeze_active = True

        elif not stationary_gps:

            freeze_time = 0.0
            recovery_time += dt

            if recovery_time >= RECOVERY_DURATION:
                freeze_active = False

        elif not freeze_active:

            freeze_time = 0.0

        df.loc[i, "R03_freeze"] = int(
            freeze_active
        )

    # ======================================
    # 5. SCORE DE SUSPICION
    # ======================================

    df["risk_score"] = (
        df["R01_jump"] * 80
        + df["R02_drift"] * 60
        + df["R03_freeze"] * 85
    )

    df["risk_score"] = np.maximum(
        df["risk_score"],
        df["jump_event"] * 80
    )

    df["risk_score"] = (
        df["risk_score"].clip(0, 100)
    )

    df["ids_detected"] = (
        df["risk_score"] >= 60
    ).astype(int)

    df["severity"] = np.select(
        [
            df["risk_score"] >= 95,
            df["risk_score"] >= 75,
            df["risk_score"] >= 60
        ],
        [
            "CRITICAL",
            "HIGH",
            "MEDIUM"
        ],
        default="NORMAL"
    )

    df["detected_type"] = np.select(
        [
            df["R03_freeze"] == 1,
            df["R01_jump"] == 1,
            df["jump_event"] == 1,
            df["R02_drift"] == 1
        ],
        [
            "GPS_FREEZE",
            "GPS_JUMP",
            "GPS_JUMP",
            "GPS_DRIFT"
        ],
        default="NORMAL"
    )

    df["vehicle_id"] = VEHICLE_ID

    df["source"] = "RULE_BASED_IDS_FINAL"

    return df


# ==========================================
# 6. EVALUATION DES PERFORMANCES
# ==========================================

def evaluate(df, filename):

    actual = df["attack_label"]
    predicted = df["ids_detected"]

    TP = int(
        ((actual == 1) & (predicted == 1)).sum()
    )

    TN = int(
        ((actual == 0) & (predicted == 0)).sum()
    )

    FP = int(
        ((actual == 0) & (predicted == 1)).sum()
    )

    FN = int(
        ((actual == 1) & (predicted == 0)).sum()
    )

    accuracy = (TP + TN) / len(df)

    precision = (
        TP / (TP + FP)
        if TP + FP else 0
    )

    recall = (
        TP / (TP + FN)
        if TP + FN else None
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if recall is not None
        and precision + recall > 0
        else None
    )

    fpr = (
        FP / (FP + TN)
        if FP + TN else 0
    )

    delay = None

    attack_rows = df[actual == 1]

    detected_rows = df[
        (actual == 1)
        & (predicted == 1)
    ]

    if (
        not attack_rows.empty
        and not detected_rows.empty
    ):

        delay = float(
            detected_rows["timestamp"].iloc[0]
            - attack_rows["timestamp"].iloc[0]
        )

    result = {
        "dataset": filename,
        "TP": TP,
        "TN": TN,
        "FP": FP,
        "FN": FN,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "false_positive_rate": fpr,
        "detection_delay": delay
    }

    print("\n--- EVALUATION ---")

    print("TP :", TP)
    print("TN :", TN)
    print("FP :", FP)
    print("FN :", FN)

    print(f"Accuracy  : {accuracy:.2%}")
    print(f"Precision : {precision:.2%}")

    if recall is not None:
        print(f"Recall    : {recall:.2%}")

    if f1 is not None:
        print(f"F1 Score  : {f1:.2%}")

    print(f"False Positive Rate : {fpr:.2%}")

    if delay is not None:
        print(f"Detection Delay : {delay:.2f} s")

    return result


# ==========================================
# 7. EXPORT DES ALERTES
# ==========================================

def export_results(df, filename):

    name = Path(filename).stem

    # Resultats complets conserves localement

    df.to_csv(
        OUTPUT / f"ids_{name}.csv",
        index=False
    )

    # Alertes sans coordonnees GPS

    columns = [
        "vehicle_id",
        "timestamp",
        "source",
        "detected_type",
        "R01_jump",
        "R02_drift",
        "R03_freeze",
        "jump_event",
        "imu_inconsistency",
        "risk_score",
        "severity",
        "ids_detected"
    ]

    alerts = df.loc[
        df["ids_detected"] == 1,
        columns
    ]

    alerts.to_csv(
        OUTPUT / f"alerts_{name}.csv",
        index=False
    )

    alerts.to_json(
        OUTPUT / f"alerts_{name}.json",
        orient="records",
        indent=4
    )

    print(
        "[OK] Alertes exportees :",
        len(alerts)
    )


# ==========================================
# 8. PROGRAMME PRINCIPAL
# ==========================================

if __name__ == "__main__":

    print("=" * 55)
    print("AUTOMOTIVE CYBERSECURITY")
    print("RULE-BASED IDS - FINAL VERSION")
    print("=" * 55)

    calibration = calibrate()

    files = [
        "normal_clean.csv",
        "spoofing_sudden.csv",
        "spoofing_gradual.csv",
        "spoofing_freeze.csv"
    ]

    results = []

    for filename in files:

        print("\n" + "=" * 55)
        print("Analyse :", filename)
        print("=" * 55)

        df = pd.read_csv(
            DATASETS / filename
        )

        df = detect(df, calibration)

        result = evaluate(df, filename)

        results.append(result)

        export_results(df, filename)

    summary = pd.DataFrame(results)

    summary.to_csv(
        OUTPUT / "evaluation_summary.csv",
        index=False
    )

    print("\n--- RESUME FINAL ---")

    print(summary.to_string(index=False))

    print("\n[OK] IDS FINAL - Analyse terminee")