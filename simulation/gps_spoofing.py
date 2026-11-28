import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

df = pd.read_csv(BASE / "datasets/normal_clean.csv")

EARTH_RADIUS = 6371000

ATTACK_START = 30
ATTACK_END = 90


def generate_scenario(scenario):

    data = df.copy()

    # Conservation des donnees originales
    data["gps_lat_original"] = data["gps_lat"]
    data["gps_lon_original"] = data["gps_lon"]

    data["attack_label"] = 0
    data["attack_type"] = "normal"

    # Fenetre de simulation
    mask = (
        (data["timestamp"] >= ATTACK_START) &
        (data["timestamp"] < ATTACK_END)
    )

    if not mask.any():
        raise ValueError("Fenetre de simulation vide")

    elapsed = data.loc[mask, "timestamp"] - ATTACK_START

    # Scenario 1 : deplacement brutal
    if scenario == "sudden":

        offset = 50

        data.loc[mask, "gps_lat"] += np.degrees(
            offset / EARTH_RADIUS
        )

    # Scenario 2 : derive progressive
    elif scenario == "gradual":

        offset = elapsed * 1.0

        data.loc[mask, "gps_lat"] += np.degrees(
            offset / EARTH_RADIUS
        )

    # Scenario 3 : position figee
    elif scenario == "freeze":

        first = data.loc[mask].iloc[0]

        data.loc[mask, "gps_lat"] = first["gps_lat"]
        data.loc[mask, "gps_lon"] = first["gps_lon"]

    # Etiquetage pour evaluation
    data.loc[mask, "attack_label"] = 1
    data.loc[mask, "attack_type"] = scenario

    # Sauvegarde
    output = BASE / "datasets" / f"spoofing_{scenario}.csv"

    data.to_csv(output, index=False)

    print(f"\n[OK] Scenario : {scenario}")

    print(
        "Mesures normales :",
        (data["attack_label"] == 0).sum()
    )

    print(
        "Mesures attaque :",
        (data["attack_label"] == 1).sum()
    )

    print("Fichier :", output)


for scenario in ["sudden", "gradual", "freeze"]:
    generate_scenario(scenario)

print("\n[OK] Simulation terminee")