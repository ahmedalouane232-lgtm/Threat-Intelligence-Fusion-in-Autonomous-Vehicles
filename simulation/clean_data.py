import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

df = pd.read_csv(BASE / "datasets/normal.csv")

print("Mesures initiales :", len(df))

# Suppression des valeurs invalides
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna()
df = df.drop_duplicates(subset="frame")
df = df.sort_values("timestamp")

# Suppression des 3 premieres secondes
start = df["timestamp"].min()

df = df[df["timestamp"] >= start + 3].copy()

# Normalisation du temps
df["timestamp"] -= df["timestamp"].min()

# Verification des accelerations extremes
anomalies = df[
    (df["accel_x"].abs() > 30) |
    (df["accel_y"].abs() > 30) |
    (df["accel_z"].abs() > 30)
]

print("Mesures extremes restantes :", len(anomalies))

# Sauvegarde
df.to_csv(
    BASE / "datasets/normal_clean.csv",
    index=False
)

print("Mesures restantes :", len(df))

print("\nStatistiques apres nettoyage :")

print(df[
    ["accel_x", "accel_y", "accel_z", "speed_kmh"]
].describe())

print("\n[OK] Dataset sauvegarde")