"""Projenin tüm sabitleri tek yerde."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "uniwear.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

# --- Veri seti sütunları (Uniwear README'sine göre) ---
# Gerçek uniwear.csv'de sadece bu 3 sensör sütunu var (README 6 sütun yazsa da).
SENSOR_COLS = ["force_z", "vibration_x", "vibration_y"]
TARGET_RAW = "tool_wear"      # veri setinde mm cinsinden
TARGET = "tool_wear_um"       # bizim hedefimiz, µm cinsinden
TIME_COL = "timestamp"        # kesmeye başladıktan sonraki saniye
MATERIAL_COL = "dataset_tag"  # nuaa veya phm2010
EXPERIMENT_COL = "experiment_tag"
GROUP = "group"               # dataset_tag + experiment_tag (takım kimliği)
MATERIAL_FEATURE = "material_phm2010"  # 0 = titanyum (nuaa), 1 = paslanmaz çelik (phm2010)

MATERIAL_LABELS = {
    "nuaa": "Titanyum (TC4)",
    "phm2010": "Paslanmaz çelik (HRC52)",
}

# --- Pencere özellikleri: son N ölçümün özeti (tek satır çok gürültülü olduğu için) ---
WINDOW = 100  # ~2 Hz'de yaklaşık 50 sn
STATS = ["mean", "std", "rms", "absmax"]
STAT_LABELS = {"mean": "ortalama", "std": "std. sapma", "rms": "RMS", "absmax": "maks. mutlak"}
WINDOW_COLS = [f"{c}_{st}" for c in SENSOR_COLS for st in STATS]

# --- Özellik kümeleri ---
FEATURE_SETS = {
    "sensor": SENSOR_COLS + [MATERIAL_FEATURE],                          # tek ölçüm (taban çizgi)
    "window": WINDOW_COLS + [MATERIAL_FEATURE],                          # ana model
    "window_time": WINDOW_COLS + [MATERIAL_FEATURE, TIME_COL],           # + kesme süresi
}
MAIN_SET = "window"
FEATURE_SET_NAMES = {
    "sensor": "Tek ölçüm (taban çizgi)",
    "window": "Pencere özetleri + malzeme",
    "window_time": "Pencere özetleri + malzeme + süre",
}


def feature_label(name: str) -> str:
    if name == MATERIAL_FEATURE:
        return "Malzeme (çelik=1)"
    if name == TIME_COL:
        return "Kesme süresi"
    for c in SENSOR_COLS:
        if name == c:
            return SENSOR_LABELS[c]
        for st in STATS:
            if name == f"{c}_{st}":
                return f"{SENSOR_LABELS[c]} {STAT_LABELS[st]}"
    return name


MODEL_NAMES = {
    "rf": "Random Forest",
    "gb": "Gradient Boosting",
}

SENSOR_LABELS = {
    "force_z": "Kuvvet Z",
    "vibration_x": "Titreşim X",
    "vibration_y": "Titreşim Y",
}

RANDOM_STATE = 42
