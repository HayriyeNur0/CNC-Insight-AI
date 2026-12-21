"""Eğitilmiş modelleri yükleme ve tahmin yardımcıları (Streamlit'ten bağımsız)."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from . import config as C
from .data import add_material_feature

STATUS = {
    "good": dict(label="Sağlam", color="#2E7D4F", bg="#EAF4EE",
                 msg="Takım kullanıma devam edebilir."),
    "watch": dict(label="İzle", color="#9A6700", bg="#FBF3DF",
                  msg="Aşınma artıyor. Kontrol sıklığını artırın ve değişimi planlayın."),
    "replace": dict(label="Değiştir", color="#B3261E", bg="#FBE9E7",
                    msg="Aşınma sınıra ulaştı. Takımı değiştirin."),
}


def wear_status(wear_um: float, watch_um: float, replace_um: float) -> str:
    if wear_um >= replace_um:
        return "replace"
    if wear_um >= watch_um:
        return "watch"
    return "good"


def load_artifacts(models_dir: Path = C.MODELS_DIR):
    """(meta, modeller, demo serisi) döndürür; eğitim yapılmadıysa None."""
    meta_path = models_dir / "metadata.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    models = {}
    for fs in C.FEATURE_SETS:
        for key in C.MODEL_NAMES:
            p = models_dir / f"{fs}__{key}.joblib"
            if p.exists():
                models[(fs, key)] = joblib.load(p)
    sample_path = models_dir / "demo_series.csv"
    samples = pd.read_csv(sample_path) if sample_path.exists() else pd.DataFrame()
    return meta, models, samples


def build_X(df: pd.DataFrame, feature_set: str, default_material: str = "nuaa") -> pd.DataFrame:
    """Ham sütunlardan modelin beklediği özellik tablosunu üretir."""
    df = add_material_feature(df, default=default_material)
    feats = C.FEATURE_SETS[feature_set]
    missing = [c for c in feats if c not in df.columns]
    if missing:
        raise ValueError("Eksik sütun(lar): " + ", ".join(missing))
    return df[feats].astype(float)


def predict_wear(model, X: pd.DataFrame):
    """Negatif tahminleri 0'a çeker (aşınma negatif olamaz)."""
    return model.predict(X).clip(min=0)
