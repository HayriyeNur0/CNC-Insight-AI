"""Veriyi okuma, doğrulama ve hazırlama."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

REQUIRED_COLS = C.SENSOR_COLS + [
    C.TARGET_RAW, C.TIME_COL, C.MATERIAL_COL, C.EXPERIMENT_COL,
]


class DataError(Exception):
    """Kullanıcıya gösterilecek anlaşılır veri hatası."""


def load_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise DataError(
            f"Veri dosyası bulunamadı: {path}\n"
            "uniwear.csv dosyasını projedeki 'data' klasörüne koyun "
            "veya --data ile yolunu verin."
        )
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def add_material_feature(df: pd.DataFrame, default: str = "nuaa") -> pd.DataFrame:
    """dataset_tag'den 0/1 malzeme özelliği üretir (tag yoksa default kullanılır)."""
    df = df.copy()
    if C.MATERIAL_COL in df.columns:
        tag = df[C.MATERIAL_COL].astype(str).str.strip().str.lower()
    else:
        tag = pd.Series(default, index=df.index)
    df[C.MATERIAL_FEATURE] = (tag == "phm2010").astype(int)
    return df


def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Doğrular, temizler, aşınmayı µm'ye çevirir ve takım kimliği (group) ekler."""
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise DataError(
            "CSV'de beklenen sütunlar yok: " + ", ".join(missing)
            + "\nMevcut sütunlar: " + ", ".join(map(str, df.columns))
        )

    df = df.copy()
    numeric = C.SENSOR_COLS + [C.TARGET_RAW, C.TIME_COL]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    n_before = len(df)
    df = df.dropna(subset=numeric + [C.MATERIAL_COL, C.EXPERIMENT_COL])
    n_dropped = n_before - len(df)
    if df.empty:
        raise DataError("Temizlikten sonra hiç satır kalmadı. CSV içeriğini kontrol edin.")

    # Birim: veri setinde aşınma mm. Değerler çok büyükse zaten µm kabul edilir.
    wear_max = float(df[C.TARGET_RAW].max())
    if wear_max <= 5:
        factor, source_unit = 1000.0, "mm"
    else:
        factor, source_unit = 1.0, "µm"
    df[C.TARGET] = df[C.TARGET_RAW] * factor

    df[C.MATERIAL_COL] = df[C.MATERIAL_COL].astype(str).str.strip().str.lower()
    df[C.GROUP] = df[C.MATERIAL_COL] + "_" + df[C.EXPERIMENT_COL].astype(str).str.strip()
    df = add_material_feature(df)
    df = df.sort_values([C.GROUP, C.TIME_COL]).reset_index(drop=True)

    info = {
        "rows_before": int(n_before),
        "rows_dropped": int(n_dropped),
        "rows": int(len(df)),
        "source_wear_unit": source_unit,
        "experiments": int(df[C.GROUP].nunique()),
    }
    return df, info


def add_window_features(df: pd.DataFrame, window: int = C.WINDOW,
                        group_col: str | None = C.GROUP) -> pd.DataFrame:
    """Her satır için 'son `window` ölçümün' ortalama, std, RMS ve maks. mutlak değerini ekler.

    Pencere sadece GEÇMİŞE bakar (gelecek ölçümü kullanmaz) ve her takım kendi içinde hesaplanır.
    İlk `window-1` satırda pencere dolmadığı için değerler NaN olur.
    group_col=None ise tüm tablo tek bir zaman serisi sayılır.
    """
    df = df.copy()
    if group_col and group_col in df.columns:
        parts_src = [g for _, g in df.groupby(group_col, sort=False)]
    else:
        parts_src = [df]
    parts = []
    for g in parts_src:
        if C.TIME_COL in g.columns:
            g = g.sort_values(C.TIME_COL)
        f = {}
        for c in C.SENSOR_COLS:
            x = g[c].astype(float)
            f[f"{c}_mean"] = x.rolling(window, min_periods=window).mean()
            f[f"{c}_std"] = x.rolling(window, min_periods=window).std()
            f[f"{c}_rms"] = np.sqrt((x ** 2).rolling(window, min_periods=window).mean())
            f[f"{c}_absmax"] = x.abs().rolling(window, min_periods=window).max()
        parts.append(pd.DataFrame(f, index=g.index))
    return df.join(pd.concat(parts))
