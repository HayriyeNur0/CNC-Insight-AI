"""Eğitim betiği:  python -m toolwear.train --data data/uniwear.csv"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from . import config as C
from . import reports
from .data import DataError, add_window_features, load_csv, prepare
from .modeling import cross_validate, make_model, metrics


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(f"JSON'a çevrilemedi: {type(o)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ToolWear AI model eğitimi")
    ap.add_argument("--data", default=str(C.DATA_PATH), help="uniwear.csv yolu")
    ap.add_argument("--window", type=int, default=C.WINDOW,
                    help="Pencere uzunluğu (son kaç ölçümün özeti alınsın)")
    ap.add_argument("--stride", type=int, default=1,
                    help="Pencere özellikleri hesaplandıktan sonra her N. satırı kullan (hızlandırır)")
    ap.add_argument("--material", choices=["all", "nuaa", "phm2010"], default="all",
                    help="Sadece bir malzemeyle eğit: phm2010 = paslanmaz çelik, nuaa = titanyum")
    ap.add_argument("--skip-cv", action="store_true",
                    help="Çapraz doğrulamayı atla, sadece son modelleri eğit")
    args = ap.parse_args(argv)

    try:
        df_full, info = prepare(load_csv(args.data))
    except DataError as e:
        print(f"HATA: {e}")
        return 1

    if args.material != "all":
        df_full = df_full[df_full[C.MATERIAL_COL] == args.material].reset_index(drop=True)
        if df_full.empty:
            print(f"HATA: '{args.material}' malzemesine ait satır bulunamadı.")
            return 1
        print(f"Sadece '{args.material}' malzemesi kullanılıyor ({C.MATERIAL_LABELS[args.material]}).")

    # Pencere özellikleri tam çözünürlükte hesaplanır, sonra seyreltilir
    df = add_window_features(df_full, args.window).dropna(subset=C.WINDOW_COLS)
    df = df.reset_index(drop=True)
    if args.stride > 1:
        df = df.iloc[:: args.stride].reset_index(drop=True)

    print("=" * 60)
    print(f"Ham satır sayısı    : {len(df_full):,}  (temizlikte atılan: {info['rows_dropped']:,})")
    print(f"Pencere {args.window}, stride {args.stride} sonrası eğitim satırı: {len(df):,}")
    print(f"Takım/deney sayısı  : {df[C.GROUP].nunique()}")
    print(f"Aşınma birimi (CSV) : {info['source_wear_unit']}  -> µm'ye çevrildi")
    print(f"Aşınma aralığı (µm) : {df[C.TARGET].min():.1f} - {df[C.TARGET].max():.1f}")
    print("=" * 60)

    C.MODELS_DIR.mkdir(exist_ok=True)
    C.REPORTS_DIR.mkdir(exist_ok=True)

    # ---------- 1) Takım bazlı çapraz doğrulama ----------
    cv_rows, fold_frames, oofs = [], [], {}
    if not args.skip_cv:
        if df[C.GROUP].nunique() < 2:
            print("HATA: Çapraz doğrulama için en az 2 takım gerekir.")
            return 1
        for fs, feats in C.FEATURE_SETS.items():
            for key, name in C.MODEL_NAMES.items():
                t0 = time.time()
                folds, oof = cross_validate(df, feats, key)
                pooled = metrics(df[C.TARGET], oof)
                cv_rows.append({
                    "feature_set": fs, "model": key, **pooled,
                    "MAE_fold_ort": folds["MAE"].mean(),
                    "RMSE_fold_ort": folds["RMSE"].mean(),
                    "R2_fold_ort": folds["R2"].mean(),
                })
                folds.insert(0, "model", key)
                folds.insert(0, "feature_set", fs)
                fold_frames.append(folds)
                oofs[(fs, key)] = oof
                print(f"[CV] {C.FEATURE_SET_NAMES[fs]:<36} {name:<18} "
                      f"MAE={pooled['MAE']:.2f}  RMSE={pooled['RMSE']:.2f}  "
                      f"R2={pooled['R2']:.3f}  ({time.time() - t0:.0f} sn)", flush=True)
        cv = pd.DataFrame(cv_rows)
        cv.to_csv(C.REPORTS_DIR / "cv_results.csv", index=False)
        pd.concat(fold_frames).to_csv(C.REPORTS_DIR / "cv_fold_metrics.csv", index=False)

        main_cv = cv[cv.feature_set == C.MAIN_SET].sort_values("RMSE")
        best = {"feature_set": C.MAIN_SET, "model": main_cv.iloc[0]["model"]}

        reports.pred_vs_actual(df, {k: oofs[(C.MAIN_SET, k)] for k in C.MODEL_NAMES},
                               C.REPORTS_DIR / "pred_vs_actual.png")
        reports.wear_curves(df, oofs[(C.MAIN_SET, best["model"])],
                            C.MODEL_NAMES[best["model"]], C.REPORTS_DIR / "wear_curves.png")
        reports.metric_bars(cv, C.REPORTS_DIR / "metrics_bar.png")
    else:
        cv = pd.DataFrame()
        best = {"feature_set": C.MAIN_SET, "model": "rf"}

    # ---------- 2) Tüm veriyle son modeller ----------
    final_main = {}
    for fs, feats in C.FEATURE_SETS.items():
        for key in C.MODEL_NAMES:
            model = make_model(key).fit(df[feats], df[C.TARGET])
            path = C.MODELS_DIR / f"{fs}__{key}.joblib"
            joblib.dump(model, path, compress=3)
            mb = path.stat().st_size / 1e6
            print(f"[MODEL] {path.name} kaydedildi ({mb:.1f} MB)")
            if mb > 90:
                print("  UYARI: GitHub 100 MB sınırını aşabilir; --stride 2 ile yeniden eğitin.")
            if fs == C.MAIN_SET:
                final_main[key] = model
    reports.feature_importance(final_main, C.FEATURE_SETS[C.MAIN_SET],
                               C.REPORTS_DIR / "feature_importance.png")

    # ---------- 3) Uygulama için demo serisi ve metadata ----------
    demo_cols = C.SENSOR_COLS + [C.MATERIAL_COL, C.TIME_COL, C.GROUP, C.TARGET]
    df_full[demo_cols].to_csv(C.MODELS_DIR / "demo_series.csv", index=False)

    wear_max = float(df_full[C.TARGET].max())
    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "n_rows": len(df_full),
        "n_train_rows": len(df),
        "window": args.window,
        "material_filter": args.material,
        "materials": sorted(df_full[C.MATERIAL_COL].unique().tolist()),
        "experiments": sorted(df_full[C.GROUP].unique().tolist()),
        "source_wear_unit": info["source_wear_unit"],
        "wear_max_um": wear_max,
        "default_watch_um": round(0.60 * wear_max),
        "default_replace_um": round(0.85 * wear_max),
        "feature_sets": C.FEATURE_SETS,
        "main_set": C.MAIN_SET,
        "best_model": best,
        "cv": cv.to_dict(orient="records"),
    }
    (C.MODELS_DIR / "metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")

    print("\nBitti. Uygulamayı başlatmak için:  streamlit run app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())