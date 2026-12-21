
"""ToolWear AI - CNC takım aşınma takip uygulaması."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from toolwear import config as C
from toolwear.data import add_material_feature, add_window_features
from toolwear.predict import STATUS, load_artifacts, predict_wear, wear_status


# --------------------------------------------------
# Sayfa
# --------------------------------------------------

st.set_page_config(
    page_title="CNC Insight AI",
    page_icon="🛠️",
    layout="centered",
)

st.markdown(
    """
    <style>
    .block-container {
        max-width: 800px;
        padding-top: 1.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Model ve yardımcı fonksiyonlar
# --------------------------------------------------

@st.cache_resource(show_spinner="Modeller yükleniyor...")
def get_artifacts():
    return load_artifacts(C.ROOT / "models_deploy")


def run_series(model, series, feature_set, window):
    """Sensör serisinden pencere özellikleri üretip tahmin yapar."""
    data = series.reset_index(drop=True).copy()

    data = add_window_features(
        data,
        window,
        group_col=None,
    )

    data = add_material_feature(data)

    features = C.FEATURE_SETS[feature_set]
    valid = data[features].notna().all(axis=1)

    predictions = pd.Series(
        np.nan,
        index=data.index,
        dtype=float,
    )

    if valid.any():
        predictions.loc[valid] = predict_wear(
            model,
            data.loc[valid, features].astype(float),
        )

    return data, predictions


def show_result(value, watch_um, replace_um):
    """Seçilen ölçümün tahmin sonucunu gösterir."""
    status = wear_status(value, watch_um, replace_um)
    info = STATUS[status]

    st.markdown(
        f"""
        <div style="
            background:{info['bg']};
            border-left:6px solid {info['color']};
            border-radius:7px;
            padding:18px;
            margin:10px 0;
        ">
            <div style="color:#44525B;font-size:14px">
                Tahmini takım aşınması
            </div>
            <div style="
                font-size:34px;
                font-weight:700;
                color:#1B262C;
                margin:5px 0;
            ">
                {value:.2f} µm
            </div>
            <div style="
                color:{info['color']};
                font-weight:700;
            ">
                {info['label']}
            </div>
            <div style="color:#44525B;font-size:13px">
                {info['msg']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_prediction_chart(predictions, series):
    """Tahmin grafiğini gösterir."""
    valid = predictions.notna()

    if not valid.any():
        st.warning("Grafik için tahmin bulunamadı.")
        return

    if C.TIME_COL in series.columns:
        x_values = series.loc[valid, C.TIME_COL].to_numpy()
        x_label = "Süre (sn)"
    else:
        x_values = np.arange(1, int(valid.sum()) + 1)
        x_label = "Ölçüm sırası"

    chart = pd.DataFrame(
        {
            "Tahmini aşınma (µm)": predictions.loc[valid].to_numpy()
        },
        index=x_values,
    )

    chart.index.name = x_label
    st.line_chart(chart)


def show_measurement_selector(predictions, series, watch_um, replace_um):
    """Kullanıcının tahmin edilecek ölçüm noktasını seçmesini sağlar."""
    valid_indices = predictions.dropna().index.tolist()

    if not valid_indices:
        st.warning("Tahmin üretilemedi.")
        return

    selected_number = st.slider(
        "Ölçüm noktası",
        min_value=0,
        max_value=len(valid_indices) - 1,
        value=len(valid_indices) - 1,
        format="%d",
    )

    selected_index = valid_indices[selected_number]
    selected_value = float(predictions.loc[selected_index])

    st.caption(
        f"Seçilen ölçüm: {selected_index + 1}. satır"
    )

    show_result(
        selected_value,
        watch_um,
        replace_um,
    )

    st.subheader("Aşınma grafiği")
    show_prediction_chart(predictions, series)


# --------------------------------------------------
# Uygulamayı başlat
# --------------------------------------------------

st.title("CNC Insight AI")
st.caption("CNC kesici takım aşınma takip sistemi.")

art = get_artifacts()

if art is None:
    st.error("Eğitilmiş modeller bulunamadı.")
    st.stop()

meta, models, demo = art

window = int(meta["window"])

# --------------------------------------------------
# Ayarlar
# --------------------------------------------------

available_models = [
    key for key in C.MODEL_NAMES
    if ("window", key) in models
]

if not available_models:
    st.error("Kullanılabilir model bulunamadı.")
    st.stop()

best_model = meta.get("best_model", {}).get("model")

default_index = (
    available_models.index(best_model)
    if best_model in available_models
    else 0
)

with st.expander("Model ve eşik ayarları"):

    model_key = st.selectbox(
        "Model",
        available_models,
        index=default_index,
        format_func=C.MODEL_NAMES.get,
    )

    use_time = st.checkbox(
        "Kesme süresini kullan",
        value=False,
        disabled=("window_time", model_key) not in models,
    )

    col1, col2 = st.columns(2)

    watch_um = col1.number_input(
        "İzle eşiği (µm)",
        min_value=1.0,
        value=float(meta.get("default_watch_um", 100)),
        step=5.0,
    )

    replace_um = col2.number_input(
        "Değiştir eşiği (µm)",
        min_value=1.0,
        value=float(meta.get("default_replace_um", 150)),
        step=5.0,
    )

if replace_um <= watch_um:
    st.error("Değiştir eşiği, İzle eşiğinden büyük olmalıdır.")
    st.stop()

feature_set = "window_time" if use_time else "window"
model = models.get((feature_set, model_key))

if model is None:
    st.error("Seçilen model bulunamadı.")
    st.stop()


# --------------------------------------------------
# İki ana sekme
# --------------------------------------------------

tab_live, tab_csv = st.tabs(
    [
        "Canlı izleme",
        "CSV yükle",
    ]
)


# --------------------------------------------------
# Sekme 1: Canlı izleme
# --------------------------------------------------

with tab_live:

    if demo.empty:
        st.warning("Demo verisi bulunamadı.")
    elif len(demo) < window:
        st.warning(
            f"Demo için en az {window} ölçüm gereklidir."
        )
    else:
        series = demo.sort_values(
            C.TIME_COL
        ).reset_index(drop=True)

        _, predictions = run_series(
            model,
            series,
            feature_set,
            window,
        )

        show_measurement_selector(
            predictions,
            series,
            watch_um,
            replace_um,
        )

        st.caption(
            "Bu ekranda örnek sensör verileri kullanılmaktadır."
        )


# --------------------------------------------------
# Sekme 2: CSV yükleme
# --------------------------------------------------

with tab_csv:

    st.write(
        f"Sensör verilerinizi CSV olarak yükleyin. "
        f"En az {window} ölçüm gereklidir."
    )

    default_material = st.selectbox(
        "Malzeme",
        list(C.MATERIAL_LABELS.keys()),
        format_func=lambda x: C.MATERIAL_LABELS[x],
    )

    uploaded_file = st.file_uploader(
        "CSV dosyası seçin",
        type=["csv"],
    )

    if not demo.empty:
        sample = demo.head(max(window + 200, 400)).copy()

        sample_csv = sample[
            C.SENSOR_COLS + [C.TIME_COL]
        ].copy()

        sample_csv[C.MATERIAL_COL] = default_material

        sample_csv = sample_csv[
            C.SENSOR_COLS + [C.MATERIAL_COL, C.TIME_COL]
        ]

        st.download_button(
            "Örnek CSV indir",
            data=sample_csv.to_csv(index=False).encode("utf-8"),
            file_name="ornek_olcumler.csv",
            mime="text/csv",
        )

    if uploaded_file is not None:

        try:
            uploaded = pd.read_csv(uploaded_file)
            uploaded.columns = [
                str(c).strip() for c in uploaded.columns
            ]

            missing = [
                c for c in C.SENSOR_COLS
                if c not in uploaded.columns
            ]

            if missing:
                st.error(
                    "Eksik sütunlar: " + ", ".join(missing)
                )

            elif len(uploaded) < window:
                st.error(
                    f"CSV dosyasında en az {window} satır olmalıdır."
                )

            elif use_time and C.TIME_COL not in uploaded.columns:
                st.error(
                    "Kesme süresi modeli için timestamp sütunu gereklidir."
                )

            else:
                sensor_data = uploaded.copy()

                for col in C.SENSOR_COLS:
                    sensor_data[col] = pd.to_numeric(
                        sensor_data[col],
                        errors="coerce",
                    )

                if sensor_data[C.SENSOR_COLS].isna().any().any():
                    st.error(
                        "Sensör sütunlarında geçersiz veya boş değer var."
                    )

                else:
                    if C.TIME_COL in sensor_data.columns:
                        sensor_data[C.TIME_COL] = pd.to_numeric(
                            sensor_data[C.TIME_COL],
                            errors="coerce",
                        )

                        if sensor_data[C.TIME_COL].isna().any():
                            st.error("Timestamp değerlerini kontrol edin.")
                            st.stop()

                        sensor_data = sensor_data.sort_values(
                            C.TIME_COL
                        ).reset_index(drop=True)

                    else:
                        sensor_data = sensor_data.reset_index(drop=True)

                    if C.MATERIAL_COL not in sensor_data.columns:
                        sensor_data[C.MATERIAL_COL] = default_material

                    tags = (
                        sensor_data[C.MATERIAL_COL]
                        .astype(str)
                        .str.strip()
                        .str.lower()
                    )

                    if not tags.isin({"nuaa", "phm2010"}).all():
                        st.error(
                            "Malzeme bilgisi nuaa veya phm2010 olmalıdır."
                        )
                        st.stop()

                    if tags.nunique() > 1:
                        st.error(
                            "Tek CSV dosyasında tek bir malzeme kullanılmalıdır."
                        )
                        st.stop()

                    sensor_data[C.MATERIAL_COL] = tags

                    with st.spinner("Tahminler hesaplanıyor..."):
                        _, predictions = run_series(
                            model,
                            sensor_data,
                            feature_set,
                            window,
                        )

                    if predictions.notna().sum() == 0:
                        st.error("Tahmin üretilemedi.")

                    else:
                        st.success(
                            f"{len(sensor_data):,} ölçüm yüklendi."
                        )

                        show_measurement_selector(
                            predictions,
                            sensor_data,
                            watch_um,
                            replace_um,
                        )

                        valid = predictions.notna()

                        results = sensor_data.loc[valid].copy()

                        results["predicted_wear_um"] = (
                            predictions.loc[valid].to_numpy()
                        )

                        results["status"] = results[
                            "predicted_wear_um"
                        ].apply(
                            lambda x: STATUS[
                                wear_status(x, watch_um, replace_um)
                            ]["label"]
                        )

                        st.download_button(
                            "Tahmin sonuçlarını CSV indir",
                            data=results.to_csv(
                                index=False
                            ).encode("utf-8-sig"),
                            file_name="tahmin_sonuclari.csv",
                            mime="text/csv",
                        )

        except Exception as exc:
            st.error(f"CSV işlenirken hata oluştu: {exc}")
