"""ToolWear AI: Streamlit arayüzü.  Çalıştırma:  streamlit run app.py"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from toolwear import config as C
from toolwear.data import add_material_feature, add_window_features
from toolwear.predict import STATUS, load_artifacts, predict_wear, wear_status

st.set_page_config(page_title="CNC Insight AI", page_icon="🛠️", layout="centered")
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 720px;}
    h1 {font-size: 1.7rem !important; margin-bottom: 0.2rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Modeller yükleniyor...")
def get_artifacts():
    return load_artifacts(C.ROOT / "models_deploy")


def result_card(wear_um: float, status: str, title: str = "Tahmini aşınma"):
    s = STATUS[status]
    st.markdown(
        f"""
        <div style="border-left:6px solid {s['color']};background:{s['bg']};
                    padding:1rem 1.2rem;border-radius:6px;margin:0.6rem 0">
          <div style="font-size:0.95rem;color:#44525B">{title}</div>
          <div style="font-size:2.4rem;font-weight:700;line-height:1.1;color:#1B262C">
            {wear_um:,.0f} µm</div>
          <div style="margin-top:0.4rem;font-weight:600;color:{s['color']}">{s['label']}</div>
          <div style="color:#44525B">{s['msg']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def run_series(model, series: pd.DataFrame, feature_set: str, window: int):
    """Bir ölçüm serisi için her satırın pencere özetini çıkarır ve aşınmayı tahmin eder."""
    w = add_window_features(series.reset_index(drop=True), window, group_col=None)
    w = add_material_feature(w)
    ok = w[C.WINDOW_COLS].notna().all(axis=1)
    pred = pd.Series(np.nan, index=w.index, dtype=float)
    if ok.any():
        pred[ok] = predict_wear(model, w.loc[ok, C.FEATURE_SETS[feature_set]].astype(float))
    return w, pred


@st.cache_data(show_spinner=False)
def demo_predictions(_model, _demo, exp: str, feature_set: str, model_key: str, window: int):
    series = _demo[_demo[C.GROUP] == exp].sort_values(C.TIME_COL).reset_index(drop=True)
    w, pred = run_series(_model, series, feature_set, window)
    return series, pred


art = get_artifacts()
st.title("CNC Insight AI")
st.caption("Kuvvet ve titreşim ölçümlerinden CNC kesici takımın aşınmasını tahmin eder.")

if art is None:
    st.error("Eğitilmiş model bulunamadı.")
    st.markdown("Önce modelleri eğitin:\n\n```\npython -m toolwear.train --data data/uniwear.csv\n```")
    st.stop()

meta, models, demo = art
window = int(meta["window"])
materials = meta.get("materials") or list(C.MATERIAL_LABELS)
n_exp = len(meta["experiments"])
mat_names = ", ".join(C.MATERIAL_LABELS.get(m, m) for m in materials)

# ---------------- Ayarlar ----------------
with st.expander("Ayarlar", expanded=False):
    model_key = st.selectbox(
        "Model", list(C.MODEL_NAMES), format_func=C.MODEL_NAMES.get,
        index=list(C.MODEL_NAMES).index(meta["best_model"]["model"]),
    )
    use_time = st.checkbox(
        "Kesme süresini de kullan", value=False,
        disabled=("window_time", model_key) not in models,
        help="Süre girilirse tahmin kolaylaşır; sensörlerin katkısını görmek için kapalı tutun.",
    )
    c1, c2 = st.columns(2)
    watch_um = c1.number_input("'İzle' eşiği (µm)", min_value=1.0,
                               value=float(meta["default_watch_um"]), step=5.0)
    replace_um = c2.number_input("'Değiştir' eşiği (µm)", min_value=1.0,
                                 value=float(meta["default_replace_um"]), step=5.0)
    if replace_um <= watch_um:
        st.warning("'Değiştir' eşiği 'İzle' eşiğinden büyük olmalı.")

feature_set = "window_time" if use_time else "window"
model = models.get((feature_set, model_key))
if model is None:
    st.error("Seçilen model dosyası bulunamadı. Eğitimi yeniden çalıştırın.")
    st.stop()

tab_demo, tab_csv, tab_perf, tab_about = st.tabs(
    ["Canlı izleme demosu", "Kendi ölçümlerini yükle", "Model başarısı", "Hakkında"]
)

# ---------------- Sekme 1: demo ----------------
with tab_demo:
    st.write("Bir takım seçin ve kesme anını kaydırın. Uygulama o ana kadarki son "
             f"**{window} ölçümü** özetleyip aşınmayı tahmin eder ve gerçek değerle karşılaştırır.")
    exps = sorted(demo[C.GROUP].unique())
    exp = st.selectbox(
        "Takım (deney)",
        exps,
        format_func=lambda g: (
            f"{g} ({C.MATERIAL_LABELS.get(g.split('_', 1)[0], C.MATERIAL_LABELS.get(g, ''))})"
        ),
    )
    series, pred = demo_predictions(model, demo, exp, feature_set, model_key, window)
    n = len(series)
    pos = st.slider("Kesme anı (ölçüm sırası)", min_value=window - 1, max_value=n - 1,
                    value=min(n - 1, max(window - 1, n // 2)), step=5)
    t_now = float(series.loc[pos, C.TIME_COL])
    true_now = float(series.loc[pos, C.TARGET])
    pred_now = float(pred.iloc[pos])
    st.caption(f"Kesme süresi: {t_now:,.0f} sn")

    result_card(pred_now, wear_status(pred_now, watch_um, replace_um))
    st.progress(min(pred_now / replace_um, 1.0),
                text=f"Değiştirme eşiğinin %{min(pred_now / replace_um, 9.99) * 100:.0f}'ine ulaşıldı")
    st.info(f"Bu andaki gerçek aşınma: {true_now:,.0f} µm  (tahmin farkı: {pred_now - true_now:+,.0f} µm)")

    chart = pd.DataFrame({
        "Tahmin (µm)": pred.to_numpy(),
        "Gerçek (µm)": series[C.TARGET].to_numpy(),
    }, index=series[C.TIME_COL].to_numpy())
    chart.index.name = "Süre (sn)"
    st.line_chart(chart)
    st.caption("Not: Bu takım modelin eğitim verisinin içindedir, bu yüzden eğri gerçekte olduğundan "
               "iyi görünebilir. Dürüst başarı ölçümü 'Model başarısı' sekmesindedir.")

# ---------------- Sekme 2: kendi ölçümleri ----------------
with tab_csv:
    st.write(
        f"Makineden aldığınız **son ölçümleri** CSV olarak yükleyin (en az **{window} satır**, "
        "zaman sırasıyla). Gerekli sütunlar: "
        + ", ".join(f"`{c}`" for c in C.SENSOR_COLS) + "."
    )
    st.caption("İsteğe bağlı: `timestamp` (saniye; 'süre' ayarı açıksa zorunlu), `dataset_tag` "
               "(nuaa veya phm2010), `tool_wear` (gerçek değer, mm).")
    if not demo.empty:
        ex = demo[demo[C.GROUP] == sorted(demo[C.GROUP].unique())[0]].head(max(window + 200, 400))
        st.download_button("Örnek CSV indir",
                           ex[C.SENSOR_COLS + [C.MATERIAL_COL, C.TIME_COL]].to_csv(index=False).encode("utf-8"),
                           file_name="ornek_olcumler.csv", mime="text/csv")
    st.caption(f"Model şu malzeme(ler) ile eğitildi: {mat_names}. Başka malzemede tahmin güvenilir değildir.")
    material = st.selectbox("Kesilen malzeme (CSV'de dataset_tag yoksa kullanılır)",
                            materials, format_func=lambda m: C.MATERIAL_LABELS.get(m, m), key="upl_mat")

    up = st.file_uploader("CSV dosyası", type="csv")
    if up is not None:
        try:
            raw = pd.read_csv(up)
            raw.columns = [str(c).strip() for c in raw.columns]
            missing = [c for c in C.SENSOR_COLS if c not in raw.columns]
            if missing:
                st.error("Eksik sütunlar: " + ", ".join(missing))
            elif use_time and C.TIME_COL not in raw.columns:
                st.error("Ayarlarda 'kesme süresi' açık ama CSV'de `timestamp` yok.")
            else:
                had_time = C.TIME_COL in raw.columns
                num = C.SENSOR_COLS + ([C.TIME_COL] if had_time else [])
                for c in num:
                    raw[c] = pd.to_numeric(raw[c], errors="coerce")
                raw = raw.dropna(subset=num).reset_index(drop=True)
                if C.MATERIAL_COL not in raw.columns:
                    raw[C.MATERIAL_COL] = material
                elif not set(raw[C.MATERIAL_COL].astype(str).str.lower()) <= set(materials):
                    st.warning(f"CSV'deki malzeme, modelin eğitildiği malzemeden ({mat_names}) farklı; "
                               "tahmin güvenilir olmayabilir.")
                if not had_time:
                    raw[C.TIME_COL] = np.arange(len(raw)) * 0.5   # ~2 Hz varsayımı
                if len(raw) < window:
                    st.error(f"En az {window} geçerli satır gerekli; dosyada {len(raw)} var.")
                else:
                    w, pred = run_series(model, raw, feature_set, window)
                    res = raw.copy()
                    res["tahmini_asinma_um"] = pred.to_numpy()
                    res["durum"] = [STATUS[wear_status(v, watch_um, replace_um)]["label"]
                                    if not np.isnan(v) else "" for v in pred]
                    last = float(pred.dropna().iloc[-1])
                    result_card(last, wear_status(last, watch_um, replace_um), "Son ölçüme göre tahmini aşınma")
                    st.caption(f"{int(pred.notna().sum()):,} satır için tahmin üretildi "
                               f"(ilk {window - 1} satırda pencere dolmadığı için tahmin yok).")
                    chart = pd.DataFrame({"Tahmin (µm)": pred.to_numpy()}, index=res[C.TIME_COL].to_numpy())
                    if C.TARGET_RAW in res.columns:
                        tu = pd.to_numeric(res[C.TARGET_RAW], errors="coerce")
                        tu = tu * 1000 if tu.max() <= 5 else tu
                        chart["Gerçek (µm)"] = tu.to_numpy()
                        mae = (pred - tu).abs().mean()
                        st.caption(f"Gerçek değer sütunu bulundu. Ortalama mutlak hata: {mae:,.1f} µm")
                    chart.index.name = "Süre (sn)"
                    st.line_chart(chart)
                    st.dataframe(res.tail(200), use_container_width=True)
                    st.download_button("Tahminleri indir (CSV)", res.to_csv(index=False).encode("utf-8"),
                                       file_name="tahminler.csv", mime="text/csv")
        except Exception as e:
            st.error(f"Dosya okunamadı: {e}")

# ---------------- Sekme 3: başarı ----------------
with tab_perf:
    st.write("Test takımları eğitimde hiç görülmeden değerlendirildi: her seferinde bir takım "
             f"dışarıda bırakıldı (*leave-one-experiment-out*, {n_exp} takım).")
    if meta["cv"]:
        cv = pd.DataFrame(meta["cv"])
        cv["Özellikler"] = cv["feature_set"].map(C.FEATURE_SET_NAMES)
        cv["Model"] = cv["model"].map(C.MODEL_NAMES)
        show = cv[["Özellikler", "Model", "MAE", "RMSE", "R2"]].rename(
            columns={"MAE": "MAE (µm)", "RMSE": "RMSE (µm)", "R2": "R²"})
        st.dataframe(show.round(3), use_container_width=True, hide_index=True)
        st.caption("MAE: ortalama mutlak hata. RMSE: büyük hataları daha çok cezalandırır. "
                   "R²: 1'e ne kadar yakınsa o kadar iyi; 0 civarı 'ortalamayı tahmin etmekten farksız' demektir. "
                   "'Tek ölçüm' satırı, pencere özetlerinin neden gerekli olduğunu gösteren karşılaştırmadır.")
    else:
        st.info("Çapraz doğrulama sonucu yok (eğitim --skip-cv ile çalıştırılmış).")
    for fname, title in [("pred_vs_actual.png", "Tahmin ve gerçek değer"),
                         ("wear_curves.png", "Takım bazında aşınma eğrileri"),
                         ("metrics_bar.png", "Metrik karşılaştırması"),
                         ("feature_importance.png", "Özellik önemleri")]:
        p = C.REPORTS_DIR / fname
        if p.exists():
            st.subheader(title)
            st.image(str(p))

# ---------------- Sekme 4: hakkında ----------------
with tab_about:
    st.markdown(
        f"""
**Amaç:** Operatör, takımı sökmeden kuvvet ve titreşim ölçümlerinden aşınmayı tahmin eder
ve takımı ne zaman değiştireceğine karar verir.

**Girdi:** Makineden alınan son {window} ölçüm (`force_z`, `vibration_x`, `vibration_y`) ve kesilen malzeme.
Tek bir ölçüm çok gürültülü olduğu için model, son {window} ölçümün ortalama, standart sapma, RMS ve
maksimum mutlak değerini kullanır.

**Veri:** Uniwear veri setinden {mat_names} deneyleri,
{meta['n_rows']:,} satır, {n_exp} takım. Kaynak:
[katulu-io/uniwear-dataset](https://github.com/katulu-io/uniwear-dataset), lisans CC BY 4.0.

**Modeller:** Random Forest ve Gradient Boosting regresyonu (scikit-learn).

**Sınırlar:**
- Sadece {mat_names} ve {n_exp} takımla eğitildi; başka makine, takım veya malzemede güvenilir olmayabilir.
- Aynı yöntem titanyum takımlarında (9 deney) denendi ve takım bazlı doğrulamada başarısız oldu (R² < 0); bu yüzden titanyum kapsam dışı bırakıldı.
- Veride yalnızca 3 sensör var (tek eksen kuvvet, iki eksen titreşim).
- Girilen değerler veri setiyle aynı ölçekte olmalı.
- Durum eşikleri ('İzle', 'Değiştir') genel bir öneridir, atölyenin kuralının yerini tutmaz.
- Eğitim tarihi: {meta['created']}
"""
    )