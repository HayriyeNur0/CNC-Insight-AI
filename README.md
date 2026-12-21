# ToolWear AI

CNC freze takımının aşınmasını (µm) kuvvet ve titreşim sensör verilerinden tahmin eden
makine öğrenmesi projesi. Modeller: **Random Forest** ve **Gradient Boosting** (regresyon).
Arayüz: **Streamlit** (telefon tarayıcısında uygulama gibi çalışır).

## Klasör yapısı

```
toolwear_ai/
├─ app.py                  Streamlit arayüzü
├─ requirements.txt
├─ toolwear/
│  ├─ config.py            Sütun adları, model adları, sabitler
│  ├─ data.py              CSV okuma, doğrulama, temizlik, mm -> µm
│  ├─ modeling.py          Modeller, metrikler, takım bazlı çapraz doğrulama
│  ├─ train.py             Eğitim betiği (komut satırı)
│  ├─ predict.py           Model yükleme ve tahmin yardımcıları
│  └─ reports.py           Rapor grafikleri
├─ data/                   uniwear.csv buraya konur
├─ models/                 Eğitimden sonra .joblib dosyaları burada oluşur
├─ reports/                Eğitimden sonra grafikler ve metrik tabloları oluşur
└─ scripts/make_synthetic_data.py   Sadece kodu denemek için SAHTE veri üretir
```

## Kurulum (VS Code terminali)

1. Veri setini indirin: https://github.com/katulu-io/uniwear-dataset ve `data/uniwear.csv`
   dosyasını bu projedeki `data/` klasörüne koyun.
2. Sanal ortam ve paketler:

   Windows (PowerShell):
   ```
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
   macOS / Linux:
   ```
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Modelleri eğitin (ilk çalıştırmada veri bilgisini ekrana yazar):
   ```
   python -m toolwear.train --data data/uniwear.csv
   ```
   Eğitim yavaşsa `--stride 2` (her 2. satır) veya `--skip-cv` ekleyin.
4. Uygulamayı başlatın:
   ```
   streamlit run app.py
   ```

## Eğitim ne yapar?

- Veriyi okur, bozuk satırları atar, `tool_wear` (mm) değerini µm'ye çevirir.
- Gerçek `uniwear.csv`'de 3 sensör vardır: `force_z`, `vibration_x`, `vibration_y`.
  Tek bir ölçüm çok gürültülü olduğu için her satıra **son 100 ölçümün özeti** eklenir
  (ortalama, standart sapma, RMS, maksimum mutlak değer). Pencere sadece geçmişe bakar.
- **Takım bazlı doğrulama (leave-one-experiment-out):** her seferinde bir deney (takım)
  tamamen teste ayrılır; böylece model hiç görmediği bir takımda sınanır.
- Üç özellik kümesi ve iki model karşılaştırılır (toplam 6 deneme):
  tek ölçüm (taban çizgi), pencere özetleri (ana model), pencere özetleri + kesme süresi.
- MAE, RMSE ve R² hesaplanır; `reports/` içine tablo ve grafikler yazılır.
- Tüm veriyle son modeller `models/` içine kaydedilir.

Faydalı seçenekler: `--window 200` (daha uzun pencere), `--stride 3` (hızlandırır),
`--skip-cv` (sadece son modelleri eğit).

## Uygulama ne yapar?

| Sekme | İşlev |
|---|---|
| Canlı izleme demosu | Bir takım seçin, kesme anını kaydırın; o ana kadarki son ölçümlerden aşınma tahmini, gerçek değerle karşılaştırma ve Sağlam / İzle / Değiştir durumu. |
| Kendi ölçümlerini yükle | Makineden alınan son ölçümleri (en az 100 satır) CSV olarak yükleyin; aşınma eğrisi ve durum görün, tahminleri indirin. |
| Model başarısı | Doğrulama tablosu ve grafikler. |
| Hakkında | Veri, model ve sınırlar. |

Ayarlardan model seçilir, kesme süresi açılıp kapatılır ve durum eşikleri değiştirilir.

## Telefonda kullanım (yayınlama)

1. Projeyi GitHub'a yükleyin. `models/` klasörü (eğitilmiş modeller) ve `reports/` de yüklenmelidir;
   `data/*.csv` yüklenmez (`.gitignore`). Model dosyası 100 MB'ı aşarsa `--stride 2` ile yeniden eğitin.
2. https://share.streamlit.io adresinde GitHub hesabınızla giriş yapıp depoyu seçin,
   ana dosya olarak `app.py` verin.
3. Çıkan linki telefonda açın; tarayıcı menüsünden **"Ana ekrana ekle"** deyin.

Gerçek bir APK (Android uygulama dosyası) gerekiyorsa bu yöntem yeterli olmaz; hocanızla netleştirin.

## Ödev raporu için ipuçları

- Veri: kaynak, 39.903 satır, 12 deney, iki malzeme, 3 sensör (force_z, vibration_x, vibration_y).
- Yöntem: takım bazlı doğrulama ve neden gerekli olduğu.
- Sonuç: `reports/cv_results.csv`, `metrics_bar.png`, `pred_vs_actual.png`, `wear_curves.png`.
- Tartışma: tek ölçüm neden yetmedi (taban çizgi), pencere özetleri sonucu nasıl değiştirdi, hangi takımlarda hata büyük (`cv_fold_metrics.csv`).
- Sınırlar: iki malzeme, 12 takım, yalnızca 3 sensör, ~2 Hz örnekleme.

## Kaynak ve lisans

Veri: Uniwear, https://github.com/katulu-io/uniwear-dataset (NUAA Ideahouse ve PHM2010 verilerinin
birleşimi). Veri CC BY 4.0 lisanslıdır; raporunuzda kaynak göstermeniz gerekir.

## Sorun giderme

- `Veri dosyası bulunamadı`: `uniwear.csv` yolunu kontrol edin veya `--data` ile verin.
- `CSV'de beklenen sütunlar yok`: sütun adları veri setinin README'sindekilerle aynı olmalı.
- Uygulama "Eğitilmiş model bulunamadı" diyor: önce 3. adımdaki eğitimi çalıştırın.
