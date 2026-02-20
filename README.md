# ⚽ Futbol Maçı Tahmin Modeli

## 📋 Proje Nedir?

Bu proje, **makine öğrenmesi** kullanarak futbol maçlarının sonuçlarını ve gol sayılarını tahmin etmek için geliştirilmiştir. Geçmiş 20 yılın (2005-2026) futbol maç verilerini analiz ederek, güçlü tahmin modelleri oluşturmuştur.

### Proje Hedefleri:
- 🎯 Futbol maçlarının sonuçlarını tahmin etmek (Ev Sahibi Kazanır / Beraberlik / Deplasman Kazanır)
- 🎯 Ev sahibi ve deplasman takımlarının atacağı gol sayılarını tahmin etmek
- 🎯 Toplam gol sayısının 2.5'in üstünde olup olmayacağını tahmin etmek
- 🎯 Tahminlerin kalitesi ve doğruluğunu ölçmek ve modeleri optimize etmek

---

## 🚀 Hızlı Başlangıç

### Sistem Gereksinimleri
- **Python**: 3.8 veya üzeri
- **pip**: Python paket yöneticisi
- **İşletim Sistemi**: macOS, Linux veya Windows

### Kurulum Adımları

1. **Projeyi Klonla**
   ```bash
   git clone <proje-repository-adresi>
   cd soccer-model
   ```

2. **Sanal Ortam Oluştur** (önerilir)
   ```bash
   python -m venv venv
   source venv/bin/activate  # macOS/Linux
   # veya
   venv\Scripts\activate  # Windows
   ```

3. **Gerekli Kütüphaneleri Yükle**
   ```bash
   pip install pandas numpy scikit-learn xgboost joblib matplotlib requests
   ```

### İlk Çalıştırma

Eğitilmiş modelleri test etmek için:
```bash
python models_evaluation.py
```

Bu komut aşağıdaki çıktıları verecektir:
- Maç sonucu tahmin modeli metriklerini
- Gol sayısı tahmin doğruluğunu
- Over/Under 2.5 tahmin başarısını
- Kalibrasyon (calibration) eğrileri

---

## 📁 Proje Yapısı ve Dosyalar

### Ana Dizinler

#### 🔹 **`features/`** - Veri İşleme ve Feature Engineering
Bu klasör, ham verilerden makine öğrenmesi için uygun özellikleri (features) oluşturma işlemini yönetir.

| Dosya | Açıklama |
|-------|----------|
| `api_seasons.py` | SportMonks API'den futbol sezon verilerini çeker |
| `fixture_info.py` | Maç bilgilerini (tarih, takımlar, saha vb) işler |
| `match_data.py` | Maç sonuçlarını ve detaylarını hazırlar |
| `standings.py` | Lig sıralamasını ve takım istatistiklerini işler |
| `starting_elo.py` | Takımların başlangıç ELO ratinglerini hesaplar |
| `elo_update.py` | Her maç sonrası ELO ratinglerini günceller |
| `last5_matches.py` | Son 5 maçın performans verilerini hazırlar |
| `latest_elo.py` | En son ELO ratinglerini günceller |
| `seasons_merge.py` | Sezonları birleştirerek tam veri setini oluşturur |
| `training_1.py` | İlk modeller seti için eğitim veri setini hazırlar |
| `training_2.py` | İkinci modeller seti için eğitim veri setini hazırlar |
| `merge_datasets.py` | Farklı veri kaynaklarını birleştirir |

**Çalıştırma Sırası (Pipeline):**
```
1. api_seasons.py → Sezon verilerini çek
2. fixture_info.py → Maç bilgilerini hazırla
3. match_data.py → Maç sonuçlarını işle
4. standings.py → Lig sıralamalarını işle
5. starting_elo.py → ELO'yu başlat
6. elo_update.py → ELO'yu güncelle
7. last5_matches.py → Son 5 maç verisi
8. latest_elo.py → Son ELO değerlerini al
9. training_1.py / training_2.py → Eğitim verisini oluştur
10. merge_datasets.py → Tüm verileri birleştir
```

#### 🔹 **`data/`** - Veri Dosyaları
Tüm ham ve işlenmiş verileri içerir.

| Alt-klasör | İçerik |
|-----------|--------|
| `sportmonks/` | API'den alınan ham futbol verileri |
| `sportmonks/fixtures_raw/` | 2005-2026 sezonlarının maç detay verrileri (JSON) |
| `sportmonks/standings_raw/` | Her sezon için lig sıralama verileri (JSON) |
| `sportmonks/seasonal_processed/` | İşlenmiş sezon verileri (Parquet formatı) |
| `form/` | Takımların son 5 maç formu verileri |

| Dosya | Açıklama |
|-------|----------|
| `initial_elo.parquet` | Tüm takımların başlangıç ELO değerleri |
| `current_elo.parquet` | En son ELO derecelendirmesi |
| `elo_updated.parquet` | Zaman serisine göre güncellenmiş ELO değerleri |
| `seasons_merged.parquet` | Tüm sezonlar birleştirilmiş veri |
| `standings.parquet` | Lig sıralaması verisi |
| `final_training_dataset.parquet` | Modelleri eğitmek için kullanılan son veri seti |
| `final_training_dataset_1.parquet` | TEST_1 modelleri için eğitim verisi |
| `final_training_dataset_2.parquet` | TEST_2 modelleri için eğitim verisi |
| `recent_form.parquet` | Son 5 maçın ortalama performansı |

**Veri Formatı:** Veriler `.parquet` formatında saklanır (pandas uyumlu, hızlı okuma)

#### 🔹 **`models1/` ve `models2/`** - Eğitilmiş Modeller
XGBoost algoritması kullanılarak eğitilmiş ve kaydedilmiş modellerdir.

| Model Dosyası | Tahmin Türü | Çıktı |
|---------------|-----------|--------|
| `result_model_xgb.pkl` | Maç Sonucu | 0 (Deplasman), 1 (Beraberlik), 2 (Ev Sahibi) |
| `home_goals_model_xgb.pkl` | Ev Sahibi Gol | 0-5 arası sayı (regresyon) |
| `away_goals_model_xgb.pkl` | Deplasman Gol | 0-5 arası sayı (regresyon) |
| `over25_model_xgb.pkl` | Over/Under 2.5 | 0 (Altı), 1 (Üstü) |

**Model Özellikleri:**
- Algoritma: XGBoost (Extreme Gradient Boosting)
- Format: Pickle (.pkl) - joblib kütüphanesi ile yüklenebilir
- Girdi: 7 özellik (feature)

#### 🔹 **`TEST_1/` ve `TEST_2/`** - Model Eğitim Scriptleri
Farklı konfigürasyonlarla modellerin eğitildiği Python scriptlerini içerir.

| Dosya | Açıklama |
|-------|----------|
| `train_result_XGBClassifier.py` | Maç sonucu modeli eğitimi (Sınıflandırma) |
| `train_goals_XGBRegressor.py` | Gol sayısı modeli eğitimi (Regresyon) |
| `train_over_under_XGBClassifier.py` | Over/Under 2.5 modeli eğitimi |

Bu scriptleri çalıştırmak mevcut modelleri yeniden eğitir ve güncellemek için kullanılabilir.

### 🔹 **`models_evaluation.py`** - Model Değerlendirme Scripti
Eğitilmiş modellerin performansını test ve ölçülen ana betiktir.

**Yaptığı İşler:**
- Test veri seti üzerinde tahminleri çalıştırır
- Klasifikasyon metrikleri hesaplar (Precision, Recall, F1-Score)
- Regresyon metrikleri hesaplar (MAE, RMSE)
- LogLoss ve Brier Score gibi olasılık metriklerini ölçer
- ROC AUC skoru hesaplar
- Kalibrasyon eğrilerini görselleştirir
- Hipotez bahis senaryosu analizi yapar

---

## 🧠 Modellerin Kullandığı Özellikler (Features)

Tüm modeller aşağıdaki 7 özelliği kullanır:

| Feature | Açıklama | Veri Türü |
|---------|----------|-----------|
| `elo_diff` | Ev sahibi ELO - Deplasman ELO | Sayısal |
| `home_ppg` | Ev sahibinin sezon başından bu güne ortalama puan (Points Per Game) | Sayısal |
| `away_ppg` | Deplasman takımının ortalama puanı | Sayısal |
| `home_gd_per_game` | Ev sahibinin sezon başından ortalama gol farkı | Sayısal |
| `away_gd_per_game` | Deplasman takımının ortalama gol farkı | Sayısal |
| `home_form_last5` | Ev sahibinin son 5 maçtaki ortalama performansı | Sayısal |
| `away_form_last5` | Deplasman takımının son 5 maçtaki ortalama performansı | Sayısal |

**Not:** ELO, takımın oynadığı maçlardaki performansına göre güncellenen bir derecelendirme sistemidir. Ev sahibi avantajı göz önünde bulundurur.

---

## 📊 Modellerin Çıktıları ve Yorumlama

### 1. **Maç Sonucu Modeli** (result_model_xgb.pkl)
```
Tahmin Edilen Sınıflar:
- 0: Deplasman Kazanır (Away Win)
- 1: Beraberlik (Draw)
- 2: Ev Sahibi Kazanır (Home Win)

Çıktı: Olasılık değerleri (0.0 - 1.0)
Örnek: p_away=0.25, p_draw=0.30, p_home=0.45
```

### 2. **Gol Sayısı Modelleri** (home_goals_model, away_goals_model)
```
Tahmin Edilen: Gol sayısı (0, 1, 2, 3, ... detaylı tahminler)

Çıktı: Ondalık sayı (regresyon)
Örnek: ev_sahibi_gol=1.7, deplasman_gol=0.9
Yorum: Ev sahibi ~1.7 gol atacak, deplasman ~0.9 gol

MAE (Mean Absolute Error): Ortalama hata miktarı
RMSE (Root Mean Squared Error): Büyük hataları daha fazla cezalandırır
```

### 3. **Over/Under 2.5 Modeli** (over25_model_xgb.pkl)
```
Tahmin Edilen: Toplam gol > 2.5 olma durumu

Çıktı:
- 0: 2.5 gol altında (Under)
- 1: 2.5 gol üstünde (Over)

Olasılık: 0.0 - 1.0 arasında değer
```

---

## 🔄 İş Akışı (Workflow)

### Veri Hazırlama Süreci:
```
1. API'den Veri Çekme (api_seasons.py)
   ↓
2. Maç ve Lig Bilgilerini İşleme
   ├── fixture_info.py (Maç bilgileri)
   ├── match_data.py (Sonuçlar)
   └── standings.py (Sıralama)
   ↓
3. ELO Sistemini Kurma ve Güncelleme
   ├── starting_elo.py (İlk değerler)
   └── elo_update.py (Güncelleme)
   ↓
4. Ekstra Features Hesaplama
   ├── last5_matches.py (Son 5 maç formu)
   └── latest_elo.py (Son ELO değerleri)
   ↓
5. Veri Setlerini Birleştirme
   ├── seasons_merge.py
   ├── merge_datasets.py
   └── training_1.py / training_2.py
   ↓
6. Eğitim Verisi Oluşturma
   final_training_dataset.parquet
```

### Model Eğitimi ve Değerlendirme:
```
Eğitim Verisi (80%)
     ↓
TEST_1/ veya TEST_2/ scriptleriyle eğitim
     ↓
Eğitilmiş Modeller (models1/ veya models2/)
     ↓
Test Verisi (20%) üzerinde değerlendirme
     ↓
models_evaluation.py çalıştırıldığında sonuçlar
```

---

## 🛠️ Temel Komutlar

### Modelleri Değerlendir
```bash
python models_evaluation.py
```
**Çıktı:** Model performans metrikleri, grafikler ve tahmini başarı oranları

### Modelleri Yeniden Eğit (TEST_1 seti)
```bash
cd TEST_1
python train_result_XGBClassifier.py
python train_goals_XGBRegressor.py
python train_over_under_XGBClassifier.py
```

### Veri Pipeline'ını Çalıştır
```bash
cd features
# Adım adım çalıştır:
python api_seasons.py
python fixture_info.py
python match_data.py
# ... vb.
```

### Parquet Dosyasını İncelemek
```python
import pandas as pd

df = pd.read_parquet("data/final_training_dataset.parquet")
print(df.head())
print(df.info())
print(df.describe())
```

---

## 📈 Model Performans Metrikleri

### Sınıflandırma Modelleri (Maç Sonucu, Over/Under)
- **Accuracy**: Doğru tahmin oranı (%)
- **Precision**: Tahmin edilen pozitif örneklerin ne kadarı gerçekten pozitif
- **Recall**: Gerçek pozitif örneklerin ne kadarı bulundu
- **F1-Score**: Precision ve Recall'un dengeli ortalaması
- **ROC AUC**: 0.5-1.0 arasında, 1.0 mükemmel, 0.5 rastgele
- **LogLoss**: Olasılık tahmininin ne kadar iyi olduğunu ölçer (düşük daha iyi)

### Regresyon Modelleri (Gol Sayısı)
- **MAE (Mean Absolute Error)**: Ortalama mutlak hata
- **RMSE (Root Mean Squared Error)**: Hataların kare kökü (büyük hataları cezalandırır)

### Olasılık Kalitesi
- **Brier Score**: Olasılık tahminlerinin doğruluğu (0-1, 0 mükemmel)
- **Calibration Curve**: Tahmin edilen vs gerçek olasılık karşılaştırması

---

## 🔐 Veri Güvenliği ve API

- **API Kaynağı**: SportMonks API (futbol verileri)
- **API Anahtarı**: `features/api_seasons.py` dosyasında konfigüre edilir
- **Veri Gizliliği**: Genel futbol verilerine dayalı tahminler yapılır

---

## 📌 Önemli Notlar

1. **Veri Güncelliği**: Veriler SportMonks API'den çekildikten sonra güncellenebilir
2. **Model Stabilitesi**: Modeller geçmiş verilerle eğitilmiştir, yeni sezonlarda ayarlama yapılabilir
3. **Tahminlerin Doğruluğu**: Futbol tarafsız bir oyundur, modeller tahminlerdir, garantı değildir
4. **ELO Sistemi**: Takımların güç/zayıflığını dinamik olarak ölçen bir derecelendirme sistemidir
5. **Test Seçimi**: Veri setinin son %20'i test için ayrılmıştır (kronolojik bölünme)

---

## 💡 Gelecek Iyileştirmeler

- Oyuncu yaralanma bilgilerinin eklenmesi
- Hava durumu verilerinin entegre edilmesi
- Daha detaylı istatistiklerin kullanılması (top possession, şut sayısı vb.)
- Deep Learning modelleri deneme
- Farklı liglerle cross-validation
- Dinamik ELO parametreleri

---

## ✅ Checklist - Yeni Ekip Üyeleri İçin

- [ ] Projeyi klonladım
- [ ] Python 3.8+ yüklü
- [ ] Sanal ortam oluşturdum (`venv`)
- [ ] Kütüphaneleri yükledim (`pip install ...`)
- [ ] `models_evaluation.py`'ı çalıştırdım
- [ ] `data/` klasöründe dosyaları gördüm
- [ ] `features/` klasöründeki scripti anladım
- [ ] Model türlerini (result, goals, over/under) anladım
- [ ] README'deki iş akışını okudum

---

## 📞 Destek ve Sorular

- Kod soruları için `features/` klasöründeki scriptleri incelemek başlangıç iyi bir noktadır
- Model eğitimi için `TEST_1/` ve `TEST_2/` klasörlerine bakın
- Veri yapısı için `data/` klasöründeki parquet dosyalarını pandas ile açarak inceleyebilirsiniz

---

**Son Güncelleme**: Şubat 2026

**Yazar**: Özgün Proje Ekibi

**Lisans**: İç Kullanım - Tüm Hakları Saklıdır
