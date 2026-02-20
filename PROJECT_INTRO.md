# ⚽ Soccer Model - FastAPI Microservice

Futbol maçlarının sonucunu tahmin eden XGBoost modellerini bir **FastAPI REST API** olarak sunmaktadır.

> **📖 Proje Detayları İçin:** [PROJECT_INTRO.md](PROJECT_INTRO.md) dosyasını okuyun.

---

## 🚀 Hızlı Başlangıç

### Gereksinimler
- **Docker** ve **Docker Compose** yüklü

### 1️⃣ Uygulamayı Başlat

```bash
docker-compose up --build
```

Çıktı (örnek):
```
soccer_prediction_api | INFO:     Uvicorn running on http://0.0.0.0:8000
soccer_prediction_api | INFO:     Loading models...
soccer_prediction_api | INFO:     All 4 models loaded.
soccer_prediction_api | INFO:     Loading data files...
soccer_prediction_api | INFO:     Data loaded. 18 teams active, 18 rolling stats entries.
```

### 2️⃣ Swagger UI'ı Aç

API documentation otomatik olarak şu adreste oluşturulur:

```
http://localhost:8000/docs
```

📖 Burada tüm endpoint'leri test edebilir, request/response örneklerini görebilirsiniz.

### 3️⃣ API'yi Test Et

Terminal üzerinden tahmin almak:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"home_team_id": 34, "away_team_id": 88}'
```

**Cevap örneği:**
```json
{
  "home_team_id": 34,
  "away_team_id": 88,
  "p_home_win": 0.4521,
  "p_draw": 0.2843,
  "p_away_win": 0.2636,
  "home_goals": 1.72,
  "away_goals": 0.91,
  "p_over_2_5": 0.6103,
  "features_used": {
    "elo_diff": 120.5,
    "home_ppg": 2.14,
    ...
  }
}
```

---

## 📡 API Endpoints

### 1. Health Check (Sağlık Kontrolü)
```http
GET /health
```
Uygulamanın çalışıp çalışmadığını kontrol eder.

**Cevap:**
```json
{
  "status": "ok",
  "models_loaded": true,
  "active_teams": 18
}
```

### 2. Takımları Listele
```http
GET /teams
```
Tahmin yapılabilecek tüm takımları görüntüler.

**Cevap (kısaltılmış):**
```json
{
  "count": 18,
  "teams": [
    {"team_id": 34, "name": "galatasaray"},
    {"team_id": 88, "name": "fenerbahçe"},
    ...
  ]
}
```

### 3. Maç Tahmini (Tahmin Yap)
```http
POST /predict
Content-Type: application/json

{
  "home_team_id": 34,
  "away_team_id": 88
}
```

**Cevap:** 6 tahmin döner (maç sonucu, gol sayısı, over/under)

---

## 🎯 Tahmin Sonuçlarını Anlama

| Alan | Açıklama | Örnek |
|------|----------|--------|
| `p_home_win` | Ev sahibinin kazanma olasılığı (0-1) | 0.45 = %45 |
| `p_draw` | Beraberliğin olasılığı | 0.28 = %28 |
| `p_away_win` | Deplasman takımının kazanma olasılığı | 0.27 = %27 |
| `home_goals` | Ev sahibinin açacağı tahmini gol sayısı | 1.72 gol |
| `away_goals` | Deplasman takımının açacağı tahmini gol sayısı | 0.91 gol |
| `p_over_2_5` | Toplam gol > 2.5 olma olasılığı | 0.61 = %61 |

---

## 🛑 Uygulamayı Durdur

```bash
docker-compose down
```

---

## 🐳 Docker Nedir ve Neden Kullanıyoruz?

Docker, uygulamayı **konteyner** adı verilen izole bir ortamda çalıştırır. Avantajları:

✅ Tüm bağımlılıklar (Python, XGBoost, vb.) otomatik yüklenir
✅ Bilgisayarınızda Python kurmanız gerekmez
✅ Her yerde aynı şekilde çalışır (macOS, Windows, Linux)
✅ Başka uygulamalarla çakışma riski yok

---

## 🔧 Advanced: Yerel Olarak Çalıştırma (Docker Olmadan)

Eğer Python 3.11+ kuruluysa:

```bash
# Gerekli kütüphaneleri yükle
pip install -r requirements.txt

# FastAPI uygulamasını başlat
uvicorn app.main:app --reload --port 8000

# Swagger UI: http://localhost:8000/docs
```

> ⚠️ **Not:** Docker kullanmak **önerilir**, çünkü tüm bağımlılıklar otomatik çözülür.

---

## 📊 Proje Mimarisi

```
soccer-model/
├── app/
│   └── main.py              # FastAPI Uygulaması
├── models2/                 # 4 XGBoost Modeli
│   ├── result_model_xgb.pkl         # Maç Sonucu
│   ├── home_goals_model_xgb.pkl     # Ev Gol
│   ├── away_goals_model_xgb.pkl     # Deplasman Gol
│   └── over25_model_xgb.pkl         # Over/Under
├── data/                    # Veri Dosyaları
│   ├── current_elo.parquet          # ELO Ratings
│   ├── teams_all.json               # Takım Bilgileri
│   └── sportmonks/                  # Sezon Verileri
├── Dockerfile               # Docker Kurulum
├── docker-compose.yml       # Docker Orchestration
├── requirements.in          # Bağımlılıklar (Source)
└── requirements.txt         # Bağımlılıklar (Locked)
```

---

## 🧠 Model Detayları

**Modeller:** 4 ayrı XGBoost modeli
- **Result Model:** Maç sonucunu tahmin (0=Deplasman, 1=Beraberlik, 2=Ev Sahibi)
- **Goals Models:** Gol sayılarını tahmin (Poisson regressor)
- **Over/Under Model:** Toplam gol sayısı tahmin (> 2.5 mi?)

**Feature Sayısı:** 7 (Tüm modeller aynı özellikleri kullanır)
```
1. elo_diff         → Takımlar arasındaki güç farkı
2. home_ppg         → Ev sahibinin maç başına puan ortalaması
3. away_ppg         → Deplasman takımının maç başına puan ortalaması
4. home_gd_per_game → Ev sahibinin gol farkı
5. away_gd_per_game → Deplasman takımının gol farkı
6. home_form_last5  → Ev sahibinin son 5 maç performansı (0-15)
7. away_form_last5  → Deplasman takımının son 5 maç performansı (0-15)
```

**Veri Kaynağı:** SportMonks API - 2005/06 - 2025/26 sezonları

---

## ✅ Troubleshooting (Sorun Çözümü)

### Problem: Docker container başlamıyor
```bash
# Container'ın loglarını kontrol et
docker-compose logs soccer-api

# Docker daemon'ı yeniden başlat
# Docker Desktop → Settings → Reset / Restart
```

### Problem: `Port 8000 already in use`
```bash
# Başka uygulamayı kapat veya farklı port kullan
docker-compose.yml içinde değiştirebilirsiniz:
# ports:
#   - "9000:8000"  # 9000 üzerinden erişin
```

### Problem: API respond vermiyor
```bash
# Health endpoint'i kontrol et
curl http://localhost:8000/health

# Container'ın çalışıp çalışmadığını kontrol et
docker ps
```

---

## 📝 Swagger UI Kullanımı

1. Tarayıcıda açın: **http://localhost:8000/docs**
2. Endpoint'i seçin (mesela `/predict`)
3. **"Try it out"** butonuna tıklayın
4. Request body'yi doldurun:
   ```json
   {
     "home_team_id": 34,
     "away_team_id": 88
   }
   ```
5. **"Execute"** butonuna tıklayın
6. Cevapı görün!

---

## 🤝 API'yi Başka Uygulamalardan Kullanma

### Python
```python
import requests

response = requests.post(
    "http://localhost:8000/predict",
    json={"home_team_id": 34, "away_team_id": 88}
)
prediction = response.json()
print(f"Home Win Probability: {prediction['p_home_win']}")
```

### JavaScript/Node.js
```javascript
const response = await fetch('http://localhost:8000/predict', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ home_team_id: 34, away_team_id: 88 })
});
const prediction = await response.json();
console.log(`Home Win: ${prediction.p_home_win}`);
```

### cURL
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"home_team_id": 34, "away_team_id": 88}'
```

---

## 📚 Daha Fazla Bilgi

- **Modellerin Nasıl Eğitildiği:** [PROJECT_INTRO.md](PROJECT_INTRO.md)
- **Feature Engineering:** `features/training_2.py`
- **Model Evaluasyon:** `models_evaluation.py`
- **API Kaynak Kodu:** `app/main.py`

---

## 🎓 Yeni Ekip Üyeleri İçin Checklist

- [ ] Docker Desktop yüklü
- [ ] `docker-compose up --build` komutunu çalıştırdım
- [ ] Container'ın başladığını kontrol ettim (`docker ps`)
- [ ] Health endpoint'i test ettim (`/health`)
- [ ] Teams endpoint'i test ettim (`/teams`)
- [ ] Tahmin endpoint'i test ettim (`/predict`)
- [ ] Swagger UI'ı açtım (http://localhost:8000/docs)
- [ ] PROJECT_INTRO.md'yi okudum (isteğe bağlı, detaylı bilgi için)

---

## 📞 Destek

Sorularınız veya sorunlarınız varsa:
1. Docker loglarını kontrol edin: `docker-compose logs`
2. PROJECT_INTRO.md'de detaylı bilgi var
3. `app/main.py` kaynak kodunu inceleyebilirsiniz

---

**Happy Predicting!** 🎯⚽
