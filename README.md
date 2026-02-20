# ⚽ Futbol Maçı Tahmin Modeli - Docker API

Bu proje, **XGBoost** makine öğrenmesi algoritması kullanarak Türkiye Süper Lig'in maç sonuçlarını, gol sayılarını ve over/under tahminlerini yapan bir **FastAPI REST servisidir**.

## 🚀 Hızlı Başlangıç (Docker ile)

### Gereksinimler
- **Docker**: 20.10+
- **Docker Compose**: 2.0+
- **Port 8000**: Kullanılabilir olmalı

### Çalıştırma (1 komut!)

```bash
docker-compose up --build
```

Sadece bu! Container otomatik olarak:
- ✅ Tüm Python bağımlılıkları yükler
- ✅ 4 XGBoost modelini bellekle yükler
- ✅ Veri dosyalarını başlatır
- ✅ FastAPI sunucusunu başlatır (port 8000)

### API'yi Test Etme

```bash
# Health Check
curl http://localhost:8000/health

# Takımları Listele (18 Süper Lig takımı)
curl http://localhost:8000/teams

# Tahmin Yap: Galatasaray (34) vs Fenerbahçe (88)
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"home_team_id": 34, "away_team_id": 88}'
```

### Interactive Swagger UI

Tarayıcıda aç:
```
http://localhost:8000/docs
```

Burada tüm endpoint'leri test edebilirsin!

---

## 📊 API Endpoint'leri

### 1️⃣ GET `/health` - Sistem Sağlığı
```json
{
  "status": "ok",
  "models_loaded": true,
  "active_teams": 18
}
```

### 2️⃣ GET `/teams` - Takım Listesi
Tahmin yapılabilen 18 Süper Lig takımını döner:
```json
{
  "count": 18,
  "teams": [
    {"team_id": 34, "name": "galatasaray"},
    {"team_id": 88, "name": "fenerbahçe"},
    {"team_id": 554, "name": "beşiktaş"},
    ...
  ]
}
```

### 3️⃣ POST `/predict` - Maç Tahmini
**Input:**
```json
{
  "home_team_id": 34,
  "away_team_id": 88
}
```

**Output:**
```json
{
  "home_team_id": 34,
  "away_team_id": 88,
  "p_home_win": 0.3357,      // Ev sahibi kazanma olasılığı
  "p_draw": 0.3407,            // Beraberlik olasılığı
  "p_away_win": 0.3237,        // Deplasman kazanma olasılığı
  "home_goals": 1.62,          // Tahmini ev sahibi golü
  "away_goals": 0.95,          // Tahmini deplasman golü
  "p_over_2_5": 0.4251,        // Toplam gol > 2.5 olasılığı
  "features_used": {
    "elo_diff": 44.14,
    "home_ppg": 2.45,
    "away_ppg": 2.3,
    ...
  }
}
```

---

## 🧠 Modeller Nedir?

4 independent XGBoost modeli eğitilmiştir:

| Model | Hedef | Çıktı |
|-------|-------|--------|
| **result_model** | Maç sonucu | 0=Deplasman, 1=Beraberlik, 2=Ev Sahibi |
| **home_goals_model** | Ev sahibi gol | Sayı (0.0 - 5.0) - Poisson regresyon |
| **away_goals_model** | Deplasman gol | Sayı (0.0 - 5.0) - Poisson regresyon |
| **over25_model** | Over/Under 2.5 | 0=Under, 1=Over |

### Veri Kaynağı
- **20+ sezon** futbol verisi (2005/06 - 2025/26)
- **SportMonks API** kullanılarak toplanmıştır
- **Türkiye Süper Lig** (Lig ID: 600)

---

## 🔧 Modellerin Kullandığı Features (7 adet)

Her tahmin, takımların **mevcut sezonunun durumuna** göre yapılır:

| Feature | Açıklama |
|---------|----------|
| `elo_diff` | Ev sahibi ELO - Deplasman ELO |
| `home_ppg` | Ev sahibinin ortalama puan/maç (sezon başından) |
| `away_ppg` | Deplasman takımının ortalama puan/maç |
| `home_gd_per_game` | Ev sahibinin gol farkı/maç |
| `away_gd_per_game` | Deplasman takımının gol farkı/maç |
| `home_form_last5` | Ev sahibinin son 5 maç puan toplamı (0-15) |
| `away_form_last5` | Deplasman takımının son 5 maç puan toplamı (0-15) |

**ELO Nedir?** Takımın güç/zayıflığını dinamik olarak ölçen ve maç sonrası güncellenen bir derecelendirme sistemidir.

---

## 📁 Proje Yapısı

```
soccer-model/
├── app/
│   ├── __init__.py
│   └── main.py                    # FastAPI uygulaması
├── models2/                       # Eğitilmiş XGBoost modelleri (.pkl)
│   ├── result_model_xgb.pkl
│   ├── home_goals_model_xgb.pkl
│   ├── away_goals_model_xgb.pkl
│   └── over25_model_xgb.pkl
├── data/
│   ├── current_elo.parquet        # Takımların mevcut ELO'su
│   ├── teams_all.json             # Takım ID ve adları
│   ├── form/
│   │   └── recent_form.parquet    # Son 5 maç formu
│   └── sportmonks/
│       └── seasonal_processed/
│           └── season_2025_2026_matches.parquet  # 2025/26 sezonunun maçları
├── features/                      # Veri işleme scriptleri (eğitim için)
│   ├── api_seasons.py
│   ├── match_data.py
│   ├── training_2.py
│   └── ...
├── Dockerfile                     # Docker imajı tanımı
├── docker-compose.yml             # Servis konfigürasyonu
├── requirements.txt               # Python bağımlılıkları (pinned)
├── requirements.in                # Direktbeağımlılıklar (kaynak)
├── PROJECT_INTRO.md              # Proje hakkında detaylı bilgi
└── README.md                      # Bu dosya
```

---

## 🐳 Docker Detayları

### Dockerfile Özellikleri
- **Base Image**: `python:3.11-slim` (minimal boyut)
- **System**: `libgomp1` (XGBoost OpenMP desteği)
- **Security**: Non-root user (`appuser`) ile çalışır
- **Optimization**: Multi-layer caching (requirements ayrı)

### docker-compose.yml Özellikleri
- **Volume Mounts**: Veri dosyaları live update için mount edilir
- **Health Check**: `/health` endpoint'i düzenli kontrol edilir
- **Environment**: `OMP_NUM_THREADS=2` (optimal threading)
- **Auto Restart**: `unless-stopped` (container kapanırsa yeniden başlar)

---

## 📡 API Örnekleri

### Python Client Örneği
```python
import requests

url = "http://localhost:8000/predict"
payload = {
    "home_team_id": 34,    # Galatasaray
    "away_team_id": 88     # Fenerbahçe
}

response = requests.post(url, json=payload)
prediction = response.json()

print(f"Ev Sahibi Kazanma: {prediction['p_home_win']:.2%}")
print(f"Beraberlik: {prediction['p_draw']:.2%}")
print(f"Deplasman Kazanma: {prediction['p_away_win']:.2%}")
print(f"Over 2.5: {prediction['p_over_2_5']:.2%}")
```

### JavaScript/Node.js Örneği
```javascript
const prediction = await fetch('http://localhost:8000/predict', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    home_team_id: 34,
    away_team_id: 88
  })
});

const data = await prediction.json();
console.log(`Ev Sahibi Kazanma: ${(data.p_home_win * 100).toFixed(2)}%`);
```

---

## 🔒 Hata Yönetimi

| Status | Açıklama |
|--------|----------|
| **200** | Başarılı tahmin |
| **400** | Aynı takım seçildi (ev sahibi ≠ deplasman) |
| **404** | Takım ID bulunamadı |
| **422** | Takım hiç maç oynamadı (veri yok) |

### Örnek Hata Yanıtı
```json
{
  "detail": "home_team_id 99999 not found in ELO data."
}
```

---

## 🛑 Kapatma

```bash
# Container'ı durdur
docker-compose down

# Aynı zamanda volume'leri de kaldır
docker-compose down -v
```

---

## 📚 Daha Fazla Bilgi

Proje hakkında **detaylı bilgi** için: [PROJECT_INTRO.md](PROJECT_INTRO.md)

Orada şunlar bulunur:
- Veri pipeline'ı nasıl çalışır
- Feature engineering detayları
- Model eğitim parametreleri
- ELO sistemi açıklaması
- Veri yapısı ve dosyalar

---

## 🚦 Sistem Gereksinimleri

| Bileşen | Minimum | Önerilen |
|---------|---------|----------|
| Docker | 20.10 | 27.0+ |
| Disk | 2 GB | 5 GB |
| RAM | 2 GB | 4 GB |
| CPU | 1 core | 2 core |
| Network | 100 Mbps | 1 Gbps |

---

## 📈 Performans

Tipik yanıt süreleri (lokal çalışıyor):
- `/health`: < 1ms
- `/teams`: < 5ms
- `/predict`: 10-50ms (model çıkarımı)

---

## ✅ Checklist - İlk Çalışıştırma

- [ ] Docker ve Docker Compose yüklü
- [ ] `docker-compose up --build` çalıştırdım
- [ ] `curl http://localhost:8000/health` 200 OK döndü
- [ ] `/teams` endpoint'i 18 takımı gösteriyor
- [ ] `/predict` tahmin yapmayı denedim
- [ ] http://localhost:8000/docs açıp test ettim

---

## 🤝 Yeni Ekip Üyeleri İçin

1. Projeyi clone et
2. `docker-compose up --build` çalıştır
3. `curl http://localhost:8000/docs` ziyaret et
4. [PROJECT_INTRO.md](PROJECT_INTRO.md) oku
5. API'yi test et (kod örnekleri yukarıda)

---

## 📞 Sorunlar Yaşıyorsan?

### Docker Container başlamıyor
```bash
docker-compose logs soccer-api
```

### API yanıt vermiyor
```bash
# Container'ın çalışıp çalışmadığını kontrol et
docker ps | grep soccer

# Health check'i test et
curl -v http://localhost:8000/health
```

### Port 8000 başka bir serviste kullanılıyor
```bash
# docker-compose.yml'de portu değiştir:
# ports:
#   - "8080:8000"  # Dış:İç port
```

---

**Son Güncelleme**: Şubat 2026
**API Versiyonu**: 1.0.0
**Model Sürümü**: XGBoost 3.2.0
