# ⚠️ Feature Durumu — Eklenen ve Eksik Özellikler

> **Son Güncelleme:** Şubat 2026 — 56 feature aktif (Phase 2 tamamlandı), stacking ensemble ile 3 meta-feature.

---

## ✅ Eklenen Özellikler (Phase 1'de tamamlandı)

### 1. ✅ Momentum Features (last2 / last3)
```python
home_form_last2, home_form_last3  # Son 2/3 maçtaki puan toplamı
away_form_last2, away_form_last3
```
**Etki:** Son 2 maçlık form, trend değişimlerini yakalıyor.
- `home_form_last2` feature importance'da top 5'te (%2.7)

### 2. ✅ Consistency (Volatilite)
```python
home_consistency  # Son 5 maçtaki puan std dev
away_consistency
```
**Etki:** Tutarlı takımlar daha tahmin edilebilir. [3,3,3,3,3] vs [0,3,0,3,3] ayrımı.

### 3. ✅ Head-to-Head History
```python
h2h_matches, h2h_home_wins, h2h_away_wins, h2h_draws
h2h_home_win_rate, h2h_draw_rate
h2h_home_goals_avg, h2h_away_goals_avg
```
**Etki:** Son 10 karşılaşma (cross-season). `h2h_away_wins` Over 2.5 modelinde top 5.

### 4. ✅ Poisson Features
```python
pois_home_p0, pois_home_p1              # P(ev sahibi 0/1 gol atar)
pois_away_p0, pois_away_p1              # P(deplasman 0/1 gol atar)
pois_draw_prob                          # Σ P(home=k) × P(away=k)
expected_total_goals                    # home_avg + away_avg
```
**Etki:** Loop içinde hesaplanır (point-in-time). `pois_home_p1` Over 2.5'te top 5.

### 5. ✅ Gol İstatistikleri (Genişletilmiş)
```python
home/away_goals_per_game                # Maç başına atılan gol
home/away_conceded_per_game             # Maç başına yenilen gol  
home/away_avg_goals_last5               # Son 5 maç ortalama atılan
home/away_avg_conceded_last5            # Son 5 maç ortalama yenilen
```
**Etki:** Hem saldırı hem savunma göstergeleri. `home_avg_conceded` away goals modelinde top 5.

### 6. ✅ Beraberlik Oranları
```python
home_draw_rate, away_draw_rate          # Takım bazlı beraberlik oranı
combined_draw_rate                      # İki takımın ortalama beraberlik oranı
```
**Etki:** Draw prediction için doğrudan sinyal.

### 7. ✅ Dinamik K-Factor ELO
```python
# 1 gol fark: K=20, 2 gol fark: K=30, 3+ gol fark: K=35+
# Sezon başı mean reversion: %25 → 1500
```
**Etki:** Büyük sonuçlar ELO'yu daha fazla güncelliyor.

---

## ✅ Phase 2'de Eklenen Özellikler

### 8. ✅ Fixture Congestion (3 feature)
```python
home_days_rest      # Ev sahibinin son maçtan bu yana dinlenme günü
away_days_rest      # Deplasman takımının dinlenme günü
rest_diff           # home_days_rest - away_days_rest
```
**Etki:** 3 gün arayla maç → yorgun takım, 7+ gün → dinç takım. Dinlenme farkı avantaj göstergesi.

### 9. ✅ Home/Away Split İstatistikleri (9 feature)
```python
home_home_ppg               # Ev sahibinin sadece ev maçlarındaki PPG
home_home_gd_per_game       # Ev sahibinin ev maçlarındaki gol farkı/maç
home_home_goals_per_game    # Ev sahibinin ev maçlarındaki gol/maç
home_home_conceded_per_game # Ev sahibinin ev maçlarındaki yenilen gol/maç
away_away_ppg               # Deplasman takımının deplasman PPG
away_away_gd_per_game       # Deplasman gol farkı/maç
away_away_goals_per_game    # Deplasman gol/maç
away_away_conceded_per_game # Deplasman yenilen gol/maç
venue_ppg_diff              # home_home_ppg - away_away_ppg
```
**Etki:** Bazı takımlar evde çok güçlü ama deplasanda zayıf — bu ayrımı yakalar.

### 10. ✅ Stacking Meta-Features (3 feature)
```python
pred_home_goals     # Goals modelinden tahmin edilen ev sahibi golü
pred_away_goals     # Goals modelinden tahmin edilen deplasman golü
pred_total_goals    # pred_home_goals + pred_away_goals
```
**Etki:** Cascade architecture — gol modelleri önce çalışıp result/over25 modellerine meta-feature olarak beslenir.

### 11. ✅ Optuna Bayesian Tuning
- 260 trial across 4 models (home_goals, away_goals, result, over25)
- TPE sampler ile hyperparameter optimizasyonu
- Walk-forward CV ile validation

---

## 🔵 Veri Eksikleri (API/Dış Kaynak Gerektirenler)

### 3. **Injury / Suspension Data** (Sakatlık / Ceza)
```python
# EKSİK: Hangi oyuncular oynayamıyor?
# Key player yokluğu gol sayısını düşürebilir
```
**Beklenen katkı:** +3-5% accuracy
**Durum:** SportMonks free plan'de yok
**Öneri:** Model yerine agent layer'da kullanılmalı (gerçek zamanlı bilgi)

### 4. **xG (Expected Goals) / Shot Data**
```python
# EKSİK: Maç başına beklenen gol, şut sayısı, şut isabet oranı
```
**Beklenen katkı:** +2-3% accuracy
**Durum:** Veri kaynağı mevcut değil

### 5. **Weather Data** (Hava Durumu)
```python
# EKSİK: Yağmur, sıcaklık, rüzgar
```
**Beklenen katkı:** +0.5-1% accuracy
**Durum:** API entegrasyonu gerekir, ROI düşük

---

## 📊 Özet Tablo

| Feature | Durum | Katkı | Efor |
|---------|-------|-------|------|
| Momentum (last2/3) | ✅ Phase 1 | +2-4% | — |
| Consistency (std dev) | ✅ Phase 1 | +1-2% | — |
| H2H History (8 feat) | ✅ Phase 1 | +1-2% | — |
| Poisson (6 feat) | ✅ Phase 1 | +3-5% | — |
| Gol istatistik (8 feat) | ✅ Phase 1 | +2-3% | — |
| Beraberlik oranı (3 feat) | ✅ Phase 1 | +1% | — |
| ELO dinamik K | ✅ Phase 1 | +1% | — |
| Fixture congestion (3 feat) | ✅ Phase 2 | +0.5-1% | — |
| Home/Away split (9 feat) | ✅ Phase 2 | +1-2% | — |
| Stacking meta-features (3 feat) | ✅ Phase 2 | cascade | — |
| Optuna Bayesian tuning | ✅ Phase 2 | +2-3% | — |
| Sakatlık verisi | ❌ Eksik | +3-5% | 🔴 20h |
| xG / Shot data | ❌ Eksik | +2-3% | 🔴 Veri yok |
| Hava durumu | ❌ Eksik | +0.5-1% | 🟡 API gerekli |

---

## 🎯 Sonraki Adım — Phase 3

**Phase 2 tamamlandı** — 56 base feature + 3 meta-feature = 59 aktif feature.

**Phase 3 hedefleri:**
1. Walk-forward CV ile tüm modellerin son performans raporlaması
2. Feature selection / pruning (56 feature → en etkili subset)
3. Model calibration (probability calibration for betting edge)
4. API endpoint'lerinin yeni feature'larla güncellenmesi

**Veri bağımlı (uzun vadeli):**
5. Injury agent layer tasarla
6. xG verisi araştır (understat, fbref scraping)
7. Hava durumu API entegrasyonu
