# ⚠️ Feature Durumu — Eklenen ve Eksik Özellikler

> **Son Güncelleme:** Şubat 2026 — 40 feature aktif, 2 feature eksik kaldı.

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

## ❌ Hala Eksik Olan Özellikler

### 1. **Fixture Congestion** (Maçlar arası gün sayısı)
```python
# EKSİK: Son maçtan kaç gün geçti?
home_days_since_last = (current_date - last_match_date).days
away_days_since_last = ...
```
**Neden önemli?** 3 gün arayla maç → yorgun takım, 7+ gün → dinç takım
**Beklenen katkı:** +0.5-1% accuracy
**Zorluk:** 🟢 Kolay (5 satır kod)
**Veri durumu:** Mevcut fixture date'lerden hesaplanabilir

### 2. **Home/Away Split İstatistikleri**
```python
# EKSİK: Ev/deplasman bazlı performans ayrımı
home_ppg_at_home    # Sadece ev maçlarındaki PPG
away_ppg_at_away    # Sadece deplasman maçlarındaki PPG
home_gd_at_home     # Sadece ev maçlarındaki gol farkı
away_gd_at_away     # Sadece deplasman maçlarındaki gol farkı
```
**Neden önemli?** Bazı takımlar evde çok güçlü ama deplasanda zayıf
**Beklenen katkı:** +1-2% accuracy
**Zorluk:** 🟢 Kolay (20 satır kod)
**Veri durumu:** Mevcut veriden hesaplanabilir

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
| Momentum (last2/3) | ✅ Eklendi | +2-4% | — |
| Consistency (std dev) | ✅ Eklendi | +1-2% | — |
| H2H History (8 feat) | ✅ Eklendi | +1-2% | — |
| Poisson (6 feat) | ✅ Eklendi | +3-5% | — |
| Gol istatistik (8 feat) | ✅ Eklendi | +2-3% | — |
| Beraberlik oranı (3 feat) | ✅ Eklendi | +1% | — |
| ELO dinamik K | ✅ Eklendi | +1% | — |
| Fixture congestion | ❌ Eksik | +0.5-1% | 🟢 2h |
| Home/Away split | ❌ Eksik | +1-2% | 🟢 3h |
| Sakatlık verisi | ❌ Eksik | +3-5% | 🔴 20h |
| xG / Shot data | ❌ Eksik | +2-3% | 🔴 Veri yok |
| Hava durumu | ❌ Eksik | +0.5-1% | 🟡 API gerekli |

---

## 🎯 Sonraki Adım

**Kolay kazanımlar (5 saat):**
1. Fixture congestion ekle (2h)
2. Home/Away split stats ekle (3h)

**Beklenen toplam katkı:** +1.5-3% accuracy

**Veri bağımlı (uzun vadeli):**
3. Injury agent layer tasarla
4. xG verisi araştır (understat, fbref scraping)
