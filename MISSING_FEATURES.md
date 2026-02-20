# ⚠️ Eksik Olan Özellikler (Missing Features)

Şu anda **sadece 7 feature** kullanılıyor. Aşağıdakiler **eksik** ve tahmin kalitesini düşürüyor:

## 🔴 Kritik Eksikler

### 1. **Momentum Features** (Son 2-3 maç performansı)
```python
# Şu anda: Son 5 maçın puan toplamı (0-15)
# EKSİK: Son 2 maçın ortalama puanı (0-3)
# EKSİK: Son 3 maçın ortalama puanı (0-3)
```
**Neden önemli?** Takımın son 2 maçtaki form daha güçlü sinyal
- Son 5 maçta iyi, son 2 maçta kötü → Düşüş trendi
- Son 5 maçta orta, son 2 maçta mükemmel → Yükseliş trendi

**Beklenen katkı:** +2-4% accuracy

---

### 2. **Consistency (Volatilite)**
```python
# EKSİK: Son 5 maçtaki puan dağılımının std dev'i
# Örnek: [3,3,3,3,3] vs [0,3,0,3,3] → aynı toplam (15), çok farklı tutarlılık
```
**Neden önemli?** Tutarlı takımlar daha tahmin edilebilir
- Yüksek consistency → Daha stabil sonuç
- Düşük consistency → Volatil, belirsiz maçlar

**Beklenen katkı:** +1-2% accuracy

---

### 3. **Home/Away Split Stats**
```python
# Şu anda: Ev sahibi PPG = sezonun ortalaması
# EKSİK: Ev sahibi evde oynadığı maçların ortalaması (ev avantajı)
# EKSİK: Deplasman deplaslanda oynadığı maçların ortalaması

# Örnek: Takım genel 2.5 PPG ama:
#        - Evde 3.0 PPG (güçlü ev sahibi)
#        - Deplaslanda 2.0 PPG (zayıf deplasman)
```
**Neden önemli?** Ev avantajı 0.5-1.0 puan fark oluşturuyor

**Beklenen katkı:** +2-3% accuracy

---

### 4. **Head-to-Head History**
```python
# EKSİK: Son 5 maçta iki takım arasında kim kazandı?
# EKSİK: Ev sahibi vs Deplasman H2H istatistikleri
# EKSİK: Ortalama H2H skoru
```
**Neden önemli?** Bazı takım çiftleri tarihten yazılı gibidir
- Fenerbahçe, Galatasaray'ı sürekli yener (psikolojik)
- Konyaspor, büyük takımlara hep sıkıntı verir

**Beklenen katkı:** +1-2% accuracy

---

### 5. **Poisson Features** (Kod'da var ama kullanılmıyor!)
```python
# EKSİK: Goal probability distributions
# P(0 goals), P(1 goal), P(2 goals), P(3+ goals)
#
# Hesaplama:
# from scipy.stats import poisson
# lambda = avg_goals_last_5_matches
# pois_0 = poisson.pmf(0, lambda)  # 0 gol olasılığı
# pois_1 = poisson.pmf(1, lambda)  # 1 gol olasılığı
```
**Neden önemli?** Gol sayısı Poisson dağılımı izliyor → doğru matematiksel model

**Beklenen katkı:** +3-5% (özellikle Over/Under'da)

---

## 🟡 Orta Önemli Eksikler

### 6. **Fixture Congestion** (Maçlar arası gün sayısı)
```python
# EKSİK: Son maçtan kaç gün geçti?
# Örnek: 3 gün arayla maç → yorgun takım
#        7 gün arayla maç → dinç takım
```
**Beklenen katkı:** +1-1.5% accuracy

---

### 7. **Win/Draw/Loss Streaks**
```python
# EKSİK: Son 3 maçta ardarda kaç galibiyeti?
# EKSİK: Kaç maçtır hareket (win+draw)?
# Örnek: 3 maçlık galibiyet serisi vs 3 maçlık mağlubiyet serisi
```
**Beklenen katkı:** +0.5-1% accuracy

---

### 8. **Clean Sheets** (Gol yemeyen maçlar)
```python
# EKSİK: Son 5 maçta kaç kez gol yemedi?
# Defense gücünü gösterir
```
**Beklenen katkı:** +0.5-1% accuracy

---

## 🔵 Veri Eksikleri (API'de yok)

### 9. **Injury Data** (Yaralanmış oyuncular)
```python
# EKSİK: Şu an hangi oyuncular yaralanmış?
# Yıldız oyuncu yoksa gol sayısı düşebilir
# ❌ SportMonks API'de free plan'de yok
```

---

### 10. **Weather Data** (Hava durumu)
```python
# EKSİK: Maç günündeki hava koşulları
# Yağmur → gol sayısı azalıyor
# Çok sıcak → temposu düşen takımlar
# ❌ API entegrasyonu gerekir
```

---

### 11. **Player Form** (Oyuncu performansı)
```python
# EKSİK: Takımın yıldız oyuncularının son form'u
# Örnek: Ronaldo iyi formdaysa gol artar
# ❌ Veri kaynağı yok
```

---

## 📊 Özet: Ekleyebileceklerimiz (Kolaydan Zora)

| Feature | Güçlük | Katkı | Kod Satırı |
|---------|--------|-------|-----------|
| Momentum (last 2-3) | 🟢 Kolay | +2-4% | 10 |
| Consistency | 🟢 Kolay | +1-2% | 5 |
| Home/Away split | 🟡 Orta | +2-3% | 20 |
| Poisson features | 🟡 Orta | +3-5% | 15 |
| H2H history | 🟡 Orta | +1-2% | 25 |
| Fixture congestion | 🟢 Kolay | +1-1.5% | 5 |
| Streaks | 🟡 Orta | +0.5-1% | 15 |
| Clean sheets | 🟢 Kolay | +0.5-1% | 5 |

---

## 🎯 Quick Win (2 saat)

Kolay 3 feature'ı hemen ekle:
1. **Momentum (last 2)** → 10 satır kod
2. **Consistency (std dev)** → 5 satır kod
3. **Fixture congestion** → 5 satır kod

**Beklenen toplam katkı:** +4-6.5% accuracy (kolayca!)

---

## 📈 Toplam Potansiyel

Hepsini eklersan: **+15-25% accuracy improvement**

Ama API/veri kısıtlamalarından biraz 5-10% ile yeterli olur.
