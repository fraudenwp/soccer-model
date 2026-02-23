# Doküman Index — Soccer Model

**Son Güncelleme:** Şubat 2026

---

## Aktif Dokümanlar

| Dosya | İçerik | Hedef Kitle | Okuma |
|-------|--------|-------------|-------|
| [README.md](README.md) | Proje genel bakış, API endpoints, kurulum, performans | Herkes | 10 dk |
| [PROJECT_INTRO.md](PROJECT_INTRO.md) | Teknik detaylar: pipeline, ELO, feature engineering, model eğitimi | Geliştirici | 15 dk |
| [QUICK_REFERENCE.md](QUICK_REFERENCE.md) | 1-sayfa performans özeti, durum tablosu, komutlar | Hızlı referans | 5 dk |
| [IMPROVEMENTS.md](IMPROVEMENTS.md) | Tamamlanan (Phase 1) ve planlanan (Phase 2) iyileştirmeler | Planlama | 10 dk |
| [MISSING_FEATURES.md](MISSING_FEATURES.md) | Eklenen ve eksik kalan feature listesi | Feature eng. | 5 dk |
| [ANALYSIS_SUMMARY.md](ANALYSIS_SUMMARY.md) | Executive summary: puanlama, metrikler, yol haritası | Yönetim | 10 dk |

## Arşiv Dokümanlar

Bu dosyalar Phase 1 **öncesinde** yazılmıştır. İçeriklerinin büyük bölümü artık uygulanmıştır. Referans olarak saklanmaktadır.

| Dosya | İçerik | Not |
|-------|--------|-----|
| [MODEL_IMPROVEMENT_ANALYSIS.md](MODEL_IMPROVEMENT_ANALYSIS.md) | 944 satır detaylı teknik analiz | %80'i uygulandı |
| [IMPLEMENTATION_GUIDE.md](IMPLEMENTATION_GUIDE.md) | 1041 satır kod önerisi | %80'i implement edildi |

---

## Hangi Dokümanı Okumalıyım?

### "5 dakikam var"
→ [QUICK_REFERENCE.md](QUICK_REFERENCE.md)

### "Projeyi anlamak istiyorum"
→ [README.md](README.md) → [PROJECT_INTRO.md](PROJECT_INTRO.md)

### "Sonraki adımları planlıyorum"
→ [IMPROVEMENTS.md](IMPROVEMENTS.md) → [MISSING_FEATURES.md](MISSING_FEATURES.md)

### "Performans ne durumda?"
→ [ANALYSIS_SUMMARY.md](ANALYSIS_SUMMARY.md) → [QUICK_REFERENCE.md](QUICK_REFERENCE.md)

### "Teknik detay istiyorum"
→ [PROJECT_INTRO.md](PROJECT_INTRO.md) → kaynak kodlar

---

## Proje Durum Özeti

**Phase 1:** ✅ Tamamlandı
- 7 → 40 feature, walk-forward CV, feature importance, pipeline automation, 25 test

**Phase 2:** 🔜 Planlanıyor
- Ensemble/stacking, Optuna tuning, fixture congestion, SHAP, injury agent

**Performans:**
- Result Accuracy: 0.4707 → **0.5032** (+3.2%)
- Result Log Loss: 1.0575 → **1.0038** (-5.1%)
- Walk-Forward CV: Acc 0.4585 ± 0.032

---

**Git Branch:** feature/improved-models
