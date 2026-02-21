"""
Eğitim verisinin kalitesini doğrular.
Çalıştırma: python features/data_validation.py
"""
import pandas as pd
import numpy as np
import sys


def validate_training_data(path="data/final_training_dataset_2.parquet"):
    df = pd.read_parquet(path)

    issues = []
    warnings = []
    info = []

    # ─── 1. Null kontrolü ───
    null_counts = df.isnull().sum()
    null_cols = null_counts[null_counts > 0]
    if len(null_cols) > 0:
        issues.append(f"Null değerler bulundu: {null_cols.to_dict()}")
    else:
        info.append("Hiç null değer yok")

    # ─── 2. ELO aralık kontrolü ───
    for col in ["home_elo_before", "away_elo_before"]:
        if col in df.columns:
            out_low = df[df[col] < 1000]
            out_high = df[df[col] > 2300]
            if len(out_low) > 0:
                warnings.append(f"{col}: {len(out_low)} satır < 1000")
            if len(out_high) > 0:
                warnings.append(f"{col}: {len(out_high)} satır > 2300")

    # ─── 3. Gol kontrolü ───
    for col in ["home_goals", "away_goals"]:
        if col in df.columns:
            neg = df[df[col] < 0]
            if len(neg) > 0:
                issues.append(f"{col}: {len(neg)} negatif değer!")
            high = df[df[col] > 10]
            if len(high) > 0:
                warnings.append(f"{col}: {len(high)} satır > 10 gol (şüpheli)")

    # ─── 4. Target class kontrolü ───
    if "target_class" in df.columns:
        actual = set(df["target_class"].unique())
        expected = {0, 1, 2}
        if actual != expected:
            issues.append(f"target_class beklenmeyen değerler: {actual - expected}")
        else:
            info.append("target_class değerleri doğru: {0, 1, 2}")

    # ─── 5. Duplikat fixture kontrolü ───
    dupes = df["fixture_id"].duplicated().sum()
    if dupes > 0:
        issues.append(f"{dupes} duplicate fixture_id!")
    else:
        info.append("Duplikat fixture_id yok")

    # ─── 6. Tarih sıralaması kontrolü ───
    if "date" in df.columns and "season_id" in df.columns:
        order_ok = True
        for season, grp in df.groupby("season_id"):
            dates = pd.to_datetime(grp["date"], format="mixed")
            if not dates.is_monotonic_increasing:
                order_ok = False
                warnings.append(f"Season {season}: Tarih sıralaması bozuk!")
        if order_ok:
            info.append("Tüm sezonlarda tarih sıralaması doğru")

    # ─── 7. Sınıf dağılımı ───
    if "target_class" in df.columns:
        dist = df["target_class"].value_counts(normalize=True).sort_index()
        info.append(f"Sınıf dağılımı: Away={dist.get(0,0):.2%}, Draw={dist.get(1,0):.2%}, Home={dist.get(2,0):.2%}")

    # ─── 8. Feature istatistikleri ───
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].std() == 0:
            warnings.append(f"{col}: Sabit değer (std=0), model için faydasız")

    # ─── 9. Sezon kontrolü ───
    if "season_id" in df.columns:
        info.append(f"Sezon sayısı: {df['season_id'].nunique()}")
        info.append(f"Sezonlar: {sorted(df['season_id'].unique())}")

    # ─── Rapor ───
    print(f"\n{'='*60}")
    print(f"VERİ DOĞRULAMA RAPORU")
    print(f"   Dosya: {path}")
    print(f"   Satır: {len(df):,} | Sütun: {len(df.columns)}")
    print(f"{'='*60}")

    if issues:
        print(f"\nKRİTİK SORUNLAR ({len(issues)}):")
        for i in issues:
            print(f"   [!] {i}")

    if warnings:
        print(f"\nUYARILAR ({len(warnings)}):")
        for w in warnings:
            print(f"   [~] {w}")

    print(f"\nBİLGİ ({len(info)}):")
    for i in info:
        print(f"   [i] {i}")

    print(f"\n{'='*60}")

    has_critical = len(issues) > 0
    if has_critical:
        print("KRİTİK SORUNLAR VAR - Eğitime devam etmeden düzeltin!")
    else:
        print("Veri eğitim için hazır")

    return not has_critical


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/final_training_dataset_2.parquet"
    validate_training_data(path)
