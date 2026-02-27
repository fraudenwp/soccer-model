"""
Build a training dataset from mackolik_all_seasons.parquet.

- ELO hesabı maç sırasına göre (geçmişten bugüne) yapılır
- Tarihe göre filtreleme: bugünden önceki, skoru bilinen maçlar
- Takım adı key olarak kullanılır (SportMonks ID bağımlılığı yok)
- Çıktı existing final_training_dataset_2.parquet ile uyumlu sütunlara sahip

Çalıştır: python -m training.build_mackolik_dataset
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import poisson as _poisson

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT   = Path(__file__).resolve().parents[1]
INPUT  = ROOT / "data" / "mackolik_all_seasons.parquet"
OUTPUT = ROOT / "data" / "mackolik_training_dataset.parquet"

# ── ELO config (elo_update.py ile aynı parametreler) ─────────────────────────

K_BASE        = 20
HOME_ADV      = 200
BASE_RATING   = 1500
REVERT_FACTOR = 0.25   # Sezon başı ortalamaya dönüş oranı

# ── ELO helpers ───────────────────────────────────────────────────────────────

def _expected(elo_a: float, elo_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))

def _k_factor(goal_diff: int) -> float:
    if goal_diff <= 1: return 20.0
    if goal_diff == 2: return 30.0
    return 20.0 * (1.75 + (goal_diff - 3) * 0.1)

# ── Data loading & cleaning ───────────────────────────────────────────────────

def load_and_clean() -> pd.DataFrame:
    print(f"Yükleniyor: {INPUT}")
    df = pd.read_parquet(INPUT)
    print(f"  Ham kayıt: {len(df):,} maç × {df.shape[1]} sütun")

    # Tarih parse
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df = df.dropna(subset=["date"])

    # Sadece geçmiş maçlar (bugünden önce)
    now = pd.Timestamp.now(tz="UTC")
    df = df[df["date"] < now].copy()

    # Skor parse: "2-1", "0-0" formatı
    # Bazı kayıtlarda "(1-0)" yarı skor veya boşluk olabilir — regex ile temizle
    score_parsed = df["score"].str.extract(r"(\d+)\s*-\s*(\d+)")
    df["home_goals"] = pd.to_numeric(score_parsed[0], errors="coerce")
    df["away_goals"] = pd.to_numeric(score_parsed[1], errors="coerce")

    # Skoru olmayan (gelecek/iptal) maçları at
    before = len(df)
    df = df.dropna(subset=["home_goals", "away_goals"]).copy()
    print(f"  Skor filtresi: {before - len(df):,} kayıt atıldı")

    df["home_goals"] = df["home_goals"].astype(int)
    df["away_goals"] = df["away_goals"].astype(int)

    # Sezon tespiti: Temmuz ve sonrası = yeni sezon
    df["season"] = df["date"].apply(lambda d: d.year if d.month >= 7 else d.year - 1)

    df = df.sort_values("date").reset_index(drop=True)
    print(f"  Temiz maç sayısı: {len(df):,}")
    return df

# ── Feature builder ───────────────────────────────────────────────────────────

class FeatureBuilder:
    """
    Maçları kronolojik sırada işler; her maç için yalnızca o ana kadarki
    geçmişi kullanır (lookahead yok).
    """

    def __init__(self) -> None:
        self.elos:    dict[str, float] = {}
        self.seasons: dict[str, int]   = {}

        # Takım başına maç geçmişi
        # Entry: {date, gf, ga, is_home, pts}
        self.history: dict[str, list[dict]] = {}

        # H2H geçmişi: frozenset({home, away}) → list[{home, hg, ag, date}]
        self.h2h: dict[frozenset, list[dict]] = {}

    # ── ELO ──────────────────────────────────────────────────────────────────

    def _get_elo(self, team: str, season: int) -> float:
        if team not in self.elos:
            self.elos[team]    = BASE_RATING
            self.seasons[team] = season
        elif self.seasons[team] != season:
            # Sezon başı: ortalamaya dön
            self.elos[team]    = self.elos[team] * (1 - REVERT_FACTOR) + BASE_RATING * REVERT_FACTOR
            self.seasons[team] = season
        return self.elos[team]

    def _update_elo(self, home: str, away: str, hg: int, ag: int) -> None:
        elo_h = self.elos[home]
        elo_a = self.elos[away]
        K     = _k_factor(abs(hg - ag))
        exp_h = _expected(elo_h + HOME_ADV, elo_a)

        if hg > ag:   actual_h = 1.0
        elif hg < ag: actual_h = 0.0
        else:         actual_h = 0.5

        self.elos[home] = elo_h + K * (actual_h - exp_h)
        self.elos[away] = elo_a + K * ((1.0 - actual_h) - (1.0 - exp_h))

    # ── Rolling stats ─────────────────────────────────────────────────────────

    @staticmethod
    def _stats(entries: list[dict], n: int | None = None) -> dict:
        """
        n son maçı kullan (None = hepsi).
        Dönüş: gf_avg, ga_avg, pts_total, n_matches, draw_rate, consistency
        """
        if not entries:
            return {"gf_avg": 0.0, "ga_avg": 0.0, "pts_total": 0,
                    "n_matches": 0, "draw_rate": 0.0, "consistency": 0.0}
        h = entries if n is None else entries[-n:]
        pts   = [e["pts"] for e in h]
        gf    = [e["gf"]  for e in h]
        ga    = [e["ga"]  for e in h]
        draws = sum(1 for p in pts if p == 1)
        return {
            "gf_avg":     float(np.mean(gf)),
            "ga_avg":     float(np.mean(ga)),
            "pts_total":  int(sum(pts)),
            "n_matches":  len(h),
            "draw_rate":  draws / len(h),
            "consistency": float(np.std(pts)) if len(pts) > 1 else 0.0,
        }

    @staticmethod
    def _ppg(s: dict) -> float:
        n = s.get("n_matches", 0)
        return s["pts_total"] / n if n > 0 else 0.0

    # ── Poisson ───────────────────────────────────────────────────────────────

    @staticmethod
    def _poisson_features(h_rate: float, a_rate: float) -> dict:
        h_rate = max(h_rate, 0.01)
        a_rate = max(a_rate, 0.01)
        return {
            "pois_home_p0":        float(_poisson.pmf(0, h_rate)),
            "pois_home_p1":        float(_poisson.pmf(1, h_rate)),
            "pois_away_p0":        float(_poisson.pmf(0, a_rate)),
            "pois_away_p1":        float(_poisson.pmf(1, a_rate)),
            "pois_draw_prob":      float(sum(
                _poisson.pmf(g, h_rate) * _poisson.pmf(g, a_rate)
                for g in range(11)
            )),
            "expected_total_goals": h_rate + a_rate,
        }

    # ── Main process ──────────────────────────────────────────────────────────

    def process(self, row: pd.Series) -> dict:
        home   = str(row["team1"])
        away   = str(row["team2"])
        hg     = int(row["home_goals"])
        ag     = int(row["away_goals"])
        date   = row["date"]
        season = int(row["season"])

        # ELO maç öncesi (getirirken sezon dönüşümü de yapılır)
        elo_h = self._get_elo(home, season)
        elo_a = self._get_elo(away, season)

        # Geçmiş snapshot'lar (maç öncesi)
        h_hist      = self.history.get(home, [])
        a_hist      = self.history.get(away, [])
        h_home_hist = [e for e in h_hist if e["is_home"]]
        a_away_hist = [e for e in a_hist if not e["is_home"]]
        h2h_key     = frozenset({home, away})
        h2h_hist    = self.h2h.get(h2h_key, [])

        # Rolling stats
        h_all   = self._stats(h_hist)
        a_all   = self._stats(a_hist)
        h_last5 = self._stats(h_hist, 5)
        a_last5 = self._stats(a_hist, 5)
        h_last3 = self._stats(h_hist, 3)
        a_last3 = self._stats(a_hist, 3)
        h_last2 = self._stats(h_hist, 2)
        a_last2 = self._stats(a_hist, 2)
        h_home  = self._stats(h_home_hist)
        a_away  = self._stats(a_away_hist)

        # H2H (son 10 karşılaşma)
        h2h10          = h2h_hist[-10:]
        h2h_home_wins  = sum(1 for e in h2h10 if e["home"] == home and e["hg"] > e["ag"])
        h2h_away_wins  = sum(1 for e in h2h10 if e["home"] == home and e["hg"] < e["ag"])
        h2h_draws      = sum(1 for e in h2h10 if e["hg"] == e["ag"])
        h2h_home_goals = [e["hg"] for e in h2h10 if e["home"] == home]
        h2h_away_goals = [e["ag"] for e in h2h10 if e["home"] == home]
        n_h2h          = len(h2h10)

        # Poisson: son 5 maç gol ortası (yoksa genel ortama dön)
        h_rate = h_last5["gf_avg"] if h_last5["n_matches"] else h_all["gf_avg"] or 1.2
        a_rate = a_last5["gf_avg"] if a_last5["n_matches"] else a_all["gf_avg"] or 1.0
        pois   = self._poisson_features(h_rate, a_rate)

        # Dinlenme süresi
        h_dates  = [e["date"] for e in h_hist]
        a_dates  = [e["date"] for e in a_hist]
        h_rest   = min((date - max(h_dates)).days, 60) if h_dates else 30
        a_rest   = min((date - max(a_dates)).days, 60) if a_dates else 30

        # ── Feature dict ─────────────────────────────────────────────────────
        feat: dict = {
            "date":       date,
            "home_team":  home,
            "away_team":  away,
            "league":     row.get("league", ""),
            "sub_league": row.get("sub_league", ""),
            "season":     season,
            "home_goals": hg,
            "away_goals": ag,
            "target_class": 2 if hg > ag else (0 if hg < ag else 1),

            # ELO
            "home_elo_before": round(elo_h, 2),
            "away_elo_before": round(elo_a, 2),
            "elo_diff":        round(elo_h - elo_a, 2),
            "elo_diff_abs":    round(abs(elo_h - elo_a), 2),

            # PPG
            "home_ppg": round(self._ppg(h_all), 4),
            "away_ppg": round(self._ppg(a_all), 4),
            "ppg_diff": round(self._ppg(h_all) - self._ppg(a_all), 4),

            # GD per game
            "home_gd_per_game": round(h_all["gf_avg"] - h_all["ga_avg"], 4),
            "away_gd_per_game": round(a_all["gf_avg"] - a_all["ga_avg"], 4),

            # Form
            "home_form_last5":  h_last5["pts_total"],
            "away_form_last5":  a_last5["pts_total"],
            "home_form_last3":  h_last3["pts_total"],
            "away_form_last3":  a_last3["pts_total"],
            "home_form_last2":  h_last2["pts_total"],
            "away_form_last2":  a_last2["pts_total"],
            "home_consistency": round(h_last5["consistency"], 4),
            "away_consistency": round(a_last5["consistency"], 4),

            # Draw rates
            "home_draw_rate":     round(h_all["draw_rate"], 4),
            "away_draw_rate":     round(a_all["draw_rate"], 4),
            "combined_draw_rate": round((h_all["draw_rate"] + a_all["draw_rate"]) / 2, 4),

            # Goals & conceded (tüm geçmiş)
            "home_goals_per_game":    round(h_all["gf_avg"], 4),
            "away_goals_per_game":    round(a_all["gf_avg"], 4),
            "home_conceded_per_game": round(h_all["ga_avg"], 4),
            "away_conceded_per_game": round(a_all["ga_avg"], 4),

            # Goals son 5
            "home_avg_goals_last5":    round(h_last5["gf_avg"], 4),
            "away_avg_goals_last5":    round(a_last5["gf_avg"], 4),
            "home_avg_conceded_last5": round(h_last5["ga_avg"], 4),
            "away_avg_conceded_last5": round(a_last5["ga_avg"], 4),

            # Poisson
            **{k: round(v, 4) for k, v in pois.items()},

            # H2H
            "h2h_matches":       n_h2h,
            "h2h_home_wins":     h2h_home_wins,
            "h2h_away_wins":     h2h_away_wins,
            "h2h_draws":         h2h_draws,
            "h2h_home_win_rate": round(h2h_home_wins / n_h2h, 4) if n_h2h else 0.0,
            "h2h_draw_rate":     round(h2h_draws / n_h2h, 4) if n_h2h else 0.0,
            "h2h_home_goals_avg": round(float(np.mean(h2h_home_goals)), 4) if h2h_home_goals else 0.0,
            "h2h_away_goals_avg": round(float(np.mean(h2h_away_goals)), 4) if h2h_away_goals else 0.0,

            # Venue-specific stats
            "home_home_ppg":             round(self._ppg(h_home), 4),
            "home_home_gd_per_game":     round(h_home["gf_avg"] - h_home["ga_avg"], 4),
            "home_home_goals_per_game":  round(h_home["gf_avg"], 4),
            "home_home_conceded_per_game": round(h_home["ga_avg"], 4),
            "away_away_ppg":             round(self._ppg(a_away), 4),
            "away_away_gd_per_game":     round(a_away["gf_avg"] - a_away["ga_avg"], 4),
            "away_away_goals_per_game":  round(a_away["gf_avg"], 4),
            "away_away_conceded_per_game": round(a_away["ga_avg"], 4),
            "venue_ppg_diff":            round(self._ppg(h_home) - self._ppg(a_away), 4),

            # Dinlenme
            "home_days_rest": h_rest,
            "away_days_rest": a_rest,
            "rest_diff":      h_rest - a_rest,
        }

        # ── State güncelle (maç sonrası) ──────────────────────────────────────
        self._update_elo(home, away, hg, ag)

        def _pts(gf: int, ga: int) -> int:
            if gf > ga: return 3
            if gf < ga: return 0
            return 1

        for team, gf, ga, is_home in [(home, hg, ag, True), (away, ag, hg, False)]:
            self.history.setdefault(team, []).append(
                {"date": date, "gf": gf, "ga": ga, "is_home": is_home, "pts": _pts(gf, ga)}
            )

        self.h2h.setdefault(h2h_key, []).append(
            {"home": home, "hg": hg, "ag": ag, "date": date}
        )

        return feat


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    df = load_and_clean()

    builder = FeatureBuilder()
    records: list[dict] = []

    print("\nFeature hesaplanıyor...")
    total = len(df)
    for i, (_, row) in enumerate(df.iterrows()):
        records.append(builder.process(row))
        if (i + 1) % 5_000 == 0 or (i + 1) == total:
            print(f"  {i + 1:>6,} / {total:,}", end="\r")
    print()

    out = pd.DataFrame(records)
    print(f"\nDataset: {len(out):,} satır × {len(out.columns)} sütun")
    print("Target dağılımı:")
    counts = out["target_class"].value_counts().sort_index()
    labels = {0: "Deplasman Galibiyeti", 1: "Beraberlik", 2: "Ev Galibiyeti"}
    for cls, cnt in counts.items():
        print(f"  {labels[cls]:25s}: {cnt:,} ({cnt/len(out)*100:.1f}%)")

    print(f"\nLig dağılımı:\n{out['sub_league'].value_counts().head(15).to_string()}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUTPUT, index=False)
    print(f"\nKaydedildi → {OUTPUT}")


if __name__ == "__main__":
    main()
