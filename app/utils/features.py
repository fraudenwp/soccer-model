"""Feature engineering utilities for match prediction."""

import numpy as np
import pandas as pd
from fastapi import HTTPException
from scipy.stats import poisson


H2H_WINDOW = 10  # Son 10 karsilasmayi tut


def points_from_goals(goals_for: int, goals_against: int) -> int:
    """Calculate points from match result (3 for win, 1 for draw, 0 for loss)."""
    if goals_for > goals_against:
        return 3
    elif goals_for == goals_against:
        return 1
    return 0


def get_h2h_key(team_a: int, team_b: int) -> tuple[int, int]:
    """Sorted key - same key regardless of home/away."""
    return (min(team_a, team_b), max(team_a, team_b))


def compute_h2h_features(home: int, away: int, h2h_history: dict) -> dict:
    """Compute pre-match H2H statistics. Mirrors training_2.py exactly."""
    key = get_h2h_key(home, away)
    matches = h2h_history.get(key, [])

    if not matches:
        return {
            "h2h_matches": 0,
            "h2h_home_wins": 0,
            "h2h_away_wins": 0,
            "h2h_draws": 0,
            "h2h_home_win_rate": 0.0,
            "h2h_draw_rate": 0.0,
            "h2h_home_goals_avg": 0.0,
            "h2h_away_goals_avg": 0.0,
        }

    n = len(matches)
    home_wins = 0
    away_wins = 0
    draws = 0
    home_goals_total = 0
    away_goals_total = 0

    for m in matches:
        if m["home"] == home:
            hg, ag = m["hg"], m["ag"]
            home_goals_total += hg
            away_goals_total += ag
        else:
            hg, ag = m["ag"], m["hg"]
            home_goals_total += hg
            away_goals_total += ag

        if hg > ag:
            home_wins += 1
        elif hg < ag:
            away_wins += 1
        else:
            draws += 1

    return {
        "h2h_matches": n,
        "h2h_home_wins": home_wins,
        "h2h_away_wins": away_wins,
        "h2h_draws": draws,
        "h2h_home_win_rate": home_wins / n,
        "h2h_draw_rate": draws / n,
        "h2h_home_goals_avg": home_goals_total / n,
        "h2h_away_goals_avg": away_goals_total / n,
    }


def build_h2h_history(season_dfs: list[pd.DataFrame]) -> dict:
    """
    Build H2H history from all historical season data.
    Processes seasons in order, accumulating cross-season H2H records.
    """
    h2h_history: dict = {}

    for df_season in season_dfs:
        df = df_season.copy()
        df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d %H-%M-%S")
        df = df.sort_values("date").reset_index(drop=True)

        for _, row in df.iterrows():
            if pd.isna(row["home_goals"]) or pd.isna(row["away_goals"]):
                continue

            home = int(row["home_id"])
            away = int(row["away_id"])
            hg = int(row["home_goals"])
            ag = int(row["away_goals"])

            key = get_h2h_key(home, away)
            if key not in h2h_history:
                h2h_history[key] = []
            h2h_history[key].append({"home": home, "away": away, "hg": hg, "ag": ag})
            if len(h2h_history[key]) > H2H_WINDOW:
                h2h_history[key].pop(0)

    return h2h_history


def build_rolling_stats(df_season: pd.DataFrame) -> dict[int, dict]:
    """
    Build rolling statistics from season match data.

    Replicates the rolling simulation from training_2.py.
    Iterates season matches in date order and accumulates per-team stats.

    Returns a dict keyed by team_id with the CURRENT (post-all-played-matches)
    snapshot, which is exactly the pre-match state for the NEXT fixture.
    """
    df = df_season.copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d %H-%M-%S")
    df = df.sort_values("date").reset_index(drop=True)

    team_stats: dict[int, dict] = {}

    for _, row in df.iterrows():
        home = int(row["home_id"])
        away = int(row["away_id"])

        if pd.isna(row["home_goals"]) or pd.isna(row["away_goals"]):
            continue

        for team_id in (home, away):
            if team_id not in team_stats:
                team_stats[team_id] = {
                    "points": 0,
                    "goals_scored": 0,
                    "goals_conceded": 0,
                    "played": 0,
                    "last_5_points": [],
                    "draw_count": 0,
                    "clean_sheets": 0,
                    "goals_scored_last5": [],
                    "goals_conceded_last5": [],
                    # Phase 2: Venue-specific stats
                    "home_played": 0,
                    "home_points": 0,
                    "home_goals_scored": 0,
                    "home_goals_conceded": 0,
                    "away_played": 0,
                    "away_points": 0,
                    "away_goals_scored": 0,
                    "away_goals_conceded": 0,
                    # Phase 2: Fixture congestion
                    "last_match_date": None,
                }

        hg = int(row["home_goals"])
        ag = int(row["away_goals"])

        h_pts = points_from_goals(hg, ag)
        a_pts = points_from_goals(ag, hg)

        # Draw count
        if hg == ag:
            team_stats[home]["draw_count"] += 1
            team_stats[away]["draw_count"] += 1

        # Clean sheets
        if ag == 0:
            team_stats[home]["clean_sheets"] += 1
        if hg == 0:
            team_stats[away]["clean_sheets"] += 1

        # Update home
        s = team_stats[home]
        s["points"] += h_pts
        s["goals_scored"] += hg
        s["goals_conceded"] += ag
        s["played"] += 1
        s["last_5_points"].append(h_pts)
        if len(s["last_5_points"]) > 5:
            s["last_5_points"].pop(0)
        s["goals_scored_last5"].append(hg)
        s["goals_conceded_last5"].append(ag)
        if len(s["goals_scored_last5"]) > 5:
            s["goals_scored_last5"].pop(0)
        if len(s["goals_conceded_last5"]) > 5:
            s["goals_conceded_last5"].pop(0)
        # Phase 2: Venue-specific
        s["home_played"] += 1
        s["home_points"] += h_pts
        s["home_goals_scored"] += hg
        s["home_goals_conceded"] += ag
        # Phase 2: Last match date
        match_date = pd.to_datetime(row["date"], format="%Y-%m-%d %H-%M-%S") if isinstance(row["date"], str) else row["date"]
        s["last_match_date"] = match_date

        # Update away
        s = team_stats[away]
        s["points"] += a_pts
        s["goals_scored"] += ag
        s["goals_conceded"] += hg
        s["played"] += 1
        s["last_5_points"].append(a_pts)
        if len(s["last_5_points"]) > 5:
            s["last_5_points"].pop(0)
        s["goals_scored_last5"].append(ag)
        s["goals_conceded_last5"].append(hg)
        if len(s["goals_scored_last5"]) > 5:
            s["goals_scored_last5"].pop(0)
        if len(s["goals_conceded_last5"]) > 5:
            s["goals_conceded_last5"].pop(0)
        # Phase 2: Venue-specific
        s["away_played"] += 1
        s["away_points"] += a_pts
        s["away_goals_scored"] += ag
        s["away_goals_conceded"] += hg
        # Phase 2: Last match date
        s["last_match_date"] = match_date

    return team_stats


def _compute_team_features(stats: dict, prefix: str) -> dict:
    """Compute all features for a single team."""
    played = max(stats["played"], 1)
    last5 = stats["last_5_points"]
    gs_last5 = stats["goals_scored_last5"]
    gc_last5 = stats["goals_conceded_last5"]

    ppg = stats["points"] / played
    gd_per_game = (stats["goals_scored"] - stats["goals_conceded"]) / played
    form_last5 = float(sum(last5))
    form_last3 = float(sum(last5[-3:])) if len(last5) >= 3 else float(sum(last5))
    form_last2 = float(sum(last5[-2:])) if len(last5) >= 2 else float(sum(last5))
    consistency = float(np.std(last5)) if len(last5) >= 2 else 0.0
    draw_rate = stats["draw_count"] / played
    goals_per_game = stats["goals_scored"] / played
    conceded_per_game = stats["goals_conceded"] / played
    avg_goals_last5 = float(np.mean(gs_last5)) if gs_last5 else 0.0
    avg_conceded_last5 = float(np.mean(gc_last5)) if gc_last5 else 0.0

    result = {
        f"{prefix}_ppg": ppg,
        f"{prefix}_gd_per_game": gd_per_game,
        f"{prefix}_form_last5": form_last5,
        f"{prefix}_form_last3": form_last3,
        f"{prefix}_form_last2": form_last2,
        f"{prefix}_consistency": consistency,
        f"{prefix}_draw_rate": draw_rate,
        f"{prefix}_clean_sheets": float(stats["clean_sheets"]),
        f"{prefix}_goals_per_game": goals_per_game,
        f"{prefix}_conceded_per_game": conceded_per_game,
        f"{prefix}_avg_goals_last5": avg_goals_last5,
        f"{prefix}_avg_conceded_last5": avg_conceded_last5,
    }

    # Phase 2: Venue-specific features
    if prefix == "home":
        hp = max(stats.get("home_played", 0), 1)
        result["home_home_ppg"] = stats.get("home_points", 0) / hp
        result["home_home_gd_per_game"] = (stats.get("home_goals_scored", 0) - stats.get("home_goals_conceded", 0)) / hp
        result["home_home_goals_per_game"] = stats.get("home_goals_scored", 0) / hp
        result["home_home_conceded_per_game"] = stats.get("home_goals_conceded", 0) / hp
    elif prefix == "away":
        ap = max(stats.get("away_played", 0), 1)
        result["away_away_ppg"] = stats.get("away_points", 0) / ap
        result["away_away_gd_per_game"] = (stats.get("away_goals_scored", 0) - stats.get("away_goals_conceded", 0)) / ap
        result["away_away_goals_per_game"] = stats.get("away_goals_scored", 0) / ap
        result["away_away_conceded_per_game"] = stats.get("away_goals_conceded", 0) / ap

    return result


def _days_since_last(stats: dict) -> float:
    """Calculate days since last match. Returns 14 if no previous match recorded."""
    last = stats.get("last_match_date")
    if last is None:
        return 14.0
    from datetime import datetime
    now = datetime.now()
    return max((now - pd.Timestamp(last)).days, 1)


def assemble_features(
    home_team_id: int,
    away_team_id: int,
    elo_df: pd.DataFrame,
    rolling_stats: dict[int, dict],
    h2h_history: dict,
    features: list[str],
    team_league_offsets: dict[int, float] | None = None,
) -> pd.DataFrame:
    """
    Assemble the feature vector required by all four models.
    Mirrors training_2.py feature engineering exactly.

    team_league_offsets: optional dict[team_id -> ELO offset] based on league
    strength (UEFA coefficients). Corrects for cross-league ELO incompatibility.
    """

    # -- ELO lookup --
    home_elo_row = elo_df[elo_df["team_id"] == home_team_id]
    away_elo_row = elo_df[elo_df["team_id"] == away_team_id]

    if home_elo_row.empty:
        raise HTTPException(status_code=404, detail=f"home_team_id {home_team_id} not found in ELO data.")
    if away_elo_row.empty:
        raise HTTPException(status_code=404, detail=f"away_team_id {away_team_id} not found in ELO data.")

    home_elo = float(home_elo_row["current_elo"].iloc[0])
    away_elo = float(away_elo_row["current_elo"].iloc[0])

    # Apply cross-league strength correction if provided
    if team_league_offsets:
        home_elo += team_league_offsets.get(home_team_id, 0.0)
        away_elo += team_league_offsets.get(away_team_id, 0.0)

    elo_diff = home_elo - away_elo

    # -- Rolling stats lookup --
    def _get_stats(team_id: int, role: str) -> dict:
        if team_id not in rolling_stats:
            raise HTTPException(
                status_code=422,
                detail=f"{role}_team_id {team_id} has no played matches in the current season.",
            )
        return rolling_stats[team_id]

    home_stats = _get_stats(home_team_id, "home")
    away_stats = _get_stats(away_team_id, "away")

    # -- Feature computation --
    home_feats = _compute_team_features(home_stats, "home")
    away_feats = _compute_team_features(away_stats, "away")

    # Poisson features
    home_exp = max(home_feats["home_avg_goals_last5"], 0.1)
    away_exp = max(away_feats["away_avg_goals_last5"], 0.1)

    pois_draw = sum(
        poisson.pmf(k, home_exp) * poisson.pmf(k, away_exp) for k in range(4)
    )

    # H2H features
    h2h_feats = compute_h2h_features(home_team_id, away_team_id, h2h_history)

    feature_vector = {
        "elo_diff": elo_diff,
        "elo_diff_abs": abs(elo_diff),
        "ppg_diff": home_feats["home_ppg"] - away_feats["away_ppg"],
        **home_feats,
        **away_feats,
        "combined_draw_rate": (home_feats["home_draw_rate"] + away_feats["away_draw_rate"]) / 2,
        "pois_home_p0": poisson.pmf(0, home_exp),
        "pois_away_p0": poisson.pmf(0, away_exp),
        "pois_home_p1": poisson.pmf(1, home_exp),
        "pois_away_p1": poisson.pmf(1, away_exp),
        "pois_draw_prob": float(pois_draw),
        "expected_total_goals": home_exp + away_exp,
        **h2h_feats,
        # Phase 2: Venue PPG diff
        "venue_ppg_diff": home_feats.get("home_home_ppg", 0.0) - away_feats.get("away_away_ppg", 0.0),
        # Phase 2: Fixture congestion (days since last match)
        "home_days_rest": _days_since_last(home_stats),
        "away_days_rest": _days_since_last(away_stats),
        "rest_diff": _days_since_last(home_stats) - _days_since_last(away_stats),
    }

    return pd.DataFrame([feature_vector], columns=features)
