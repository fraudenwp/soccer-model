"""Feature engineering utilities for match prediction."""

import pandas as pd
from fastapi import HTTPException


def points_from_goals(goals_for: int, goals_against: int) -> int:
    """Calculate points from match result (3 for win, 1 for draw, 0 for loss)."""
    if goals_for > goals_against:
        return 3
    elif goals_for == goals_against:
        return 1
    return 0


def build_rolling_stats(df_season: pd.DataFrame) -> dict[int, dict]:
    """
    Build rolling statistics from season match data.

    Replicates the rolling simulation from training_2.py.
    Iterates season matches in date order and accumulates per-team:
      - total points
      - total goals scored / conceded
      - games played
      - last 5 match points deque (for form)

    Returns a dict keyed by team_id with the CURRENT (post-all-played-matches)
    snapshot, which is exactly the pre-match state for the NEXT fixture.

    NOTE: This runs once at startup and is O(n_matches). With 180 matches it
    is effectively instantaneous (<10ms).
    """
    df = df_season.copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d %H-%M-%S")
    df = df.sort_values("date").reset_index(drop=True)

    team_stats: dict[int, dict] = {}

    for _, row in df.iterrows():
        home = int(row["home_id"])
        away = int(row["away_id"])

        # Skip unplayed fixtures (scores would be 0/NaN for future matches).
        if pd.isna(row["home_goals"]) or pd.isna(row["away_goals"]):
            continue

        for team_id in (home, away):
            if team_id not in team_stats:
                team_stats[team_id] = {
                    "points": 0,
                    "goals_scored": 0,
                    "goals_conceded": 0,
                    "played": 0,
                    "last_5_points": [],   # sliding window, max length 5
                }

        hg = int(row["home_goals"])
        ag = int(row["away_goals"])

        h_pts = points_from_goals(hg, ag)
        a_pts = points_from_goals(ag, hg)

        # Update home
        s = team_stats[home]
        s["points"]        += h_pts
        s["goals_scored"]  += hg
        s["goals_conceded"] += ag
        s["played"]        += 1
        s["last_5_points"].append(h_pts)
        if len(s["last_5_points"]) > 5:
            s["last_5_points"].pop(0)

        # Update away
        s = team_stats[away]
        s["points"]        += a_pts
        s["goals_scored"]  += ag
        s["goals_conceded"] += hg
        s["played"]        += 1
        s["last_5_points"].append(a_pts)
        if len(s["last_5_points"]) > 5:
            s["last_5_points"].pop(0)

    return team_stats


def assemble_features(
    home_team_id: int,
    away_team_id: int,
    elo_df: pd.DataFrame,
    rolling_stats: dict[int, dict],
    features: list[str],
) -> pd.DataFrame:
    """
    Assemble the 7-feature vector required by all four models.

    Raises HTTPException 404 if either team_id is not found in ELO data.
    Raises HTTPException 422 if either team has no rolling stats (no matches played).
    """

    # ── ELO lookup ────────────────────────────────────────────────────────────
    home_elo_row = elo_df[elo_df["team_id"] == home_team_id]
    away_elo_row = elo_df[elo_df["team_id"] == away_team_id]

    if home_elo_row.empty:
        raise HTTPException(
            status_code=404,
            detail=f"home_team_id {home_team_id} not found in ELO data."
        )
    if away_elo_row.empty:
        raise HTTPException(
            status_code=404,
            detail=f"away_team_id {away_team_id} not found in ELO data."
        )

    home_elo = float(home_elo_row["current_elo"].iloc[0])
    away_elo = float(away_elo_row["current_elo"].iloc[0])
    elo_diff = home_elo - away_elo

    # ── Rolling stats lookup ──────────────────────────────────────────────────
    def _get_stats(team_id: int, role: str) -> dict:
        if team_id not in rolling_stats:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"{role}_team_id {team_id} has no played matches in the "
                    "current season. Cannot compute rolling features."
                ),
            )
        return rolling_stats[team_id]

    home_stats = _get_stats(home_team_id, "home")
    away_stats = _get_stats(away_team_id, "away")

    # ── Feature computation ───────────────────────────────────────────────────
    h_played = max(home_stats["played"], 1)
    a_played = max(away_stats["played"], 1)

    home_ppg         = home_stats["points"] / h_played
    away_ppg         = away_stats["points"] / a_played
    home_gd_per_game = (home_stats["goals_scored"] - home_stats["goals_conceded"]) / h_played
    away_gd_per_game = (away_stats["goals_scored"] - away_stats["goals_conceded"]) / a_played
    home_form_last5  = float(sum(home_stats["last_5_points"]))
    away_form_last5  = float(sum(away_stats["last_5_points"]))

    feature_vector = {
        "elo_diff":         elo_diff,
        "home_ppg":         home_ppg,
        "away_ppg":         away_ppg,
        "home_gd_per_game": home_gd_per_game,
        "away_gd_per_game": away_gd_per_game,
        "home_form_last5":  home_form_last5,
        "away_form_last5":  away_form_last5,
    }

    return pd.DataFrame([feature_vector], columns=features)
