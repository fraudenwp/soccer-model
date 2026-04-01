"""Shared model + data initialization.

Called by both:
  - FastAPI lifespan (app/main.py)
  - TaskIQ worker startup event (app/tasks/broker.py)

This keeps them in sync — any change here applies to both.
"""

import json
import logging

import pandas as pd

from app.config import (
    ELO_PATH, LEAGUE_OFFSETS_PATH, MACKOLIK_ELO_PATH, MACKOLIK_HISTORY_PATH,
    MACKOLIK_SEASON_PATH, MACKOLIK_TEAMS_PATH, MODELS_DIR, SEASON_PATH,
    SEASONS_DIR, TEAMS_PATH,
)
from app.state import state
from app.utils.features import build_h2h_history, build_rolling_stats
from app.utils.loaders import (
    load_all_seasons, load_elo_data, load_models, load_season_data,
    load_teams_registry,
)

logger = logging.getLogger(__name__)


def load_app_state() -> None:
    """Load all models and data into the global state dict (synchronous)."""

    missing = [p for p in (MODELS_DIR, ELO_PATH, SEASON_PATH, SEASONS_DIR, TEAMS_PATH) if not p.exists()]
    if missing:
        raise RuntimeError(f"Required paths missing: {[str(p) for p in missing]}")

    # ── Models ────────────────────────────────────────────────────────────────
    state.update(load_models(MODELS_DIR))

    # ── Süper Lig (Sportmonks) ────────────────────────────────────────────────
    elo_df = load_elo_data(ELO_PATH)
    season_df = load_season_data(SEASON_PATH)
    past_seasons = load_all_seasons(SEASONS_DIR)
    rolling_stats = build_rolling_stats(season_df)
    h2h_history = build_h2h_history(past_seasons + [season_df])

    # ── Mackolik (multi-league) ───────────────────────────────────────────────
    if MACKOLIK_ELO_PATH.exists():
        mac_elo = pd.read_parquet(MACKOLIK_ELO_PATH)
        existing_ids = set(elo_df["team_id"].tolist())
        mac_elo_new = mac_elo[~mac_elo["team_id"].isin(existing_ids)]
        elo_df = pd.concat([elo_df, mac_elo_new], ignore_index=True)
        logger.info("Mackolik ELO merged: %d yeni takım.", len(mac_elo_new))

    if MACKOLIK_SEASON_PATH.exists():
        mac_season = pd.read_parquet(MACKOLIK_SEASON_PATH)
        mac_rolling = build_rolling_stats(mac_season)
        for tid, stats in mac_rolling.items():
            if tid not in rolling_stats:
                rolling_stats[tid] = stats
        logger.info("Mackolik rolling stats merged: %d yeni takım.", len(mac_rolling))

    if MACKOLIK_HISTORY_PATH.exists():
        mac_history_df = pd.read_parquet(MACKOLIK_HISTORY_PATH)
        mac_h2h = build_h2h_history([mac_history_df])
        for key, matches in mac_h2h.items():
            if key not in h2h_history:
                h2h_history[key] = matches
        logger.info("Mackolik H2H merged: %d yeni pair.", len(mac_h2h))

    # ── Team registry ─────────────────────────────────────────────────────────
    sportmonks_elo_df = load_elo_data(ELO_PATH)
    team_registry = load_teams_registry(TEAMS_PATH, sportmonks_elo_df)

    if MACKOLIK_TEAMS_PATH.exists():
        with open(MACKOLIK_TEAMS_PATH, encoding="utf-8") as f:
            mac_teams = json.load(f)
        existing_reg_ids = {t["team_id"] for t in team_registry}
        mac_in_rolling = set(rolling_stats.keys())
        for t in mac_teams:
            if t["id"] not in existing_reg_ids and t["id"] in mac_in_rolling:
                team_registry.append({"team_id": t["id"], "name": t["name"]})

    # ── League ELO offsets ────────────────────────────────────────────────────
    team_league_offsets: dict[int, float] = {}
    if LEAGUE_OFFSETS_PATH.exists() and MACKOLIK_TEAMS_PATH.exists():
        with open(LEAGUE_OFFSETS_PATH, encoding="utf-8") as f:
            league_offsets: dict[str, float] = json.load(f)
        with open(MACKOLIK_TEAMS_PATH, encoding="utf-8") as f:
            mac_teams_full = json.load(f)
        for t in mac_teams_full:
            team_league_offsets[t["id"]] = league_offsets.get(t.get("league", ""), 0.0)
        logger.info(
            "League ELO offsets loaded: %d teams, range %.0f–%.0f",
            len(team_league_offsets),
            min(team_league_offsets.values()),
            max(team_league_offsets.values()),
        )

    state["elo_df"] = elo_df
    state["rolling_stats"] = rolling_stats
    state["h2h_history"] = h2h_history
    state["team_registry"] = team_registry
    state["team_league_offsets"] = team_league_offsets

    logger.info(
        "State loaded: %d teams, %d rolling stats, %d H2H pairs.",
        len(team_registry), len(rolling_stats), len(h2h_history),
    )
