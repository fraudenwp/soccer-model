"""Daily match fetch + prediction task.

Fetches today's matches from mackolik livedata API, filters to teams that
exist in our ELO data, creates Match records, and runs predictions for each.

Can be triggered:
  - Nightly cron at 02:00 UTC (via taskiq-scheduler)
  - Via HTTP endpoint: POST /tasks/fetch-daily
"""

import asyncio
import json
import logging
from datetime import datetime, timedelta

import httpx
from sqlmodel import select

from app.config import MACKOLIK_TEAMS_PATH
from app.db.models import Analysis, Match, Prediction
from app.db.session import _AsyncSession
from app.routes.analyze import _build_prompt, _extract_text
from app.services.openrouter import complete
from app.services.prediction import predict_match
from app.state import state
from app.tasks.broker import broker

_LLM_MODEL = "qwen/qwen3.6-plus-preview:free"
_LLM_SYSTEM_PROMPT = "Sen profesyonel bir futbol bahis analistisin. Yalnızca geçerli JSON ile yanıt ver, markdown veya açıklama ekleme."

logger = logging.getLogger(__name__)

MACKOLIK_URL = "https://vd.mackolik.com/livedata?date={date}"

# mackolik status codes
_STATUS_SCHEDULED = 0
_STATUS_LIVE = 1
_STATUS_FINISHED = 2


def _parse_match(raw: list) -> dict:
    """Extract fields from mackolik match array (from 'm' key).

    'm' array layout:
      0  match_id
      1  home_team_id
      2  home_team_name
      3  away_team_id
      4  away_team_name
      5  home_score
     16  time_str  "HH:MM"
     17  status    0=scheduled, 1=live, 2=finished
     -2  league info array  [league_id, league_name, ...]
    """
    league_info = raw[-2] if isinstance(raw[-2], list) else []
    return {
        "source_id": raw[0],
        "league_name": league_info[1] if len(league_info) > 1 else "",
        "home_team_id": raw[1],
        "home_team_name": raw[2],
        "away_team_id": raw[3],
        "away_team_name": raw[4],
        "time_str": raw[16],   # "HH:MM"
        "status": raw[17],     # 0=scheduled, 1=live, 2=finished
    }


@broker.task(schedule=[{"cron": "0 2 * * *"}])
async def fetch_and_predict_daily(date_str: str | None = None) -> dict:
    """
    Fetch matches for `date_str` (DD/MM/YYYY) or today if None.
    For each match where both teams are in our ELO data:
      1. Create a Match record (skips if already exists for that home+away+day)
      2. Run the prediction model and save a Prediction record

    Returns a summary dict: {processed, skipped, errors, date}.
    """
    target_date = date_str or datetime.utcnow().strftime("%d/%m/%Y")
    logger.info("fetch_and_predict_daily started for %s", target_date)

    # ── Fetch from mackolik ───────────────────────────────────────────────────
    url = MACKOLIK_URL.format(date=target_date)
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            raw_matches = resp.json().get("m", [])
    except Exception as exc:
        logger.error("Failed to fetch mackolik data for %s: %s", target_date, exc)
        raise

    logger.info("Fetched %d raw matches from mackolik for %s", len(raw_matches), target_date)

    # ── Prepare lookup data ───────────────────────────────────────────────────
    # Lazy-load: worker process may not have models loaded yet via startup event
    if state.get("elo_df") is None:
        from app.startup import load_app_state
        logger.info("Worker: state not loaded, loading now...")
        load_app_state()

    elo_df = state.get("elo_df")
    available_ids: set[int] = set(elo_df["team_id"].tolist())

    # Build name → ELO-id mapping from mackolik_teams.json.
    # Livedata uses its own numeric IDs; our ELO data uses the IDs from
    # mackolik_teams.json. We resolve by matching team names.
    name_to_elo_id: dict[str, int] = {}
    if MACKOLIK_TEAMS_PATH.exists():
        with open(MACKOLIK_TEAMS_PATH, encoding="utf-8") as f:
            mac_teams = json.load(f)
        for t in mac_teams:
            if t["id"] in available_ids:
                name_to_elo_id[t["name"]] = t["id"]
    logger.info("Name→ELO mapping built: %d teams", len(name_to_elo_id))

    # Day boundaries for duplicate check
    day_start = datetime.strptime(target_date, "%d/%m/%Y")
    day_end = day_start + timedelta(days=1)

    stats = {"processed": 0, "skipped": 0, "errors": 0, "date": target_date}
    _no_elo_logged = False  # log once per run to avoid spam

    # ── Process matches ───────────────────────────────────────────────────────
    async with _AsyncSession() as session:
        for raw in raw_matches:
            try:
                m = _parse_match(raw)
            except (IndexError, KeyError) as exc:
                logger.warning("Malformed match array: %s", exc)
                stats["skipped"] += 1
                continue

            # Resolve livedata team names → ELO IDs via name mapping
            home_id: int | None = name_to_elo_id.get(m["home_team_name"])
            away_id: int | None = name_to_elo_id.get(m["away_team_name"])

            # Skip matches we can't predict (teams not in ELO data)
            if home_id is None or away_id is None:
                if not _no_elo_logged:
                    logger.info(
                        "Skip (no ELO) sample: %s → %s, %s → %s — mapping has %d teams",
                        m["home_team_name"], home_id,
                        m["away_team_name"], away_id,
                        len(name_to_elo_id),
                    )
                    _no_elo_logged = True
                stats["skipped"] += 1
                continue

            # Skip finished matches (we only want scheduled/live)
            if m["status"] == _STATUS_FINISHED:
                logger.debug(
                    "Skip (finished): %s vs %s",
                    m["home_team_name"], m["away_team_name"],
                )
                stats["skipped"] += 1
                continue

            # Deduplicate: skip if match already saved for this day
            existing = await session.execute(
                select(Match).where(
                    Match.home_team_id == home_id,
                    Match.away_team_id == away_id,
                    Match.match_date >= day_start,
                    Match.match_date < day_end,
                )
            )
            if existing.scalars().first():
                logger.debug(
                    "Skip (duplicate): %s vs %s already in DB",
                    m["home_team_name"], m["away_team_name"],
                )
                stats["skipped"] += 1
                continue

            # Parse match time
            try:
                hh, mm = m["time_str"].split(":")
                match_dt = day_start.replace(hour=int(hh), minute=int(mm))
            except Exception:
                match_dt = day_start

            # Use a savepoint so a partial failure rolls back only this match.
            # Only matches that have prediction + LLM analysis will be committed.
            async with session.begin_nested() as sp:
                try:
                    # Create Match record
                    match = Match(
                        home_team_id=home_id,
                        away_team_id=away_id,
                        home_team_name=m["home_team_name"],
                        away_team_name=m["away_team_name"],
                        match_date=match_dt,
                        league=m["league_name"],
                        status="scheduled",
                    )
                    session.add(match)
                    await session.flush()  # get match.id

                    # Run prediction (CPU-bound → thread pool)
                    pred_resp = await asyncio.to_thread(predict_match, home_id, away_id)
                    prediction = Prediction(
                        match_id=match.id,
                        p_home_win=pred_resp.p_home_win,
                        p_draw=pred_resp.p_draw,
                        p_away_win=pred_resp.p_away_win,
                        home_goals=pred_resp.home_goals,
                        away_goals=pred_resp.away_goals,
                        p_over_2_5=pred_resp.p_over_2_5,
                        features_used=pred_resp.features_used,
                    )
                    session.add(prediction)
                    await session.flush()  # get prediction.id
                    logger.info(
                        "Predicted %s vs %s → home=%.0f%% draw=%.0f%% away=%.0f%%",
                        m["home_team_name"], m["away_team_name"],
                        pred_resp.p_home_win * 100,
                        pred_resp.p_draw * 100,
                        pred_resp.p_away_win * 100,
                    )

                    # Run LLM analysis
                    prompt = _build_prompt(m["home_team_name"], m["away_team_name"], pred_resp.model_dump())
                    llm_response = await complete(
                        model=_LLM_MODEL,
                        prompt=prompt,
                        system_prompt=_LLM_SYSTEM_PROMPT,
                        max_tokens=2048,
                        temperature=0.3,
                    )
                    raw_text = _extract_text(llm_response).strip()
                    if raw_text.startswith("```"):
                        raw_text = raw_text.split("```")[1]
                        if raw_text.startswith("json"):
                            raw_text = raw_text[4:]
                    llm_data = json.loads(raw_text.strip())
                    fp = llm_data.get("final_pick", {})
                    analysis = Analysis(
                        match_id=match.id,
                        prediction_id=prediction.id,
                        llm_model=_LLM_MODEL,
                        bets=llm_data.get("bets", []),
                        final_pick_market=fp.get("market"),
                        final_pick_pick=fp.get("pick"),
                        final_pick_recommended=fp.get("recommended", True),
                        final_pick_reasoning=fp.get("reasoning", ""),
                        summary=llm_data.get("summary", ""),
                    )
                    session.add(analysis)
                    stats["processed"] += 1
                    logger.info(
                        "Analyzed %s vs %s → final_pick=%s %s",
                        m["home_team_name"], m["away_team_name"],
                        fp.get("market"), fp.get("pick"),
                    )
                except Exception as exc:
                    logger.error(
                        "Skipping %s vs %s (prediction or LLM failed): %s",
                        m["home_team_name"], m["away_team_name"], exc,
                    )
                    stats["errors"] += 1
                    await sp.rollback()

        await session.commit()

    logger.info(
        "fetch_and_predict_daily finished for %s — processed=%d skipped=%d errors=%d",
        target_date, stats["processed"], stats["skipped"], stats["errors"],
    )
    return stats
