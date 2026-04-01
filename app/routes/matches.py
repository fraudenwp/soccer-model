"""Match management routes — create matches, run predictions, record results."""

import asyncio
import json
import logging
import time

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import delete as sa_delete
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.db.models import Analysis, Match, Prediction
from app.db.session import get_session
from app.models.schemas import (
    AnalysisRecord,
    BetRecommendation,
    BulkDeleteRequest,
    BulkDeleteResponse,
    DeleteMatchResponse,
    MatchCreate,
    MatchDetail,
    MatchListItem,
    MatchResultUpdate,
    PredictionRecord,
)
from app.routes.analyze import _SYSTEM_PROMPT, _build_prompt, _extract_text
from app.services.openrouter import complete
from app.services.prediction import predict_match
from app.state import state

router = APIRouter(prefix="/matches", tags=["Matches"])
logger = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _resolve_team_name(team_id: int) -> str:
    registry: list[dict] = state.get("team_registry", [])
    for entry in registry:
        if entry["team_id"] == team_id:
            return entry["name"].replace("_", " ").title()
    return f"Team {team_id}"


def _predicted_result(p_home: float, p_draw: float, p_away: float) -> str:
    """Return the model's top-pick result label."""
    mx = max(p_home, p_draw, p_away)
    if mx == p_home:
        return "home"
    if mx == p_draw:
        return "draw"
    return "away"


def _to_prediction_record(pred: Prediction) -> PredictionRecord:
    return PredictionRecord(
        id=pred.id,
        p_home_win=pred.p_home_win,
        p_draw=pred.p_draw,
        p_away_win=pred.p_away_win,
        home_goals=pred.home_goals,
        away_goals=pred.away_goals,
        p_over_2_5=pred.p_over_2_5,
        is_correct=pred.is_correct,
        created_at=pred.created_at,
    )


def _to_analysis_record(an: Analysis) -> AnalysisRecord:
    raw_bets = an.bets or []
    bets = [BetRecommendation(**b) for b in raw_bets]
    return AnalysisRecord(
        id=an.id,
        prediction_id=an.prediction_id,
        llm_model=an.llm_model,
        bets=bets,
        final_pick_market=an.final_pick_market,
        final_pick_pick=an.final_pick_pick,
        final_pick_recommended=an.final_pick_recommended,
        final_pick_reasoning=an.final_pick_reasoning,
        summary=an.summary,
        created_at=an.created_at,
    )


async def _get_match_or_404(match_id: int, session: AsyncSession) -> Match:
    match = await session.get(Match, match_id)
    if not match:
        raise HTTPException(status_code=404, detail=f"Match {match_id} not found.")
    return match


async def _fetch_predictions(match_id: int, session: AsyncSession) -> list[Prediction]:
    result = await session.execute(
        select(Prediction)
        .where(Prediction.match_id == match_id)
        .order_by(Prediction.created_at.desc())
    )
    return list(result.scalars().all())


async def _fetch_analyses(match_id: int, session: AsyncSession) -> list[Analysis]:
    result = await session.execute(
        select(Analysis)
        .where(Analysis.match_id == match_id)
        .order_by(Analysis.created_at.desc())
    )
    return list(result.scalars().all())


def _to_match_detail(
    match: Match,
    predictions: list[Prediction],
    analyses: list[Analysis],
) -> MatchDetail:
    return MatchDetail(
        id=match.id,
        home_team_id=match.home_team_id,
        away_team_id=match.away_team_id,
        home_team_name=match.home_team_name,
        away_team_name=match.away_team_name,
        match_date=match.match_date,
        league=match.league,
        status=match.status,
        home_score=match.home_score,
        away_score=match.away_score,
        actual_result=match.actual_result,
        predictions=[_to_prediction_record(p) for p in predictions],
        analyses=[_to_analysis_record(a) for a in analyses],
        created_at=match.created_at,
    )


# ── Routes ────────────────────────────────────────────────────────────────────

@router.post("", response_model=MatchDetail, status_code=201)
async def create_match(
    body: MatchCreate,
    session: AsyncSession = Depends(get_session),
) -> MatchDetail:
    """Create a new match entry."""
    if body.home_team_id == body.away_team_id:
        raise HTTPException(status_code=400, detail="home_team_id and away_team_id must be different.")
    match = Match(
        home_team_id=body.home_team_id,
        away_team_id=body.away_team_id,
        home_team_name=_resolve_team_name(body.home_team_id),
        away_team_name=_resolve_team_name(body.away_team_id),
        match_date=body.match_date,
        league=body.league,
    )
    session.add(match)
    await session.commit()
    await session.refresh(match)
    return _to_match_detail(match, [], [])


@router.get("", response_model=list[MatchListItem])
async def list_matches(
    session: AsyncSession = Depends(get_session),
) -> list[MatchListItem]:
    """List all matches, newest first, each with a latest-prediction summary."""
    result = await session.execute(select(Match).order_by(Match.created_at.desc()))
    matches = list(result.scalars().all())

    items: list[MatchListItem] = []
    for match in matches:
        preds = await _fetch_predictions(match.id, session)
        analyses = await _fetch_analyses(match.id, session)
        latest_pred = _to_prediction_record(preds[0]) if preds else None
        latest_analysis = _to_analysis_record(analyses[0]) if analyses else None
        items.append(
            MatchListItem(
                id=match.id,
                home_team_id=match.home_team_id,
                away_team_id=match.away_team_id,
                home_team_name=match.home_team_name,
                away_team_name=match.away_team_name,
                match_date=match.match_date,
                league=match.league,
                status=match.status,
                home_score=match.home_score,
                away_score=match.away_score,
                actual_result=match.actual_result,
                prediction_count=len(preds),
                latest_prediction=latest_pred,
                latest_analysis=latest_analysis,
                created_at=match.created_at,
            )
        )
    return items


@router.get("/{match_id}", response_model=MatchDetail)
async def get_match(
    match_id: int,
    session: AsyncSession = Depends(get_session),
) -> MatchDetail:
    """Get a single match with all its predictions and analyses."""
    match = await _get_match_or_404(match_id, session)
    preds = await _fetch_predictions(match_id, session)
    analyses = await _fetch_analyses(match_id, session)
    return _to_match_detail(match, preds, analyses)


@router.patch("/{match_id}/result", response_model=MatchDetail)
async def set_result(
    match_id: int,
    body: MatchResultUpdate,
    session: AsyncSession = Depends(get_session),
) -> MatchDetail:
    """
    Record the actual match result.
    Automatically marks the match as finished and updates is_correct
    on every prediction for this match.
    """
    match = await _get_match_or_404(match_id, session)

    actual_result = (
        "home" if body.home_score > body.away_score
        else "draw" if body.home_score == body.away_score
        else "away"
    )

    match.home_score = body.home_score
    match.away_score = body.away_score
    match.actual_result = actual_result
    match.status = "finished"
    session.add(match)

    # Update is_correct on all predictions
    preds = await _fetch_predictions(match_id, session)
    for pred in preds:
        top = _predicted_result(pred.p_home_win, pred.p_draw, pred.p_away_win)
        pred.is_correct = top == actual_result
        session.add(pred)

    await session.commit()
    await session.refresh(match)

    analyses = await _fetch_analyses(match_id, session)
    return _to_match_detail(match, preds, analyses)


@router.post("/{match_id}/predict", response_model=PredictionRecord, status_code=201)
async def predict_for_match(
    match_id: int,
    session: AsyncSession = Depends(get_session),
) -> PredictionRecord:
    """Run the prediction model for this match and save the result."""
    match = await _get_match_or_404(match_id, session)
    t0 = time.monotonic()

    try:
        pred_resp = await asyncio.to_thread(
            predict_match, match.home_team_id, match.away_team_id
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("predict failed for match %d", match_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    # If match is already finished, compute is_correct immediately
    is_correct: bool | None = None
    if match.actual_result:
        top = _predicted_result(pred_resp.p_home_win, pred_resp.p_draw, pred_resp.p_away_win)
        is_correct = top == match.actual_result

    prediction = Prediction(
        match_id=match_id,
        p_home_win=pred_resp.p_home_win,
        p_draw=pred_resp.p_draw,
        p_away_win=pred_resp.p_away_win,
        home_goals=pred_resp.home_goals,
        away_goals=pred_resp.away_goals,
        p_over_2_5=pred_resp.p_over_2_5,
        features_used=pred_resp.features_used,
        is_correct=is_correct,
    )
    session.add(prediction)
    await session.commit()
    await session.refresh(prediction)

    logger.info("predict saved match=%d prediction=%d elapsed=%.3fs", match_id, prediction.id, time.monotonic() - t0)
    return _to_prediction_record(prediction)


@router.post("/{match_id}/analyze", response_model=AnalysisRecord, status_code=201)
async def analyze_for_match(
    match_id: int,
    model: str = "qwen/qwen3.6-plus-preview:free",
    session: AsyncSession = Depends(get_session),
) -> AnalysisRecord:
    """
    Run predict + LLM analysis for this match and save both results.
    Use the `model` query param to choose a different LLM.
    """
    match = await _get_match_or_404(match_id, session)
    t0 = time.monotonic()

    # Step 1: Prediction (CPU-bound → thread)
    try:
        pred_resp = await asyncio.to_thread(
            predict_match, match.home_team_id, match.away_team_id
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("predict failed for match %d (analyze)", match_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    # Step 2: Save prediction
    is_correct: bool | None = None
    if match.actual_result:
        top = _predicted_result(pred_resp.p_home_win, pred_resp.p_draw, pred_resp.p_away_win)
        is_correct = top == match.actual_result

    prediction = Prediction(
        match_id=match_id,
        p_home_win=pred_resp.p_home_win,
        p_draw=pred_resp.p_draw,
        p_away_win=pred_resp.p_away_win,
        home_goals=pred_resp.home_goals,
        away_goals=pred_resp.away_goals,
        p_over_2_5=pred_resp.p_over_2_5,
        features_used=pred_resp.features_used,
        is_correct=is_correct,
    )
    session.add(prediction)
    await session.flush()  # get prediction.id without full commit

    # Step 3: LLM analysis
    prompt = _build_prompt(match.home_team_name, match.away_team_name, pred_resp.model_dump())
    llm_response = await complete(
        model=model,
        prompt=prompt,
        system_prompt=_SYSTEM_PROMPT,
        max_tokens=2048,
        temperature=0.3,
    )

    # Step 4: Parse LLM output
    try:
        raw_text = _extract_text(llm_response).strip()
        if raw_text.startswith("```"):
            raw_text = raw_text.split("```")[1]
            if raw_text.startswith("json"):
                raw_text = raw_text[4:]
        llm_data = json.loads(raw_text.strip())
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM response parse error: {exc}") from exc

    fp = llm_data.get("final_pick", {})
    analysis = Analysis(
        match_id=match_id,
        prediction_id=prediction.id,
        llm_model=model,
        bets=llm_data.get("bets", []),
        final_pick_market=fp.get("market"),
        final_pick_pick=fp.get("pick"),
        final_pick_recommended=fp.get("recommended", True),
        final_pick_reasoning=fp.get("reasoning", ""),
        summary=llm_data.get("summary", ""),
    )
    session.add(analysis)
    await session.commit()
    await session.refresh(analysis)

    logger.info(
        "analyze saved match=%d prediction=%d analysis=%d elapsed=%.3fs",
        match_id, prediction.id, analysis.id, time.monotonic() - t0,
    )
    return _to_analysis_record(analysis)


@router.delete("/bulk", response_model=BulkDeleteResponse)
async def delete_matches_bulk(
    body: BulkDeleteRequest,
    session: AsyncSession = Depends(get_session),
) -> BulkDeleteResponse:
    """
    Delete a specific set of matches (and their predictions/analyses) in one query.
    """
    ids = body.ids

    res_a = await session.execute(sa_delete(Analysis).where(Analysis.match_id.in_(ids)))
    res_p = await session.execute(sa_delete(Prediction).where(Prediction.match_id.in_(ids)))
    res_m = await session.execute(sa_delete(Match).where(Match.id.in_(ids)))
    await session.commit()

    logger.info(
        "bulk delete: matches=%d predictions=%d analyses=%d",
        res_m.rowcount, res_p.rowcount, res_a.rowcount,
    )
    return BulkDeleteResponse(
        deleted_matches=res_m.rowcount,
        deleted_predictions=res_p.rowcount,
        deleted_analyses=res_a.rowcount,
    )


@router.delete("/all", response_model=BulkDeleteResponse)
async def delete_all_matches(
    session: AsyncSession = Depends(get_session),
) -> BulkDeleteResponse:
    """
    Delete every match along with all predictions and analyses.
    """
    res_a = await session.execute(sa_delete(Analysis))
    res_p = await session.execute(sa_delete(Prediction))
    res_m = await session.execute(sa_delete(Match))
    await session.commit()

    logger.info(
        "delete all: matches=%d predictions=%d analyses=%d",
        res_m.rowcount, res_p.rowcount, res_a.rowcount,
    )
    return BulkDeleteResponse(
        deleted_matches=res_m.rowcount,
        deleted_predictions=res_p.rowcount,
        deleted_analyses=res_a.rowcount,
    )


@router.delete("/{match_id}", response_model=DeleteMatchResponse)
async def delete_match(
    match_id: int,
    session: AsyncSession = Depends(get_session),
) -> DeleteMatchResponse:
    """
    Delete a single match and all its related predictions and analyses.
    Returns the number of deleted rows for each table.
    """
    await _get_match_or_404(match_id, session)

    res_a = await session.execute(sa_delete(Analysis).where(Analysis.match_id == match_id))
    res_p = await session.execute(sa_delete(Prediction).where(Prediction.match_id == match_id))
    await session.execute(sa_delete(Match).where(Match.id == match_id))
    await session.commit()

    logger.info(
        "deleted match=%d analyses=%d predictions=%d",
        match_id, res_a.rowcount, res_p.rowcount,
    )
    return DeleteMatchResponse(
        match_id=match_id,
        deleted_predictions=res_p.rowcount,
        deleted_analyses=res_a.rowcount,
    )
