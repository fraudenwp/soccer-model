"""Betting analysis route — runs prediction then asks LLM for betting advice."""

import asyncio
import json
import logging
import time

from fastapi import APIRouter, HTTPException

from app.models.schemas import AnalyzeRequest, AnalyzeResponse, BetRecommendation, FinalPick
from app.services.openrouter import complete
from app.services.prediction import predict_match
from app.state import state

router = APIRouter(tags=["Analysis"])
logger = logging.getLogger(__name__)

# Brief role context — full instructions are embedded in the user prompt
_SYSTEM_PROMPT = "Sen profesyonel bir futbol bahis analistisin. Yalnızca geçerli JSON ile yanıt ver, markdown veya açıklama ekleme."


def _build_prompt(home_name: str, away_name: str, pred: dict) -> str:
    f = pred["features_used"]
    return f"""Maç: {home_name} (Ev) - {away_name} (Deplasman)

=== MODEL TAHMİNLERİ ===
Ev Sahibi Kazanır    : {pred['p_home_win']*100:.1f}%
Beraberlik           : {pred['p_draw']*100:.1f}%
Deplasman Kazanır    : {pred['p_away_win']*100:.1f}%
Beklenen Gol (Ev)    : {pred['home_goals']:.2f}
Beklenen Gol (Dep)   : {pred['away_goals']:.2f}
Toplam Beklenen Gol  : {pred['home_goals']+pred['away_goals']:.2f}
Üst 2.5 Olasılığı   : {pred['p_over_2_5']*100:.1f}%

=== FORM & ELO ===
ELO Farkı (Ev-Dep)   : {f.get('elo_diff', 0):.1f}
PPG Farkı            : {f.get('ppg_diff', 0):.2f}
Ev Son-5 Puan        : {f.get('home_form_last5', 0)}
Dep Son-5 Puan       : {f.get('away_form_last5', 0)}
Ev Tutarlılık        : {f.get('home_consistency', 0):.2f}
Dep Tutarlılık       : {f.get('away_consistency', 0):.2f}
Ev Gol/Maç           : {f.get('home_goals_per_game', 0):.2f}
Dep Gol/Maç          : {f.get('away_goals_per_game', 0):.2f}
Ev Yenen/Maç         : {f.get('home_conceded_per_game', 0):.2f}
Dep Yenen/Maç        : {f.get('away_conceded_per_game', 0):.2f}

=== BERABERLİK SİNYALLERİ ===
Ev Beraberlik Oranı  : {f.get('home_draw_rate', 0)*100:.1f}%
Dep Beraberlik Oranı : {f.get('away_draw_rate', 0)*100:.1f}%
Poisson Beraberlik   : {f.get('pois_draw_prob', 0)*100:.1f}%

=== KARŞILIKLI DURUM (Son {int(f.get('h2h_matches', 0))} maç) ===
Ev Galibiyet         : {f.get('h2h_home_wins', 0)}
Dep Galibiyet        : {f.get('h2h_away_wins', 0)}
Beraberlik           : {f.get('h2h_draws', 0)}
Ev Ort Gol (H2H)     : {f.get('h2h_home_goals_avg', 0):.2f}
Dep Ort Gol (H2H)    : {f.get('h2h_away_goals_avg', 0):.2f}

=== GÖREV ===
Yukarıdaki verilere dayanarak bahis önerileri üret. Yanıtın YALNIZCA aşağıdaki JSON şemasına uygun olmalı:

{{
  "bets": [
    {{
      "market": "<market adı>",
      "pick": "<seçim>",
      "confidence": "Düşük|Orta|Yüksek",
      "reasoning": "<1-2 cümle Türkçe gerekçe>"
    }}
  ],
  "final_pick": {{
    "recommended": true,
    "market": "<en yüksek güvenli market — bahis yoksa null>",
    "pick": "<seçim — bahis yoksa null>",
    "reasoning": "<bahis varsa neden bu seçildi; bahis yoksa neden oynanmadığı açıklanmalı>"
  }},
  "summary": "<maçın genel hikayesini anlatan 2-3 cümle Türkçe özet>"
}}

İZİN VERİLEN MARKETLER (yalnızca bu isimleri ve pick değerlerini kullan):
1. "Maç Sonucu"          → pick: "1" | "X" | "2"
2. "Kombine"             → pick: Maç sonucu + gol tahmini birlikte, örn. "1 + Üst 2.5" | "2 + KG Var" | "X + Alt 2.5" vb.
3. "Çifte Şans"          → pick: "1X" | "12" | "X2"
4. "KG Var/Yok"          → pick: "KG Var" | "KG Yok"
5. "Handikap"            → pick: "Ev -1" | "Ev -2" | "Dep +1" | "Dep +2" vb.
6. "İlk Yarı Sonucu"     → pick: "1" | "X" | "2"
7. "İlk Yarı Toplam Gol" → pick: "Üst 0.5" | "Alt 0.5" | "Üst 1.5" | "Alt 1.5"
8. "Skor Aralığı"        → pick: "0-1 Gol" | "2-3 Gol" | "4+ Gol"

Kurallar:
- **"Maç Sonucu" marketi ZORUNLUDUR — "bets" listesinin MUTLAKA ilk elemanı olmalı.** Model olasılıklarından en yükseğini seç: Ev Sahibi Kazanır → "1", Beraberlik → "X", Deplasman Kazanır → "2".
- **"Toplam Gol" asla tek başına bir bet olarak yer alamaz.** Gol tahmini daima "Kombine" marketi içinde maç sonucuyla birleştirilmeli (örn. "1 + Üst 2.5").
- **"final_pick", gerçek bir bahis analisti gibi düşünerek seçilmeli.** Model verileri bir girdi; takımların karakteri, form tutarsızlığı, savunma/hücum dengeleri, H2H örüntüsü gibi faktörleri harmanlayarak kendi kanaatinle en değerli bahsi seç.
- **Cesur ol:** Veriler bir tarafı net gösteriyorsa güvenli markete kaçma, doğrudan o sonucu oyna. Çifte Şans veya Handikap yalnızca gerçekten belirsiz maçlarda tercih edilmeli.
- **Form momentumu H2H geçmişini ezer:** Son 5 maç verileri takımların şu anki durumunu yansıtır; yıllar öncesine ait H2H dengesi bunu değiştirmez. Son form ve ELO bir tarafı açıkça gösteriyorsa, model olasılıkları %40 civarında olsa dahi o tarafı seç — model olasılıkları ortalama koşulları yansıtır, güncel form momentumunu değil.
- Güven seviyesi: dominant olasılık %55+ → Yüksek, %48-55 → Orta, altı → Düşük
- "market" alanında yukarıdaki 8 isimden biri dışında bir şey yazma
- "final_pick.reasoning" her zaman dolu olmalı
- Tüm metin alanları Türkçe olmalı"""


def _team_name(team_id: int) -> str:
    """Look up display name from registry, fallback to Team ID string."""
    registry: list[dict] = state.get("team_registry", [])
    for entry in registry:
        if entry["team_id"] == team_id:
            return entry["name"].replace("_", " ").title()
    return f"Team {team_id}"


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze(request: AnalyzeRequest):
    if request.home_team_id == request.away_team_id:
        raise HTTPException(status_code=400, detail="home_team_id and away_team_id must be different.")

    home_id = request.home_team_id
    away_id = request.away_team_id
    home_name = _team_name(home_id)
    away_name = _team_name(away_id)
    t0 = time.monotonic()

    # Step 1: Run prediction model (CPU-bound → thread)
    try:
        pred = await asyncio.to_thread(predict_match, home_id, away_id)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("analyze predict failed home=%d away=%d", home_id, away_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    pred_dict = pred.model_dump()

    # Step 2: Build prompt and call LLM
    prompt = _build_prompt(home_name, away_name, pred_dict)
    llm_response = await complete(
        model=request.model,
        prompt=prompt,
        system_prompt=_SYSTEM_PROMPT,
        max_tokens=2048,
        temperature=0.3,
    )

    # Step 3: Parse LLM JSON output
    logger.info("LLM raw API response: %s", json.dumps(llm_response)[:2000])
    try:
        raw_text = _extract_text(llm_response)
        logger.info("LLM extracted text: %s", raw_text[:1000])
        # Strip markdown code fences if present
        raw_text = raw_text.strip()
        if raw_text.startswith("```"):
            raw_text = raw_text.split("```")[1]
            if raw_text.startswith("json"):
                raw_text = raw_text[4:]
        llm_data = json.loads(raw_text.strip())
        bets = [BetRecommendation(**b) for b in llm_data.get("bets", [])]
        raw_fp = llm_data.get("final_pick", {})
        final_pick = FinalPick(**raw_fp)
        summary = llm_data.get("summary", "")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"LLM response parse error: {e}")

    response = AnalyzeResponse(
        home_team=home_name,
        away_team=away_name,
        prediction=pred,
        bets=bets,
        final_pick=final_pick,
        summary=summary,
    )
    logger.info("analyze ok home=%d away=%d elapsed=%.3fs", home_id, away_id, time.monotonic() - t0)
    return response


def _extract_text(llm_response: dict) -> str:
    """Extract text content from OpenRouter/fal.ai Chat Completions response."""
    try:
        content = llm_response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise ValueError(f"Unexpected LLM response format: {list(llm_response.keys())}")

    # Qwen3 and some models wrap reasoning in <think>...</think> before the JSON.
    # Strip everything up to and including the closing </think> tag.
    if "</think>" in content:
        content = content.split("</think>", 1)[1]

    return content
