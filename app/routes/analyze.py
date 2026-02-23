"""Betting analysis route — runs prediction then asks LLM for betting advice."""

import asyncio
import json

from fastapi import APIRouter, HTTPException

from app.models.schemas import AnalyzeRequest, AnalyzeResponse, BetRecommendation, FinalPick
from app.services.fal_ai import complete
from app.services.prediction import predict_match

router = APIRouter(tags=["Analysis"])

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

Değerlendirilecek marketler: Maç Sonucu (1X2), Çifte Şans, Alt/Üst 2.5, Karşılıklı Gol (KG Var/KG Yok), Asya Handikabı.

Kurallar:
- Sadece verinin net avantaj sağladığı marketleri dahil et
- Güven seviyesi Düşük ve sinyal zayıfsa o marketi atla
- Hiçbir markette net avantaj yoksa "bets": [] ve "final_pick.recommended": false, market/pick null yap
- "final_pick.reasoning" her zaman dolu olmalı: bahis varsa neden seçildi, yoksa verinin neden yeterince güçlü olmadığını açıkla
- Tüm metin alanları Türkçe olmalı"""


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze(request: AnalyzeRequest):
    if request.home_team == request.away_team:
        raise HTTPException(status_code=400, detail="home_team and away_team must be different.")

    home_id = int(request.home_team)
    away_id = int(request.away_team)
    home_name = request.home_team.name.replace("_", " ").title()
    away_name = request.away_team.name.replace("_", " ").title()

    # Step 1: Run prediction model (CPU-bound → thread)
    pred = await asyncio.to_thread(predict_match, home_id, away_id)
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
    try:
        raw_text = _extract_text(llm_response)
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

    return AnalyzeResponse(
        home_team=home_name,
        away_team=away_name,
        prediction=pred,
        bets=bets,
        final_pick=final_pick,
        summary=summary,
    )


def _extract_text(llm_response: dict) -> str:
    """Extract text content from fal.ai Chat Completions response."""
    try:
        return llm_response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        pass
    raise ValueError(f"Unexpected LLM response format: {list(llm_response.keys())}")
