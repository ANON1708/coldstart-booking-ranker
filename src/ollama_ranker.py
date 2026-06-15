import json
from typing import Any, Dict

import pandas as pd
import requests

from src.fallback_ranker import rank_with_fallback
from src.utils import clamp, safe_json_loads


def _candidate_payload(candidates_df: pd.DataFrame, limit: int = 25):
    fields = [
        "hotel_id",
        "hotel_name",
        "city",
        "price_per_night",
        "review_score",
        "distance_from_center_km",
        "property_type",
        "amenities",
        "free_cancellation",
        "breakfast_included",
        "popularity_score",
        "family_friendly_score",
        "business_friendly_score",
        "couple_friendly_score",
        "luxury_score",
        "budget_score",
        "cancellation_risk_score",
        "availability_score",
        "retrieval_similarity_score",
    ]
    return candidates_df.head(limit)[fields].to_dict(orient="records")


def _validate_ranking(payload: Dict[str, Any], allowed_ids) -> Dict[str, Any]:
    ranked = []
    allowed = set(allowed_ids)
    seen = set()
    for item in payload.get("ranked_hotels", []):
        hotel_id = str(item.get("hotel_id", ""))
        if hotel_id not in allowed or hotel_id in seen:
            continue
        seen.add(hotel_id)
        ranked.append(
            {
                "hotel_id": hotel_id,
                "intent_match_score": clamp(float(item.get("intent_match_score", 0.5))),
                "predicted_click_probability": clamp(float(item.get("predicted_click_probability", 0.3))),
                "predicted_booking_probability": clamp(float(item.get("predicted_booking_probability", 0.1))),
                "trust_score": clamp(float(item.get("trust_score", 0.6))),
                "cancellation_risk": clamp(float(item.get("cancellation_risk", 0.3))),
                "price_fit_score": clamp(float(item.get("price_fit_score", 0.5))),
                "location_fit_score": clamp(float(item.get("location_fit_score", 0.5))),
                "explanation": str(item.get("explanation", "Recommended by the ranking model."))[:500],
                "risk_warning": str(item.get("risk_warning", ""))[:240],
            }
        )
    if len(ranked) < min(10, len(allowed)):
        raise ValueError("Too few valid ranked hotels returned by Ollama.")
    return {
        "used_fallback": False,
        "inferred_trip_intent": str(payload.get("inferred_trip_intent", "cold_start_city_stay")),
        "ranking_priorities": payload.get("ranking_priorities", []),
        "ranked_hotels": ranked,
        "raw_ollama_output": payload,
    }


def _call_ollama(prompt: str, model_name: str, temperature: float = 0.1) -> str:
    response = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": model_name,
            "stream": False,
            "messages": [
                {"role": "system", "content": "You are a JSON-only ranking model. Return no markdown."},
                {"role": "user", "content": prompt},
            ],
            "options": {"temperature": temperature},
        },
        timeout=45,
    )
    response.raise_for_status()
    return response.json()["message"]["content"]


def rank_with_ollama(candidates_df: pd.DataFrame, user_context: Dict[str, Any], model_name: str = "llama3.2") -> Dict[str, Any]:
    if candidates_df.empty:
        return rank_with_fallback(candidates_df, user_context)

    candidates = _candidate_payload(candidates_df)
    prompt = f"""
You are acting as a cold-start hotel recommendation ranking model inside a travel booking product.
You are not a chatbot. Rank only the provided hotel IDs. Do not invent hotels.
Score each hotel based on intent match, predicted booking probability, price fit, location fit, trust, cancellation risk, and explanation quality.

Structured user trip context:
{json.dumps(user_context, indent=2)}

Candidate hotels:
{json.dumps(candidates, indent=2)}

Return valid JSON exactly in this schema:
{{
  "inferred_trip_intent": "couple_city_break",
  "ranking_priorities": ["location", "review_score", "budget_fit", "free_cancellation"],
  "ranked_hotels": [
    {{
      "hotel_id": "H001",
      "intent_match_score": 0.86,
      "predicted_click_probability": 0.62,
      "predicted_booking_probability": 0.18,
      "trust_score": 0.91,
      "cancellation_risk": 0.10,
      "price_fit_score": 0.88,
      "location_fit_score": 0.84,
      "explanation": "Strong trip fit because it is central, within budget, highly rated, and has free cancellation.",
      "risk_warning": ""
    }}
  ]
}}
Rules: scores are 0 to 1, use only candidate hotel_id values, return at least 10 ranked hotels if possible.
"""
    try:
        content = _call_ollama(prompt, model_name)
        return _validate_ranking(safe_json_loads(content), candidates_df["hotel_id"].tolist())
    except Exception:
        try:
            strict_prompt = prompt + "\nRetry. Return JSON only. No prose, no markdown, no comments."
            content = _call_ollama(strict_prompt, model_name, temperature=0.0)
            return _validate_ranking(safe_json_loads(content), candidates_df["hotel_id"].tolist())
        except Exception:
            return rank_with_fallback(candidates_df, user_context)
