from typing import Any, Dict

import pandas as pd

from src.utils import amenity_overlap_score, clamp


def _trip_type_fit(row, trip_type: str) -> float:
    if trip_type == "couple":
        return float(row["couple_friendly_score"])
    if trip_type == "business":
        return float(row["business_friendly_score"])
    if trip_type == "family":
        return float(row["family_friendly_score"])
    if trip_type == "luxury":
        return float(row["luxury_score"])
    if trip_type == "budget":
        return float(row["budget_score"])
    if trip_type == "last-minute":
        return float(row["availability_score"])
    return float(row[["couple_friendly_score", "business_friendly_score", "family_friendly_score"]].mean())


def rank_with_fallback(candidates_df: pd.DataFrame, user_context: Dict[str, Any]) -> Dict[str, Any]:
    budget = float(user_context.get("budget_per_night", 180))
    max_distance = float(user_context.get("max_distance_from_center_km", 5))
    preferred_amenities = user_context.get("preferred_amenities", [])
    ranked = []

    for _, row in candidates_df.iterrows():
        price = float(row["price_per_night"])
        budget_fit = clamp(1 - max(0, price - budget) / max(budget, 1))
        if price <= budget:
            budget_fit = clamp(0.75 + (budget - price) / max(budget, 1) * 0.25)
        location_fit = clamp(1 - max(0, float(row["distance_from_center_km"]) - max_distance) / 12)
        review_fit = clamp((float(row["review_score"]) - 6.5) / 3.3)
        amenity_fit = amenity_overlap_score(row["amenities"], preferred_amenities)
        cancellation_bonus = 1.0 if user_context.get("free_cancellation") and row["free_cancellation"] else 0.55
        breakfast_bonus = 1.0 if user_context.get("breakfast") and row["breakfast_included"] else 0.6
        trip_fit = _trip_type_fit(row, user_context.get("trip_type", "unknown"))
        trust = clamp(0.45 * review_fit + 0.25 * float(row["popularity_score"]) + 0.20 * cancellation_bonus + 0.10 * float(row["availability_score"]))

        predicted_booking = clamp(
            0.18 * float(row["retrieval_similarity_score"])
            + 0.16 * budget_fit
            + 0.17 * location_fit
            + 0.14 * review_fit
            + 0.12 * amenity_fit
            + 0.10 * trip_fit
            + 0.08 * float(row["availability_score"])
            - 0.08 * float(row["cancellation_risk_score"])
            + 0.05 * breakfast_bonus
        )
        intent = clamp(0.30 * trip_fit + 0.25 * amenity_fit + 0.20 * location_fit + 0.15 * budget_fit + 0.10 * review_fit)

        ranked.append(
            {
                "hotel_id": row["hotel_id"],
                "intent_match_score": round(intent, 3),
                "predicted_click_probability": round(clamp(predicted_booking * 2.9), 3),
                "predicted_booking_probability": round(predicted_booking, 3),
                "trust_score": round(trust, 3),
                "cancellation_risk": round(float(row["cancellation_risk_score"]), 3),
                "price_fit_score": round(budget_fit, 3),
                "location_fit_score": round(location_fit, 3),
                "explanation": "Strong cold-start fit based on trip context, price, location, review quality, trust, and availability.",
                "risk_warning": "Higher cancellation-risk signal." if float(row["cancellation_risk_score"]) > 0.62 else "",
            }
        )

    ranked = sorted(ranked, key=lambda x: x["predicted_booking_probability"], reverse=True)
    return {
        "used_fallback": True,
        "inferred_trip_intent": f"{user_context.get('trip_type', 'unknown')}_city_stay",
        "ranking_priorities": user_context.get("ranking_priorities", []),
        "ranked_hotels": ranked[: max(10, min(25, len(ranked)))],
    }
