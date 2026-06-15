from typing import Any, Dict, List

import pandas as pd

from src.utils import amenity_overlap_score, clamp, normalize_series


def business_rerank(model_rankings: Dict[str, Any], candidates_df: pd.DataFrame, user_context: Dict[str, Any]) -> pd.DataFrame:
    if candidates_df.empty:
        return candidates_df

    ranking_df = pd.DataFrame(model_rankings.get("ranked_hotels", []))
    if ranking_df.empty:
        return candidates_df.head(0)

    df = candidates_df.merge(ranking_df, on="hotel_id", how="inner").copy()
    if df.empty:
        return df

    df = df[df["availability_score"] >= 0.12]
    df = df[df["city"] == user_context.get("city", "Amsterdam")]
    if df.empty:
        return df

    df["retrieval_norm"] = normalize_series(df["retrieval_similarity_score"])
    df["margin_norm"] = normalize_series(df["margin_score"])
    df["availability_norm"] = normalize_series(df["availability_score"])

    df["final_score"] = (
        0.35 * df["predicted_booking_probability"]
        + 0.20 * df["intent_match_score"]
        + 0.15 * df["trust_score"]
        + 0.10 * df["retrieval_norm"]
        + 0.10 * df["margin_norm"]
        + 0.10 * df["availability_norm"]
        - 0.20 * df["cancellation_risk"]
    )

    budget = float(user_context.get("budget_per_night", 180))
    over_budget_ratio = df["price_per_night"] / max(budget, 1)
    df.loc[over_budget_ratio > 1.30, "final_score"] -= 0.16
    df.loc[df["cancellation_risk"] > 0.65, "final_score"] -= 0.12
    df["amenity_match"] = df["amenities"].apply(lambda amenities: amenity_overlap_score(amenities, user_context.get("preferred_amenities", [])))
    df["final_score"] += 0.05 * df["amenity_match"]
    if user_context.get("free_cancellation"):
        df.loc[df["free_cancellation"], "final_score"] += 0.05
    if user_context.get("breakfast"):
        df.loc[df["breakfast_included"], "final_score"] += 0.04
    df["final_score"] = df["final_score"].apply(clamp)

    df = df.sort_values("final_score", ascending=False).reset_index(drop=True)

    selected: List[pd.Series] = []
    type_counts = {}
    for _, row in df.iterrows():
        property_type = row["property_type"]
        if len(selected) < 10 and type_counts.get(property_type, 0) >= 3:
            continue
        selected.append(row)
        type_counts[property_type] = type_counts.get(property_type, 0) + 1
        if len(selected) == 10:
            break

    if len(selected) < 10:
        selected_ids = {row["hotel_id"] for row in selected}
        for _, row in df.iterrows():
            if row["hotel_id"] not in selected_ids:
                selected.append(row)
            if len(selected) == 10:
                break

    final_df = pd.DataFrame(selected).reset_index(drop=True)
    final_df["score_breakdown"] = final_df.apply(
        lambda row: {
            "predicted_booking_probability": round(float(row["predicted_booking_probability"]), 3),
            "intent_match_score": round(float(row["intent_match_score"]), 3),
            "trust_score": round(float(row["trust_score"]), 3),
            "retrieval_similarity_score": round(float(row["retrieval_similarity_score"]), 3),
            "margin_score": round(float(row["margin_score"]), 3),
            "availability_score": round(float(row["availability_score"]), 3),
            "cancellation_risk": round(float(row["cancellation_risk"]), 3),
            "amenity_match": round(float(row["amenity_match"]), 3),
        },
        axis=1,
    )
    return final_df
