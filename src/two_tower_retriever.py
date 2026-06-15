import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from src.utils import AMENITIES, PROPERTY_TYPES, SUPPORTED_CITIES, TRIP_TYPES, split_amenities


def _one_hot(value, choices):
    return [1.0 if value == choice else 0.0 for choice in choices]


def _multi_hot(values, choices):
    value_set = set(values or [])
    return [1.0 if choice in value_set else 0.0 for choice in choices]


def _user_vector(user_context):
    city = user_context.get("city", "Amsterdam")
    trip_type = user_context.get("trip_type", "unknown")
    budget = float(user_context.get("budget_per_night", 180))
    max_distance = float(user_context.get("max_distance_from_center_km", 5))
    amenities = user_context.get("preferred_amenities", [])
    return np.array(
        [
            min(budget / 350, 1.5),
            1 - min(max_distance / 12, 1),
            float(user_context.get("guests", 2)) / 10,
            float(user_context.get("nights", 3)) / 14,
            float(user_context.get("free_cancellation", False)),
            float(user_context.get("breakfast", False)),
            *_multi_hot(amenities, AMENITIES),
            *_one_hot(city, SUPPORTED_CITIES),
            *_one_hot(trip_type, TRIP_TYPES),
            *_one_hot("", PROPERTY_TYPES),
        ],
        dtype=float,
    )


def _hotel_vector(row):
    amenities = split_amenities(row["amenities"])
    price = float(row["price_per_night"])
    distance = float(row["distance_from_center_km"])
    return np.array(
        [
            min(price / 350, 1.5),
            1 - min(distance / 12, 1),
            0.2,
            0.2,
            float(row["free_cancellation"]),
            float(row["breakfast_included"]),
            *_multi_hot(amenities, AMENITIES),
            *_one_hot(row["city"], SUPPORTED_CITIES),
            row["couple_friendly_score"],
            row["business_friendly_score"],
            row["family_friendly_score"],
            row["budget_score"],
            row["luxury_score"],
            row["availability_score"],
            row["popularity_score"],
            *_one_hot(row["property_type"], PROPERTY_TYPES),
        ],
        dtype=float,
    )


def retrieve_candidates_two_tower(hotels_df: pd.DataFrame, user_context, max_candidates: int = 40) -> pd.DataFrame:
    city = user_context.get("city", "Amsterdam")
    selected_types = user_context.get("selected_property_types", [])
    excluded_types = set(user_context.get("excluded_property_types", []))

    filtered = hotels_df[hotels_df["city"] == city].copy()
    filtered = filtered[filtered["availability_score"] >= 0.12]
    if selected_types:
        filtered = filtered[filtered["property_type"].isin(selected_types)]
    if excluded_types:
        filtered = filtered[~filtered["property_type"].isin(excluded_types)]

    if filtered.empty:
        return filtered

    user_vec = _user_vector(user_context).reshape(1, -1)
    hotel_matrix = np.vstack([_hotel_vector(row) for _, row in filtered.iterrows()])
    similarity = 1 - cdist(user_vec, hotel_matrix, metric="cosine")[0]
    filtered["retrieval_similarity_score"] = np.nan_to_num(similarity, nan=0.0)
    return filtered.sort_values("retrieval_similarity_score", ascending=False).head(max_candidates).reset_index(drop=True)
