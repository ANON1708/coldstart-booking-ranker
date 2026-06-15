import json
import re
from typing import Any, Dict, Iterable, List

import numpy as np


SUPPORTED_CITIES = ["Amsterdam", "Paris", "London", "Barcelona", "Rome"]

AMENITIES = [
    "wifi",
    "breakfast",
    "pool",
    "gym",
    "parking",
    "kitchen",
    "workspace",
    "spa",
    "airport_shuttle",
    "pet_friendly",
]

PROPERTY_TYPES = [
    "hotel",
    "apartment",
    "aparthotel",
    "hostel",
    "boutique hotel",
    "resort",
    "guesthouse",
]

TRIP_TYPES = ["unknown", "couple", "business", "family", "budget", "luxury", "last-minute"]


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return float(max(low, min(high, value)))


def normalize_series(series):
    min_value = float(series.min())
    max_value = float(series.max())
    if np.isclose(max_value, min_value):
        return series * 0 + 0.5
    return (series - min_value) / (max_value - min_value)


def safe_json_loads(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def split_amenities(value: Any) -> List[str]:
    if isinstance(value, list):
        return [str(item).strip().lower() for item in value if str(item).strip()]
    if value is None:
        return []
    return [item.strip().lower() for item in str(value).split(",") if item.strip()]


def amenity_overlap_score(hotel_amenities: Any, preferred_amenities: Iterable[str]) -> float:
    preferred = {a.lower() for a in preferred_amenities or []}
    if not preferred:
        return 0.5
    hotel_set = set(split_amenities(hotel_amenities))
    return len(preferred & hotel_set) / len(preferred)


def review_label(score: float) -> str:
    if score >= 9.2:
        return "Superb"
    if score >= 8.6:
        return "Excellent"
    if score >= 8.0:
        return "Very good"
    if score >= 7.2:
        return "Good"
    return "Pleasant"


def default_context() -> Dict[str, Any]:
    return {
        "city": "Amsterdam",
        "nights": 3,
        "guests": 2,
        "budget_per_night": 180,
        "trip_type": "couple",
        "preferred_amenities": ["breakfast", "wifi"],
        "free_cancellation": True,
        "breakfast": True,
        "max_distance_from_center_km": 3.0,
        "excluded_property_types": [],
        "selected_property_types": [],
        "ranking_priorities": ["location", "review_score", "free_cancellation", "budget_fit"],
    }


def merge_context(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in update.items():
        if value is not None and value != "":
            merged[key] = value
    return merged
