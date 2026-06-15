import json
import re
from typing import Any, Dict

import requests

from src.utils import AMENITIES, PROPERTY_TYPES, SUPPORTED_CITIES, TRIP_TYPES, default_context, merge_context, safe_json_loads


def _fallback_parse(query: str, previous_context: Dict[str, Any] | None = None) -> Dict[str, Any]:
    text = query.lower()
    context = dict(previous_context or default_context())

    for city in SUPPORTED_CITIES:
        if city.lower() in text:
            context["city"] = city

    nights = re.search(r"(\d+)\s*(night|nights)", text)
    if nights:
        context["nights"] = int(nights.group(1))

    guests = re.search(r"(\d+)\s*(guest|guests|people|adults)", text)
    if guests:
        context["guests"] = int(guests.group(1))
    elif any(word in text for word in ["girlfriend", "boyfriend", "wife", "husband", "partner", "couple"]):
        context["guests"] = 2

    budget = re.search(r"(?:€|eur|euro|budget(?: is)?|under|below|up to)\s*(\d{2,4})", text)
    if budget:
        context["budget_per_night"] = int(budget.group(1))

    if any(word in text for word in ["girlfriend", "boyfriend", "romantic", "couple", "partner", "cute"]):
        context["trip_type"] = "couple"
    elif any(word in text for word in ["work", "business", "conference", "workspace"]):
        context["trip_type"] = "business"
    elif any(word in text for word in ["kids", "children", "family"]):
        context["trip_type"] = "family"
    elif any(word in text for word in ["cheap", "cheaper", "budget", "affordable"]):
        context["trip_type"] = "budget"
    elif any(word in text for word in ["luxury", "premium", "spa", "five star", "5-star"]):
        context["trip_type"] = "luxury"
    elif any(word in text for word in ["tonight", "tomorrow", "last minute", "last-minute"]):
        context["trip_type"] = "last-minute"

    preferred = set(context.get("preferred_amenities", []))
    for amenity in AMENITIES:
        if amenity.replace("_", " ") in text or amenity in text:
            preferred.add(amenity)
    if "city centre" in text or "city center" in text or "central" in text:
        context["max_distance_from_center_km"] = min(float(context.get("max_distance_from_center_km", 3)), 3.0)
        context["ranking_priorities"] = ["location", "review_score", "budget_fit", "trust"]
    if "closer" in text:
        context["max_distance_from_center_km"] = min(float(context.get("max_distance_from_center_km", 4)), 2.0)
    if "cheaper" in text or "cheap" in text:
        context["budget_per_night"] = int(float(context.get("budget_per_night", 180)) * 0.8)
        context["ranking_priorities"] = ["budget_fit", "review_score", "location"]
    if "free cancellation" in text or "flexible" in text:
        context["free_cancellation"] = True
        preferred.add("free_cancellation")
    if "breakfast" in text:
        context["breakfast"] = True
        preferred.add("breakfast")
    if "luxury" in text:
        context["ranking_priorities"] = ["luxury", "review_score", "trust", "location"]

    selected_property_types = []
    for property_type in PROPERTY_TYPES:
        plural = f"{property_type}s"
        if f"only show {plural}" in text or f"only {plural}" in text or f"only show {property_type}" in text:
            selected_property_types = [property_type]
    if "only show apartments" in text or "only apartments" in text:
        selected_property_types = ["apartment"]
    if selected_property_types:
        context["selected_property_types"] = selected_property_types

    excluded = set(context.get("excluded_property_types", []))
    if "remove hostels" in text or "no hostels" in text or "exclude hostels" in text:
        excluded.add("hostel")
    context["excluded_property_types"] = sorted(excluded)
    context["preferred_amenities"] = sorted(a for a in preferred if a in AMENITIES)

    return _sanitize_context(context)


def _sanitize_context(context: Dict[str, Any]) -> Dict[str, Any]:
    clean = merge_context(default_context(), context)
    city = str(clean.get("city", "Amsterdam")).title()
    clean["city"] = city if city in SUPPORTED_CITIES else "Amsterdam"
    clean["nights"] = int(max(1, min(30, int(clean.get("nights", 3)))))
    clean["guests"] = int(max(1, min(10, int(clean.get("guests", 2)))))
    clean["budget_per_night"] = int(max(35, min(800, int(float(clean.get("budget_per_night", 180))))))
    clean["trip_type"] = clean.get("trip_type") if clean.get("trip_type") in TRIP_TYPES else "unknown"
    clean["preferred_amenities"] = [a for a in clean.get("preferred_amenities", []) if a in AMENITIES]
    clean["free_cancellation"] = bool(clean.get("free_cancellation", False))
    clean["breakfast"] = bool(clean.get("breakfast", False))
    clean["max_distance_from_center_km"] = float(max(0.5, min(12, float(clean.get("max_distance_from_center_km", 5)))))
    clean["excluded_property_types"] = [p for p in clean.get("excluded_property_types", []) if p in PROPERTY_TYPES]
    clean["selected_property_types"] = [p for p in clean.get("selected_property_types", []) if p in PROPERTY_TYPES]
    priorities = clean.get("ranking_priorities") or ["location", "review_score", "budget_fit"]
    clean["ranking_priorities"] = [str(item) for item in priorities][:6]
    return clean


def _apply_explicit_query_overrides(context: Dict[str, Any], query: str) -> Dict[str, Any]:
    text = query.lower()
    updated = dict(context)
    for city in SUPPORTED_CITIES:
        if city.lower() in text:
            updated["city"] = city
            break

    nights = re.search(r"(\d+)\s*(night|nights)", text)
    if nights:
        updated["nights"] = int(nights.group(1))

    budget = re.search(r"(?:€|eur|euro|budget(?: is)?|under|below|up to)\s*(\d{2,4})", text)
    if budget:
        updated["budget_per_night"] = int(budget.group(1))

    return _sanitize_context(updated)


def parse_trip_query_with_ollama(query: str, model_name: str = "llama3.2", previous_context: Dict[str, Any] | None = None) -> Dict[str, Any]:
    if not query.strip():
        return _sanitize_context(previous_context or default_context())

    prompt = f"""
Extract structured trip intent from the user's travel search. Return JSON only.
Supported cities: {SUPPORTED_CITIES}
Supported trip_type values: {TRIP_TYPES}
Supported amenities: {AMENITIES}
Supported property types: {PROPERTY_TYPES}

If this is a follow-up refinement, update the previous context instead of discarding it.
Previous context:
{json.dumps(previous_context or default_context(), indent=2)}

User query:
{query}

Return exactly these keys:
city, nights, guests, budget_per_night, trip_type, preferred_amenities,
free_cancellation, breakfast, max_distance_from_center_km,
excluded_property_types, selected_property_types, ranking_priorities
"""
    try:
        response = requests.post(
            "http://localhost:11434/api/chat",
            json={
                "model": model_name,
                "stream": False,
                "messages": [
                    {"role": "system", "content": "You extract travel intent as strict JSON. No markdown."},
                    {"role": "user", "content": prompt},
                ],
                "options": {"temperature": 0.0},
            },
            timeout=20,
        )
        response.raise_for_status()
        content = response.json()["message"]["content"]
        parsed = safe_json_loads(content)
        return _apply_explicit_query_overrides(_sanitize_context(parsed), query)
    except Exception:
        return _fallback_parse(query, previous_context)
