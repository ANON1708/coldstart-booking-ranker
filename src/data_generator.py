from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import AMENITIES, PROPERTY_TYPES, SUPPORTED_CITIES


CITY_BASE_PRICE = {
    "Amsterdam": 155,
    "Paris": 170,
    "London": 185,
    "Barcelona": 135,
    "Rome": 145,
}

TYPE_MULTIPLIER = {
    "hotel": 1.0,
    "apartment": 0.92,
    "aparthotel": 1.05,
    "hostel": 0.45,
    "boutique hotel": 1.25,
    "resort": 1.35,
    "guesthouse": 0.78,
}

TYPE_AMENITY_BIAS = {
    "hotel": ["wifi", "breakfast", "gym"],
    "apartment": ["wifi", "kitchen", "workspace"],
    "aparthotel": ["wifi", "kitchen", "breakfast"],
    "hostel": ["wifi", "kitchen"],
    "boutique hotel": ["wifi", "breakfast", "spa"],
    "resort": ["wifi", "pool", "spa", "airport_shuttle"],
    "guesthouse": ["wifi", "breakfast", "pet_friendly"],
}


def _hotel_name(city: str, property_type: str, index: int) -> str:
    prefixes = ["Canal", "Central", "Vista", "Harbor", "Garden", "Crown", "Market", "Urban", "Maison", "Avenue"]
    suffixes = ["House", "Suites", "Stay", "Residence", "Inn", "Rooms", "Collection", "Place", "Lodge", "Retreat"]
    rng = np.random.default_rng(abs(hash((city, property_type, index))) % (2**32))
    return f"{rng.choice(prefixes)} {city} {rng.choice(suffixes)}"


def generate_hotels_csv(path: str = "data/hotels.csv", n_per_city: int = 44, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    hotel_num = 1

    for city in SUPPORTED_CITIES:
        for _ in range(n_per_city):
            property_type = rng.choice(PROPERTY_TYPES, p=[0.31, 0.18, 0.12, 0.10, 0.14, 0.05, 0.10])
            distance = round(float(rng.gamma(shape=2.2, scale=1.8) + 0.2), 1)
            distance = min(distance, 12.0)
            central_boost = max(0.0, 1 - distance / 12)

            price_noise = rng.normal(1.0, 0.18)
            price = CITY_BASE_PRICE[city] * TYPE_MULTIPLIER[property_type] * price_noise
            if "spa" in TYPE_AMENITY_BIAS[property_type] or property_type in ["boutique hotel", "resort"]:
                price *= rng.uniform(1.05, 1.25)
            price = int(np.clip(round(price / 5) * 5, 35, 520))

            amenity_count = int(rng.integers(3, 7))
            amenities = set(rng.choice(AMENITIES, size=amenity_count, replace=False).tolist())
            amenities.update(TYPE_AMENITY_BIAS[property_type])
            if price > 220:
                amenities.update(rng.choice(["spa", "gym", "airport_shuttle", "pool"], size=2, replace=False).tolist())

            free_cancellation = bool(rng.random() < (0.72 if property_type != "hostel" else 0.52))
            breakfast_included = "breakfast" in amenities and bool(rng.random() < 0.72)
            review_score = round(float(np.clip(rng.normal(8.25 + 0.55 * central_boost, 0.65), 6.5, 9.8)), 1)
            popularity = round(float(np.clip(rng.normal(0.62 + 0.20 * central_boost + (review_score - 8) * 0.08, 0.16), 0, 1)), 2)
            luxury = round(float(np.clip((price - 80) / 280 + (review_score - 8) * 0.12 + ("spa" in amenities) * 0.15, 0, 1)), 2)
            budget = round(float(np.clip(1 - (price - 45) / 260 + (property_type == "hostel") * 0.12, 0, 1)), 2)

            rows.append(
                {
                    "hotel_id": f"H{hotel_num:03d}",
                    "hotel_name": _hotel_name(city, property_type, hotel_num),
                    "city": city,
                    "price_per_night": price,
                    "review_score": review_score,
                    "distance_from_center_km": distance,
                    "property_type": property_type,
                    "amenities": ", ".join(sorted(amenities)),
                    "free_cancellation": free_cancellation,
                    "breakfast_included": breakfast_included,
                    "popularity_score": popularity,
                    "family_friendly_score": round(float(np.clip(rng.normal(0.55 + ("pool" in amenities) * 0.18 + ("kitchen" in amenities) * 0.13, 0.2), 0, 1)), 2),
                    "business_friendly_score": round(float(np.clip(rng.normal(0.50 + ("workspace" in amenities) * 0.22 + ("gym" in amenities) * 0.08, 0.2), 0, 1)), 2),
                    "couple_friendly_score": round(float(np.clip(rng.normal(0.58 + (property_type == "boutique hotel") * 0.2 + central_boost * 0.15, 0.18), 0, 1)), 2),
                    "luxury_score": luxury,
                    "budget_score": budget,
                    "cancellation_risk_score": round(float(np.clip(rng.normal(0.24 + (not free_cancellation) * 0.22 - popularity * 0.08, 0.14), 0, 1)), 2),
                    "availability_score": round(float(np.clip(rng.normal(0.70 - popularity * 0.15, 0.18), 0.06, 1)), 2),
                    "margin_score": round(float(np.clip(rng.normal(0.52 + luxury * 0.12, 0.18), 0, 1)), 2),
                }
            )
            hotel_num += 1

    df = pd.DataFrame(rows)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    return df


def load_or_generate_hotels(path: str = "data/hotels.csv") -> pd.DataFrame:
    if not Path(path).exists():
        return generate_hotels_csv(path)
    return pd.read_csv(path)


if __name__ == "__main__":
    generate_hotels_csv()
