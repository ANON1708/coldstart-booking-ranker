# StayRanker: Cold-Start Hotel Recommendations

StayRanker is a Streamlit proof of concept for cold-start hotel ranking inspired by modern travel booking products. It recommends stays for first-time users who have no booking, click, wishlist, or profile history.

The app uses synthetic hotel data only. It does not use any specific branding, logos, assets, or real marketplace data.

## Architecture

```text
Natural-language trip request
        |
        v
Layer 1: Intent understanding
LLM or fallback parser extracts city, budget, nights, guests, trip type,
amenities, cancellation preference, breakfast, and ranking priorities.
        |
        v
Layer 2: Candidate generation / simulated two-tower retrieval
User/trip vector  < cosine similarity >  hotel/property vectors
        |
        v
Layer 3: Ranking model
Ollama proxy ranker scores candidate hotels for intent match, booking
probability, price fit, location fit, trust, and cancellation risk.
Fallback deterministic ranking is used if Ollama is unavailable.
        |
        v
Layer 4: Business re-ranking
Python applies availability, budget, trust, cancellation-risk, amenity,
breakfast, free-cancellation, diversity, and margin rules.
        |
        v
Booking-style ranked hotel cards
```

## Install

```bash
cd ~/Desktop/coldstart-booking-ranker
pip install -r requirements.txt
```

## Optional: Run Ollama

Install and start Ollama, then pull the default model:

```bash
ollama pull llama3.2
ollama serve
```

The app calls the local Ollama chat API at:

```text
http://localhost:11434/api/chat
```

If Ollama is not running, StayRanker automatically falls back to deterministic parsing and ranking.

## Run Streamlit

```bash
cd ~/Desktop/coldstart-booking-ranker
streamlit run app.py
```

If `data/hotels.csv` is missing, the app generates synthetic hotel inventory automatically.

## Synthetic Data

`src/data_generator.py` creates at least 200 hotels across Amsterdam, Paris, London, Barcelona, and Rome with realistic fields:

- price per night
- review score
- distance from center
- property type
- amenities
- cancellation and breakfast flags
- popularity, segment-fit, availability, margin, and cancellation-risk scores

## Layer 1: Intent Understanding

`src/trip_parser.py` asks Ollama to extract structured trip intent from natural language. It supports follow-up refinements such as:

- "Show me cheaper options"
- "Only show apartments"
- "I want something closer to the city centre"
- "Remove hostels"
- "Free cancellation is important"
- "Show more luxury options"

If Ollama fails, a rule-based fallback parser updates the prior session context.

## Layer 2: Simulated Two-Tower Retrieval

`src/two_tower_retriever.py` simulates the two-tower retrieval pattern used in large recommendation systems.

The user/trip tower encodes:

- budget
- city
- trip type
- amenities
- free cancellation
- breakfast
- guests
- nights
- distance preference

The hotel/property tower encodes:

- price
- review score
- distance
- property type
- amenities
- cancellation and breakfast flags
- popularity
- segment-fit scores
- availability

Cosine similarity retrieves broad candidate hotels before ranking.

## Layer 3: Ollama Proxy Ranking

`src/ollama_ranker.py` sends structured trip context and retrieved candidates to Ollama. Ollama acts as a proxy cold-start ranking model and returns JSON scores for:

- intent match
- predicted click probability
- predicted booking probability
- trust
- cancellation risk
- price fit
- location fit
- explanation

This is intentionally a POC proxy, not a production ML ranker.

## Layer 4: Business Re-ranking

`src/business_reranker.py` computes:

```text
final_score =
0.35 * predicted_booking_probability
+ 0.20 * intent_match_score
+ 0.15 * trust_score
+ 0.10 * retrieval_similarity_score
+ 0.10 * margin_score
+ 0.10 * availability_score
- 0.20 * cancellation_risk
```

It then applies product guardrails:

- remove very low availability hotels
- penalize hotels more than 30% above budget
- penalize high cancellation risk
- boost exact amenity matches
- boost free cancellation and breakfast when requested
- ensure top-10 property type diversity
- keep results in the selected city

## Production Upgrade Path

Future production versions would:

- train a true two-tower retrieval model on search, impression, click, and booking data
- replace the Ollama proxy ranker with LightGBM, XGBoost, or LambdaMART
- train labels from impressions, clicks, bookings, cancellations, reviews, support contacts, and repeat behavior
- add online A/B testing, CUPED variance reduction, and triggered-user experiment analysis
- monitor trust, cancellation-adjusted conversion, guest satisfaction, supply diversity, and long-term customer value


## Screenshots

<img width="1198" height="1466" alt="image" src="https://github.com/user-attachments/assets/d27a3eb8-ce6d-40ec-a6d4-16fb503c8a1d" />
<img width="1198" height="1466" alt="image" src="https://github.com/user-attachments/assets/2079dc8a-77d1-4b30-bdad-926c8de14700" />
<img width="1198" height="1466" alt="image" src="https://github.com/user-attachments/assets/e0cd9e43-6b23-49e2-bd8f-af3c88b0b3b2" />
<img width="1178" height="1600" alt="image" src="https://github.com/user-attachments/assets/add0747f-b4de-48ae-9a57-64a0db158d49" />




