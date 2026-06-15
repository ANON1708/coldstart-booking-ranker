import json
from pathlib import Path
from textwrap import dedent

import pandas as pd
import streamlit as st

from src.business_reranker import business_rerank
from src.data_generator import load_or_generate_hotels
from src.ollama_ranker import rank_with_ollama
from src.trip_parser import parse_trip_query_with_ollama
from src.two_tower_retriever import retrieve_candidates_two_tower
from src.utils import AMENITIES, PROPERTY_TYPES, SUPPORTED_CITIES, TRIP_TYPES, default_context, review_label, split_amenities


st.set_page_config(page_title="StayRanker", page_icon="🏨", layout="wide")

DATA_PATH = Path("data/hotels.csv")
DEFAULT_QUERY = (
    "I'm going to Amsterdam with my girlfriend for 3 nights. Budget is €180 per night. "
    "I want something central, cute, highly rated, with breakfast and free cancellation."
)


def inject_css():
    st.markdown(
        """
        <style>
        .stApp { background: #f4f7fb; color: #172033; }
        .topbar {
            background: linear-gradient(90deg, #003b95 0%, #0057c2 100%);
            color: white;
            padding: 22px 28px;
            border-radius: 0 0 10px 10px;
            margin: -48px -16px 18px -16px;
        }
        .topbar h1 { margin: 0; font-size: 30px; letter-spacing: 0; }
        .topbar p { margin: 6px 0 0; color: #dceaff; }
        .search-panel {
            background: #febb02;
            border: 1px solid #e4a700;
            border-radius: 8px;
            padding: 16px;
            margin-bottom: 16px;
        }
        .hotel-card {
            background: white;
            border: 1px solid #d7deea;
            border-radius: 8px;
            padding: 16px;
            margin: 0 0 14px;
            box-shadow: 0 1px 2px rgba(20, 32, 50, 0.05);
        }
        .hotel-grid {
            display: grid;
            grid-template-columns: 148px minmax(0, 1fr) 190px;
            gap: 16px;
            align-items: stretch;
        }
        .image-block {
            min-height: 148px;
            border-radius: 8px;
            background: linear-gradient(135deg, #dceeff 0%, #ffffff 48%, #ffe58a 100%);
            border: 1px solid #c8d7eb;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 46px;
        }
        .hotel-name { color: #003b95; margin: 0 0 4px; font-size: 22px; }
        .muted { color: #5e6a7d; font-size: 14px; }
        .badge-row { display: flex; flex-wrap: wrap; gap: 6px; margin: 10px 0; }
        .trust-badge {
            background: #eaf7ed;
            color: #0b6b2b;
            border: 1px solid #b9e6c3;
            border-radius: 4px;
            padding: 3px 7px;
            font-size: 12px;
            font-weight: 600;
        }
        .neutral-badge {
            background: #edf3ff;
            color: #003b95;
            border: 1px solid #c7dcff;
            border-radius: 4px;
            padding: 3px 7px;
            font-size: 12px;
            font-weight: 600;
        }
        .review-badge {
            background: #003b95;
            color: white;
            border-radius: 6px 6px 6px 0;
            padding: 6px 8px;
            display: inline-block;
            font-weight: 700;
        }
        .price { font-size: 24px; font-weight: 800; color: #172033; }
        .score-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 8px;
            margin-top: 10px;
        }
        .score-tile {
            background: #f7f9fd;
            border: 1px solid #e1e8f2;
            border-radius: 6px;
            padding: 8px;
        }
        .score-tile span { display: block; color: #66758a; font-size: 12px; }
        .score-tile strong { color: #172033; font-size: 15px; }
        .cta {
            background: #0071c2;
            color: white;
            border-radius: 5px;
            padding: 10px 12px;
            text-align: center;
            font-weight: 700;
            margin-top: 10px;
        }
        @media (max-width: 900px) {
            .hotel-grid { grid-template-columns: 1fr; }
            .score-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_state():
    if "context" not in st.session_state:
        st.session_state.context = default_context()
    if "query" not in st.session_state:
        st.session_state.query = DEFAULT_QUERY
    if "query_input" not in st.session_state:
        st.session_state.query_input = st.session_state.query
    if "results" not in st.session_state:
        st.session_state.results = None
    if "candidates" not in st.session_state:
        st.session_state.candidates = pd.DataFrame()
    if "model_output" not in st.session_state:
        st.session_state.model_output = {}
    if "results_context_signature" not in st.session_state:
        st.session_state.results_context_signature = None
    if "results_context" not in st.session_state:
        st.session_state.results_context = None
    sync_filter_state_from_context(st.session_state.context)


def context_signature(context):
    keys = [
        "city",
        "budget_per_night",
        "nights",
        "guests",
        "trip_type",
        "preferred_amenities",
        "free_cancellation",
        "breakfast",
        "max_distance_from_center_km",
        "selected_property_types",
        "excluded_property_types",
    ]
    snapshot = {key: context.get(key) for key in keys}
    return json.dumps(snapshot, sort_keys=True)


def sync_filter_state_from_context(context):
    defaults = {
        "filter_city": context["city"],
        "filter_budget": int(context["budget_per_night"]),
        "filter_nights": int(context["nights"]),
        "filter_guests": int(context["guests"]),
        "filter_trip_type": context["trip_type"],
        "filter_amenities": context.get("preferred_amenities", []),
        "filter_free_cancel": bool(context.get("free_cancellation", False)),
        "filter_breakfast": bool(context.get("breakfast", False)),
        "filter_max_distance": float(context["max_distance_from_center_km"]),
        "filter_property_types": context.get("selected_property_types", []),
        "filter_exclude_hostels": "hostel" in context.get("excluded_property_types", []),
        "model_name": st.session_state.get("model_name", "llama3.2"),
        "max_candidates": int(st.session_state.get("max_candidates", 40)),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def apply_pending_filter_state():
    pending_context = st.session_state.pop("pending_filter_context", None)
    if pending_context:
        update_filter_state_from_context(pending_context)
    pending_query = st.session_state.pop("pending_query", None)
    if pending_query is not None:
        st.session_state.query_input = pending_query


def render_header():
    st.markdown(
        """
        <div class="topbar">
            <h1>StayRanker: Cold-Start Hotel Recommendations</h1>
            <p>A travel booking recommendation POC for first-time users with no history.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def sidebar_controls(context):
    with st.sidebar:
        st.header("Filters")
        model_name = st.text_input("Ollama model", key="model_name")
        city = st.selectbox("Destination city", SUPPORTED_CITIES, key="filter_city")
        budget = st.slider("Budget per night (€)", 35, 800, step=5, key="filter_budget")
        nights = st.number_input("Nights", min_value=1, max_value=30, key="filter_nights")
        guests = st.number_input("Guests", min_value=1, max_value=10, key="filter_guests")
        trip_type = st.selectbox("Trip type", TRIP_TYPES, key="filter_trip_type")
        amenities = st.multiselect("Preferred amenities", AMENITIES, key="filter_amenities")
        free_cancel = st.checkbox("Free cancellation", key="filter_free_cancel")
        breakfast = st.checkbox("Breakfast included", key="filter_breakfast")
        max_distance = st.slider("Max distance from centre (km)", 0.5, 12.0, step=0.5, key="filter_max_distance")
        property_types = st.multiselect("Property types", PROPERTY_TYPES, key="filter_property_types")
        exclude_hostels = st.checkbox("Exclude hostels", key="filter_exclude_hostels")
        max_candidates = st.slider("Candidates to retrieve", 25, 40, key="max_candidates")
        find = st.button("Find stays", type="primary", use_container_width=True)

    updated_context = {
        **context,
        "city": city,
        "budget_per_night": budget,
        "nights": int(nights),
        "guests": int(guests),
        "trip_type": trip_type,
        "preferred_amenities": amenities,
        "free_cancellation": free_cancel,
        "breakfast": breakfast,
        "max_distance_from_center_km": max_distance,
        "selected_property_types": property_types,
        "excluded_property_types": ["hostel"] if exclude_hostels else [],
    }
    return updated_context, model_name, max_candidates, find


def update_filter_state_from_context(context):
    st.session_state.filter_city = context["city"]
    st.session_state.filter_budget = int(context["budget_per_night"])
    st.session_state.filter_nights = int(context["nights"])
    st.session_state.filter_guests = int(context["guests"])
    st.session_state.filter_trip_type = context["trip_type"]
    st.session_state.filter_amenities = context.get("preferred_amenities", [])
    st.session_state.filter_free_cancel = bool(context.get("free_cancellation", False))
    st.session_state.filter_breakfast = bool(context.get("breakfast", False))
    st.session_state.filter_max_distance = float(context["max_distance_from_center_km"])
    st.session_state.filter_property_types = context.get("selected_property_types", [])
    st.session_state.filter_exclude_hostels = "hostel" in context.get("excluded_property_types", [])


def run_recommendation(hotels_df, context, model_name, max_candidates):
    candidates = retrieve_candidates_two_tower(hotels_df, context, max_candidates=max_candidates)
    model_output = rank_with_ollama(candidates, context, model_name)
    results = business_rerank(model_output, candidates, context)
    st.session_state.context = context
    st.session_state.candidates = candidates
    st.session_state.model_output = model_output
    st.session_state.results = results
    st.session_state.results_context = dict(context)
    st.session_state.results_context_signature = context_signature(context)


def parse_query_and_update_filters(query, model_name):
    parsed = parse_trip_query_with_ollama(query, model_name, st.session_state.context)
    st.session_state.context = parsed
    st.session_state.query = query
    st.session_state.pending_filter_context = parsed
    return parsed


def badges_for(row):
    badges = []
    if row["free_cancellation"]:
        badges.append("Free cancellation")
    if row["breakfast_included"]:
        badges.append("Breakfast included")
    if row["distance_from_center_km"] <= 2.0:
        badges.append("Great location")
    if row["couple_friendly_score"] >= 0.70:
        badges.append("Good for couples")
    if row["budget_score"] >= 0.66:
        badges.append("Budget fit")
    if row["cancellation_risk"] <= 0.30:
        badges.append("Low cancellation risk")
    badges.append("Recommended for your trip")
    return badges


def render_hotel_card(row, nights):
    amenities = ", ".join(split_amenities(row["amenities"])[:6])
    total_price = int(row["price_per_night"]) * int(nights)
    badge_html = "".join(f'<span class="trust-badge">{badge}</span>' for badge in badges_for(row))
    warning = f"<p style='color:#9b5400;font-weight:700;'>{row['risk_warning']}</p>" if row.get("risk_warning") else ""
    st.markdown(
        dedent(
            f"""
            <div class="hotel-card">
                <div class="hotel-grid">
                    <div class="image-block">🏨</div>
                    <div>
                        <h3 class="hotel-name">{row['hotel_name']}</h3>
                        <div class="muted">{row['city']} · {row['property_type'].title()} · {row['distance_from_center_km']:.1f} km from centre</div>
                        <div class="badge-row">{badge_html}</div>
                        <p><strong>Amenities:</strong> {amenities}</p>
                        <p>{row['explanation']}</p>{warning}
                        <div class="score-grid">
                            <div class="score-tile"><span>Final score</span><strong>{row['final_score']:.2f}</strong></div>
                            <div class="score-tile"><span>Retrieval</span><strong>{row['retrieval_similarity_score']:.2f}</strong></div>
                            <div class="score-tile"><span>Booking prob.</span><strong>{row['predicted_booking_probability']:.2f}</strong></div>
                            <div class="score-tile"><span>Trust</span><strong>{row['trust_score']:.2f}</strong></div>
                        </div>
                    </div>
                    <div>
                        <div class="review-badge">{row['review_score']:.1f} {review_label(row['review_score'])}</div>
                        <p class="muted" style="margin-top:12px;">{nights} nights, {st.session_state.context.get('guests', 2)} guests</p>
                        <div class="price">€{total_price}</div>
                        <div class="muted">€{int(row['price_per_night'])} per night</div>
                        <p class="muted">Cancellation risk: {row['cancellation_risk']:.2f}</p>
                        <div class="cta">View deal</div>
                    </div>
                </div>
            </div>
            """
        ).strip(),
        unsafe_allow_html=True,
    )


def search_tab(hotels_df):
    apply_pending_filter_state()
    context, model_name, max_candidates, find_clicked = sidebar_controls(st.session_state.context)

    st.markdown('<div class="search-panel">', unsafe_allow_html=True)
    with st.form("trip_search_form", clear_on_submit=False):
        query = st.text_area(
            "Search",
            placeholder="Tell us what kind of stay you want...",
            height=110,
            label_visibility="collapsed",
            key="query_input",
        )
        col1, col2 = st.columns([1, 1])
        parse_clicked = col1.form_submit_button("Parse trip request", use_container_width=True)
        prompt_find_clicked = col2.form_submit_button("Find stays from prompt", type="primary", use_container_width=True)
    col3, col4 = st.columns([1, 1])
    sample_clicked = col3.button("Use sample request", use_container_width=True)
    clear_clicked = col4.button("Reset context", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    if sample_clicked:
        query = DEFAULT_QUERY
        st.session_state.query = query
        st.session_state.pending_query = query
        st.rerun()
    if clear_clicked:
        st.session_state.context = default_context()
        st.session_state.query = DEFAULT_QUERY
        st.session_state.pending_query = DEFAULT_QUERY
        st.session_state.results = None
        st.session_state.results_context = None
        st.session_state.results_context_signature = None
        st.session_state.pending_filter_context = st.session_state.context
        st.rerun()
    if parse_clicked:
        parse_query_and_update_filters(query, model_name)
        st.rerun()
    if prompt_find_clicked:
        parsed_context = parse_query_and_update_filters(query, model_name)
        run_recommendation(hotels_df, parsed_context, model_name, max_candidates)
        st.rerun()
    if find_clicked:
        st.session_state.context = context
        run_recommendation(hotels_df, context, model_name, max_candidates)

    st.caption("Try follow-ups like: Show me cheaper options · Only show apartments · Remove hostels · Free cancellation is important")

    current_signature = context_signature(st.session_state.context)
    if st.session_state.results is None or st.session_state.results_context_signature != current_signature:
        run_recommendation(hotels_df, st.session_state.context, model_name, max_candidates)

    results = st.session_state.results
    if results is None or results.empty:
        st.warning("No matching stays found. Try widening the distance, budget, or property type filters.")
        return

    result_context = st.session_state.results_context or st.session_state.context
    st.subheader(f"Top stays in {result_context['city']}")
    for _, row in results.iterrows():
        render_hotel_card(row, result_context["nights"])

    with st.expander("Why these stays were recommended"):
        ranking_model = "fallback deterministic ranker" if st.session_state.model_output.get("used_fallback") else "Ollama proxy ranker"
        st.write(f"Ranking source: {ranking_model}.")
        st.write(
            "The app parsed the trip request into destination, budget, stay length, guest count, trip type, amenities, cancellation preference, breakfast preference, and distance preference."
        )
        st.write(
            "Candidates are first retrieved with the simulated two-tower similarity layer, then scored by the ranking model, then adjusted with availability, budget, trust, cancellation-risk, amenity, and diversity rules."
        )
        st.write(
            "Current intent: "
            f"{st.session_state.context['city']}, {st.session_state.context['nights']} nights, "
            f"{st.session_state.context['guests']} guests, €{st.session_state.context['budget_per_night']} per night, "
            f"{st.session_state.context['trip_type']} trip."
        )


def architecture_tab():
    st.header("Model Architecture Details")
    context = st.session_state.context
    candidates = st.session_state.candidates
    model_output = st.session_state.model_output
    results = st.session_state.results

    st.subheader("Layer 1: Intent understanding")
    st.write("The natural-language request is converted into structured trip intent for cold-start personalization.")
    st.json({"raw_user_query": st.session_state.query, "parsed_trip_context": context})
    st.write("Inferred trip intent:", model_output.get("inferred_trip_intent", "not run yet"))
    st.write("Ranking priorities:", model_output.get("ranking_priorities", context.get("ranking_priorities", [])))

    st.subheader("Layer 2: Candidate generation / two-tower retrieval")
    st.write(
        "The user/trip tower creates a context vector from budget, trip type, city, amenities, cancellation, breakfast, guests, nights, and distance preference. "
        "The hotel/property tower creates vectors from hotel price, review, location, property type, amenities, availability, popularity, and segment-fit scores. "
        "Cosine similarity retrieves broad candidates before expensive ranking."
    )
    if not candidates.empty:
        st.dataframe(
            candidates[
                [
                    "hotel_id",
                    "hotel_name",
                    "property_type",
                    "price_per_night",
                    "review_score",
                    "distance_from_center_km",
                    "retrieval_similarity_score",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Layer 3: Ranking model")
    if model_output:
        st.write("Ranking source:", "Fallback deterministic model" if model_output.get("used_fallback") else "Ollama proxy ranker")
        st.json(model_output.get("raw_ollama_output", model_output))

    st.subheader("Layer 4: Business re-ranking")
    st.code(
        """final_score =
0.35 * predicted_booking_probability
+ 0.20 * intent_match_score
+ 0.15 * trust_score
+ 0.10 * retrieval_similarity_score
+ 0.10 * margin_score
+ 0.10 * availability_score
- 0.20 * cancellation_risk""",
        language="text",
    )
    st.write(
        "Rules applied: availability floor, city relevance, budget penalty, cancellation-risk penalty, amenity boosts, free-cancellation and breakfast boosts, and top-10 property-type diversity."
    )
    if results is not None and not results.empty:
        st.dataframe(
            results[
                [
                    "hotel_id",
                    "hotel_name",
                    "property_type",
                    "price_per_night",
                    "final_score",
                    "predicted_booking_probability",
                    "trust_score",
                    "cancellation_risk",
                    "score_breakdown",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )


def pm_notes_tab():
    st.header("PM Case Notes")
    st.markdown(
        """
        **Cold-start problem**  
        A first-time traveler has no booking, click, wishlist, loyalty, or profile history. The product cannot rely on collaborative filtering from that user's past behavior, so the current trip request becomes the strongest personalization signal.

        **Why trip context matters**  
        Destination, budget, party size, trip type, cancellation preference, amenity needs, and distance tolerance reveal immediate intent. A couple city break, a business trip, and a family stay should not receive the same ranking even if they search the same city.

        **Why retrieval and ranking are separate**  
        Candidate generation quickly narrows thousands of properties to a relevant set. Ranking then spends more modeling effort on a smaller set and optimizes predicted booking likelihood, trust, price fit, location fit, and risk.

        **How two-tower retrieval works**  
        A user/trip tower embeds the search context. A hotel/property tower embeds each property. Similar vectors are retrieved with cosine similarity. This POC simulates that architecture transparently with engineered vectors.

        **Why Ollama is a proxy ranker**  
        Ollama provides a local stand-in for a cold-start ranking model that reasons over structured candidates. In production, this should be replaced by trained LightGBM, XGBoost, or LambdaMART models using impression, click, booking, cancellation, review, and customer support labels.

        **Why business re-ranking is needed**  
        Pure model scores can over-optimize for short-term clicks. Travel marketplaces need guardrails for availability, cancellation risk, price fit, trust, customer satisfaction, supply diversity, and margin.

        **Why CTR alone is dangerous**  
        A hotel can attract clicks with a low visible price while producing cancellations, bad stays, hidden fees, or poor conversion. A senior PM should frame success around booking conversion, repeat trust, cancellation-adjusted value, guest satisfaction, and marketplace health.

        **Interview framing**  
        Present this as a layered ranking product: intent understanding, scalable retrieval, ranking optimization, and business re-ranking. Emphasize measurable hypotheses, online experimentation, guardrail metrics, and a path from POC logic to trained production models.
        """
    )


def main():
    inject_css()
    init_state()
    hotels_df = load_or_generate_hotels(str(DATA_PATH))
    render_header()

    tabs = st.tabs(["Search Stays", "Model Architecture Details", "PM Case Notes"])
    with tabs[0]:
        search_tab(hotels_df)
    with tabs[1]:
        architecture_tab()
    with tabs[2]:
        pm_notes_tab()


if __name__ == "__main__":
    main()
