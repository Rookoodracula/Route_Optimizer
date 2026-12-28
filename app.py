import base64
import streamlit as st
import pandas as pd
from importlib import import_module

# Load scikit-learn components dynamically so environments with incomplete
# type/source indexing do not flag these imports as unresolved.
TfidfVectorizer = import_module("sklearn.feature_extraction.text").TfidfVectorizer
cosine_similarity = import_module("sklearn.metrics.pairwise").cosine_similarity

st.set_page_config(page_title = "AI India Travel Planner", layout = "wide")
def render_banner(image_path: str, title: str, subtitle: str):
    with open(image_path, "rb") as img_file:
        encoded = base64.b64encode(img_file.read()).decode()

    banner_html = f"""
    <style>
        .hero-banner {{
            background-image: linear-gradient(rgba(0, 0, 0, 0.45), rgba(0, 0, 0, 0.60)),
                              url("data:image/jpeg;base64,{encoded}");
            background-size: cover;
            background-position: center;
            border-radius: 14px;
            padding: 60px 30px;
            text-align: center;
            margin-bottom: 24px;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
        }}
        .hero-banner h1 {{
            color: #ffffff;
            font-size: 2.5rem;
            font-weight: 700;
            margin: 0 0 10px 0;
            text-shadow: 0 2px 4px rgba(0, 0, 0, 0.5);
        }}
        .hero-banner p {{
            color: #f0f0f0;
            font-size: 1.1rem;
            margin: 0;
            text-shadow: 0 1px 3px rgba(0, 0, 0, 0.5);
        }}
    </style>
    <div class="hero-banner">
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """
    st.markdown(banner_html, unsafe_allow_html=True)

render_banner(
    image_path="bannerimg.jpg",
    title="AI-Powered India Travel Itinerary & Recommender",
    subtitle="Powered by TF-IDF Content-Based Filtering & Time-Slot Itinerary Optimization",
)

def load_data():
    df = pd.read_csv("destinations_cleaned.csv")
    df["Weekly Off"] = df["Weekly Off"].fillna("None")
    return df

df = load_data()

st.sidebar.header("Plan your Trip")
zone = st.sidebar.selectbox("Select Zone", options = ["All"] + sorted(df['Zone'].unique().tolist()))

zone_df = df if zone == "All" else df[df['Zone'] == zone]
states = sorted(zone_df['State'].unique().tolist())
selected_states = st.sidebar.multiselect("Select States", options = ["All"] + states)

state_df = zone_df if not selected_states or "All" in selected_states else zone_df[zone_df["State"].isin(selected_states)]
cities = sorted(state_df["City"].unique().tolist())
selected_cities = st.sidebar.multiselect("Select City (optional)", options=cities)

filtered = state_df if not selected_cities else state_df[state_df["City"].isin(selected_cities)]

num_days = st.sidebar.slider("Number of Days", 1, 7, 3)
max_budget = st.sidebar.slider("Max Entry Fee per Spot (INR)", 0, int(df["Entrance Fee in INR"].max()), 500, step=50)
dslr_only = st.sidebar.checkbox("DSLR Allowed Only")
min_rating = st.sidebar.slider("Minimum Google Rating", 1.0, 5.0, 4.0, step=0.1)

filtered = filtered[
    (filtered["Entrance Fee in INR"] <= max_budget) &
    (filtered["Google review rating"] >= min_rating)
]
if dslr_only:
    filtered = filtered[filtered["DSLR Allowed"] == "Yes"]

# Tabs for Planner vs ML Recommender
tab1, tab2 = st.tabs(["Day-by-Day Itinerary", "Find Similar Places (ML)"])

with tab1:
    if filtered.empty:
        st.warning("No destinations match your filters. Try relaxing budget or rating.")
    else:
        time_order = {"Morning": 1, "Afternoon": 2, "Evening": 3, "Night": 4, "All": 2}
        plan_df = filtered.copy()
        plan_df["time_rank"] = plan_df["Best Time to visit"].map(time_order).fillna(2)
        plan_df = plan_df.sort_values(by=["Google review rating", "time_rank"], ascending=[False, True])

        days = []
        current_day = 1
        current_hrs = 0.0
        for i, (_, row) in enumerate(plan_df.iterrows()):
            r = row.to_dict()
            r["Day"] = (i % num_days) + 1
            days.append(r)

        itinerary = pd.DataFrame(days).sort_values(by=["Day", "time_rank"])

        c1, c2, c3 = st.columns(3)
        c1.metric("Spots Planned", len(itinerary))
        c2.metric("Total Visit Hours", f"{itinerary['time needed to visit in hrs'].sum():.1f} hrs")
        c3.metric("Total Entry Fees", f"₹{int(itinerary['Entrance Fee in INR'].sum())}")

        for day in sorted(itinerary["Day"].unique()):
            day_df = itinerary[itinerary["Day"] == day]
            with st.expander(f"Day {day} ({len(day_df)} stops)", expanded=True):
                for _, row in day_df.iterrows():
                    st.markdown(
                        f"**{row['Name']}** ({row['City']}, {row['State']}) — ⭐ **{row['Google review rating']}**  \n"
                        f"`{row['Type']}` · *{row['Significance']}* · Best: **{row['Best Time to visit']}** · "
                        f"{row['time needed to visit in hrs']} hrs · ₹{row['Entrance Fee in INR']} · "
                        f"DSLR: {row['DSLR Allowed']} · Weekly Off: {row['Weekly Off']}"
                    )

        st.download_button(
            "Download Itinerary CSV",
            data=itinerary.to_csv(index=False).encode("utf-8"),
            file_name="my_india_itinerary.csv",
            mime="text/csv",
        )

with tab2:
    st.subheader("Discover Similar Destinations Across India")
    selected_place = st.selectbox("Pick a place you like:", options=sorted(df["Name"].unique()))
    top_n = st.slider("Number of Recommendations", 3, 10, 5)

    tfidf = TfidfVectorizer(stop_words="english")
    matrix = tfidf.fit_transform(df["ml_features"])
    sim = cosine_similarity(matrix, matrix)

    idx = df[df["Name"] == selected_place].index[0]
    scores = sorted(list(enumerate(sim[idx])), key=lambda x: x[1], reverse=True)[1 : top_n + 1]
    rec_df = df.loc[[i[0] for i in scores], [
        "Name", "City", "State", "Type", "Significance",
        "Google review rating", "Entrance Fee in INR", "Best Time to visit"
    ]].copy()
    rec_df["Similarity Score"] = [round(i[1], 3) for i in scores]
    st.dataframe(rec_df, use_container_width=True, hide_index=True)