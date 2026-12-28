# AI-Powered India Travel Itinerary & Recommender

An interactive web application built with **Python, Scikit-learn, Pandas, and Streamlit** that helps travelers generate balanced, day-by-day itineraries across India and discover similar destinations using content-based machine learning.

## Live Demo
> **App URL:** *https://routeoptimizer-9tktapzffne6prgmmcqrcs.streamlit.app/*

## Features
- **Custom Hero Banner & Responsive UI:** Styled header banner with a local background image encoded via Base64 and a mobile-friendly Streamlit layout.
- **Smart Itinerary Generator:** Filters 325 Indian tourist destinations by **Zone, State, City, Budget (Entry Fee), Minimum Google Rating, Trip Duration (1–7 days)**, and **DSLR Camera Allowance**, then schedules spots into daily blocks (Morning → Afternoon → Evening) while respecting an 8-hour/day visit cap.
- **ML Destination Recommender:** Uses **TF-IDF Vectorization** and **Cosine Similarity** on destination metadata (`Zone`, `State`, `City`, `Type`, `Significance`, `Best Time to visit`) to suggest similar attractions across India.
- **Downloadable Itinerary:** Export your generated day-by-day schedule as a clean CSV file in one click.

## Dataset
Based on the **Top Indian Places to Visit** dataset (`destinations_cleaned.csv`), covering:
- **325 destinations** across **33 states** and **214 cities** in India.
- Key attributes: `Zone`, `State`, `City`, `Name`, `Type`, `Significance`, `time needed to visit in hrs`, `Google review rating`, `Entrance Fee in INR`, `Weekly Off`, `DSLR Allowed`, and `Best Time to visit`.
- Data cleaning performed in Jupyter Notebook (`route_optimization.ipynb`): removed redundant index columns, standardized whitespace/labels in `Best Time to visit`, filled missing `Weekly Off` values, fixed minor state-name typos, and engineered the `ml_features` text column for TF-IDF modeling.

## Tech Stack
- **Language:** Python
- **Data Processing:** Pandas
- **Machine Learning:** Scikit-learn (`TfidfVectorizer`, `cosine_similarity`)
- **Frontend & Deployment:** Streamlit, Streamlit Community Cloud
- **Experimentation:** Jupyter Notebook

## Project Structure
```text
Route_Optimizer/
├── app.py                      # Main Streamlit web application
├── bannerimg.jpg               # Header banner background image
├── destinations_cleaned.csv    # Cleaned dataset used by the app
├── route_optimization.ipynb    # Data cleaning, EDA, and ML prototype
├── requirements.txt            # Python dependencies
├── .gitignore                  # Ignored local/cache files
└── README.md                   # Project documentation
