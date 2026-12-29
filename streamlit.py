
import os
import requests
import streamlit as st

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

API_URL = os.getenv(
    "API_URL",
    "http://localhost:8000"
).rstrip("/")

st.set_page_config(
    page_title="Movie Box Office Revenue Predictor",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: white;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 800;
    color: #a78bfa;
}

.subtitle {
    text-align: center;
    font-size: 17px;
    color: #cbd5e1;
    margin-bottom: 30px;
}

div.stButton > button {
    background-color: #7c3aed;
    color: white;
    border-radius: 10px;
    height: 50px;
    font-weight: bold;
    width: 100%;
    border: none;
}

div.stButton > button:hover {
    background-color: #6d28d9;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. HEADER
# ==========================================

st.markdown(
    '<div class="main-title">🎬 MOVIE BOX OFFICE PREDICTOR</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Machine Learning Based Worldwide Revenue Prediction'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# 4. LANGUAGE CONVERSION
# ==========================================

LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "kn": "Kannada",
    "ja": "Japanese",
    "fr": "French",
    "es": "Spanish",
    "de": "German",
    "ko": "Korean",
    "zh": "Chinese",
    "ta": "Tamil",
    "te": "Telugu",
    "ml": "Malayalam",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
    "ar": "Arabic",
    "bn": "Bengali",
    "th": "Thai",
    "tr": "Turkish",
    "vi": "Vietnamese",
    "id": "Indonesian",
    "nl": "Dutch",
    "sv": "Swedish",
    "da": "Danish",
    "no": "Norwegian",
    "fi": "Finnish",
    "pl": "Polish",
    "cs": "Czech",
    "el": "Greek",
    "he": "Hebrew",
    "hu": "Hungarian",
    "ro": "Romanian",
    "uk": "Ukrainian",
    "fa": "Persian",
    "xx": "Unknown"
}


def get_language_name(code):

    code = str(code)

    if code in LANGUAGE_NAMES:
        return LANGUAGE_NAMES[code]

    if len(code) > 2:
        return code

    return code.upper()


# ==========================================
# 5. LOAD MODEL METADATA
# ==========================================

@st.cache_data(ttl=300)
def load_metadata():

    response = requests.get(
        f"{API_URL}/metadata",
        timeout=15
    )

    response.raise_for_status()

    return response.json()


try:

    metadata = load_metadata()

except requests.RequestException:

    st.error(
        "Unable to connect to the prediction server. "
        "Please start the FastAPI backend."
    )

    st.stop()


options = metadata["options"]


# ==========================================
# 6. MOVIE INPUT FORM
# ==========================================

st.subheader("🎥 Enter Movie Details")

st.write(
    "Provide the following information to estimate worldwide revenue."
)

with st.form("movie_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        year = st.selectbox(
            "Release Year",
            options["Year"],
            index=len(options["Year"]) - 1
        )

        genres = st.selectbox(
            "Movie Genre",
            options["Genres"]
        )

        rating = st.number_input(
            "Movie Rating",
            min_value=0.0,
            max_value=10.0,
            value=7.0,
            step=0.1
        )

    with col2:

        vote_count = st.number_input(
            "Vote Count",
            min_value=0,
            value=1000,
            step=100
        )

        language = st.selectbox(
            "Original Language",
            options["Original_Language"],
            format_func=get_language_name
        )

        country = st.selectbox(
            "Production Country",
            options["Production_Countries"]
        )

    submitted = st.form_submit_button(
        "🚀 PREDICT WORLDWIDE REVENUE",
        use_container_width=True
    )


# ==========================================
# 7. PREDICTION
# ==========================================

if submitted:

    input_data = {
        "Year": int(year),
        "Genres": genres,
        "Rating": float(rating),
        "Vote_Count": float(vote_count),
        "Original_Language": language,
        "Production_Countries": country
    }

    try:

        with st.spinner("Calculating predicted revenue..."):

            response = requests.post(
                f"{API_URL}/predict",
                json=input_data,
                timeout=60
            )

            response.raise_for_status()

            result = response.json()

            revenue = float(
                result["predicted_worldwide_revenue"]
            )

        # Save result in session state
        st.session_state["predicted_revenue"] = revenue

    except requests.RequestException:

        st.error(
            "Prediction failed. Please check the backend connection."
        )


# ==========================================
# 8. FULL-WIDTH REVENUE DISPLAY
# ==========================================

if "predicted_revenue" in st.session_state:

    revenue = st.session_state["predicted_revenue"]

    st.divider()

    st.subheader("💰 Predicted Movie Revenue")

    st.metric(
        label="WORLDWIDE REVENUE (USD)",
        value=f"${revenue:,.2f}",
        border=True
    )


# ==========================================
# 9. MODEL INFORMATION
# ==========================================

st.divider()

st.subheader("📊 Model Information")

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Algorithm",
        "Extra Trees"
    )

with col2:

    st.metric(
        "Dataset Records",
        f"{metadata['rows_used']:,}"
    )

with col3:

    st.metric(
        "Prediction Target",
        "Worldwide Revenue"
    )


# ==========================================
# 10. FOOTER
# ==========================================

st.divider()

st.caption(
    "Made with Python, Machine Learning and Streamlit"
)

