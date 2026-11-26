
import streamlit as st
import joblib
from pathlib import Path

# Get the current app directory
BASE_DIR = Path(__file__).resolve().parent

# Load model and vectorizer
model = joblib.load(BASE_DIR / "sentiment_model.pkl")
vectorizer = joblib.load(BASE_DIR / "sentiment_vectorizer.pkl")


# Initialize session state
if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "probabilities" not in st.session_state:
    st.session_state.probabilities = None

# Clear function
def clear_review():
    st.session_state.review_input = ""
    st.session_state.prediction = None
    st.session_state.probabilities = None

# Custom CSS
st.markdown("""
<style>
.stApp {
    background-color: #f5f7fb;
}

.main-title {
    text-align: center;
    color: #263859;
    font-size: 38px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: #667085;
    font-size: 17px;
}

.stTextArea textarea {
    border-radius: 12px;
    border: 1px solid #ccd5e0;
}

.stButton button {
    width: 100%;
    border-radius: 10px;
    height: 45px;
    font-size: 16px;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown(
    '<p class="main-title">🍽️ Restaurant Sentiment Analysis</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Discover the sentiment behind your restaurant reviews.</p>',
    unsafe_allow_html=True
)

st.divider()

# Review input
st.subheader("Write Your Review")

review = st.text_area(
    "Enter your restaurant experience:",
    placeholder="Example: The food was delicious and the service was excellent...",
    height=150,
    key="review_input"
)

# Buttons
col1, col2 = st.columns(2)

with col1:
    analyze = st.button("Analyze Sentiment", use_container_width=True)

with col2:
    st.button("Clear Review", on_click=clear_review, use_container_width=True)

# Prediction
if analyze:

    if review.strip() == "":
        st.warning("Please enter a review first.")

    else:
        review_vector = vectorizer.transform([review])

        st.session_state.prediction = model.predict(review_vector)[0]
        st.session_state.probabilities = model.predict_proba(review_vector)[0]

# Display result
if st.session_state.prediction is not None:

    st.divider()
    st.subheader("Analysis Result")

    prediction = st.session_state.prediction
    probabilities = st.session_state.probabilities

    if prediction == 1:
        st.success("😊 Positive Review!")
    else:
        st.error("😞 Negative Review!")

    st.subheader("Prediction Confidence")

    st.write(f"Negative: {probabilities[0] * 100:.2f}%")
    st.progress(float(probabilities[0]))

    st.write(f"Positive: {probabilities[1] * 100:.2f}%")
    st.progress(float(probabilities[1]))

st.divider()

st.caption("Built with Python, Streamlit and Machine Learning.")
