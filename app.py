import re
import joblib
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Page configuration
st.set_page_config(
    page_title="Sentiment Analyzer",
    page_icon="🎬",
    layout="centered",
)

# Exact same preprocessing from the notebook
STOP_WORDS = set(ENGLISH_STOP_WORDS) - {"not", "no", "never", "nor"}


def clean_text(text: str) -> str:
    text = text.lower()                                 # Lowercase
    text = re.sub(r"<.*?>", " ", text)                  # Remove HTML tags
    text = re.sub(r"[^a-z\s]", " ", text)               # Remove punctuation & numbers
    tokens = text.split()                               # Tokenize into words
    tokens = [w for w in tokens if w not in STOP_WORDS] # Remove stopwords
    return " ".join(tokens)


@st.cache_resource
def load_model_bundle(path: str = "best_sentiment_model.pkl"):
    return joblib.load(path)


# Load model bundle
try:
    bundle = load_model_bundle()
    vectorizer = bundle["vectorizer"]
    model = bundle["model"]
    model_name = bundle.get("model_name", "Best Model")
    accuracy = bundle.get("accuracy", None)
    f1_score = bundle.get("f1_score", None)
except FileNotFoundError:
    st.error(
        "Model file `best_sentiment_model.pkl` not found. "
        "Please make sure it is in the same directory as `app.py`."
    )
    st.stop()

# Sidebar with model info
with st.sidebar:
    st.header("Model Info")
    st.write(f"**Model:** {model_name}")
    if accuracy is not None:
        st.metric("Test Accuracy", f"{accuracy:.2%}")
    if f1_score is not None:
        st.metric("Test F1-Score", f"{f1_score:.2%}")
    st.markdown("---")
    st.caption(
        "Trained on the IMDB Movie Reviews dataset (~49.6k unique reviews). "
        "Negation words (`not`, `no`, `never`, `nor`) are preserved during preprocessing."
    )

# Main UI
st.title("🎬 Movie Review Sentiment Analysis")
st.write("Enter a movie review below to predict whether its sentiment is **Positive** or **Negative**.")

# Example quick-fill buttons
col1, col2 = st.columns(2)
if col1.button("Try Positive Example"):
    st.session_state["review_input"] = (
        "This movie was absolutely fantastic! Great acting and a gripping story."
    )
if col2.button("Try Negative Example"):
    st.session_state["review_input"] = (
        "Terrible film. Boring plot, awful dialogue, and a complete waste of two hours."
    )

user_review = st.text_area(
    "Movie Review",
    key="review_input",
    height=160,
    placeholder="Type or paste a movie review here...",
)

if st.button("Analyze Sentiment", type="primary"):
    if not user_review.strip():
        st.warning("Please enter a review first.")
    else:
        cleaned = clean_text(user_review)
        if not cleaned.strip():
            st.warning("No meaningful words left after cleaning. Try entering a longer review.")
        else:
            vec_input = vectorizer.transform([cleaned])
            pred = model.predict(vec_input)[0]
            probs = model.predict_proba(vec_input)[0]
            neg_prob, pos_prob = float(probs[0]), float(probs[1])

            st.markdown("### Result")
            if pred == 1:
                st.success(f"**Positive** 😊  (Confidence: {pos_prob:.2%})")
            else:
                st.error(f"**Negative** 😞  (Confidence: {neg_prob:.2%})")

            st.write("**Class Probabilities:**")
            st.progress(pos_prob, text=f"Positive: {pos_prob:.2%}")
            st.progress(neg_prob, text=f"Negative: {neg_prob:.2%}")

            with st.expander("View Preprocessed Text"):
                st.code(cleaned, language="text")