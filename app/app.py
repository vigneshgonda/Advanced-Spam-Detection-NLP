import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

model = joblib.load(BASE_DIR / "models" / "best_spam_model.pkl")
tfidf = joblib.load(BASE_DIR / "models" / "tfidf_vectorizer.pkl")
encoder = joblib.load(BASE_DIR / "models" / "label_encoder.pkl")

st.set_page_config(
    page_title="Advanced SMS Spam Detection",
    page_icon="📩",
    layout="wide"
)

st.sidebar.title("📌 Project Info")
st.sidebar.info(
    """
    **Project:** Advanced SMS Spam Detection  
    **Domain:** NLP + Machine Learning  
    **Best Model:** SVM  
    **Accuracy:** 98.02%  
    **F1 Score:** 92.30%
    """
)

st.title("📩 Advanced SMS Spam Detection Dashboard")
st.write("Detect SMS spam using NLP, TF-IDF, Machine Learning, and Explainable AI.")

col1, col2, col3 = st.columns(3)
col1.metric("Best Model", "SVM")
col2.metric("Accuracy", "98.02%")
col3.metric("F1 Score", "92.30%")

st.markdown("---")

message = st.text_area("✍️ Enter SMS message:")

if st.button("Predict"):
    if message.strip() == "":
        st.warning("Please enter a message.")
    else:
        vector = tfidf.transform([message])
        prediction = model.predict(vector)
        result = encoder.inverse_transform(prediction)[0]

        st.subheader("Prediction Result")

        if result == "spam":
            st.error("🚨 This message is SPAM")
        else:
            st.success("✅ This message is HAM")

st.markdown("---")

st.subheader("📊 Model Comparison")
results_path = BASE_DIR / "outputs" / "reports" / "ml_model_comparison.csv"

if results_path.exists():
    results = pd.read_csv(results_path)
    st.dataframe(results, use_container_width=True)
else:
    st.warning("Model comparison report not found.")

st.subheader("📈 Visualizations")

figures = {
    "Spam vs Ham Distribution": "spam_vs_ham.png",
    "Character Count Boxplot": "character_boxplot.png",
    "Spam WordCloud": "spam_wordcloud.png",
    "Ham WordCloud": "ham_wordcloud.png",
    "Confusion Matrix": "confusion_matrix.png",
    "ROC Curve": "roc_curve.png",
}

for title, filename in figures.items():
    path = BASE_DIR / "outputs" / "figures" / filename
    if path.exists():
        st.write(f"### {title}")
        st.image(str(path), use_container_width=True)

st.markdown("---")

st.subheader("🧪 Sample Messages")

col1, col2 = st.columns(2)

with col1:
    st.write("Spam Example")
    st.code("Congratulations! You won a free prize. Click now.")

with col2:
    st.write("Ham Example")
    st.code("Hey, are you coming to class today?")