import streamlit as st
import pickle
import pandas as pd

# Load model + vectorizer
with open("model/tfidf.pkl", "rb") as f:
    tfidf = pickle.load(f)

with open("model/fake_news_model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("📰 Fake News Detector")

# ---- SINGLE HEADLINE PREDICTION ----
st.header("Check a news headline")

headline = st.text_area("Enter headline text here")

if st.button("Predict"):
    if headline.strip() == "":
        st.warning("Please enter a headline.")
    else:
        vec = tfidf.transform([headline])
        pred = model.predict(vec)[0]
        proba = model.predict_proba(vec)[0]

        label = "Real News" if pred == 1 else "Fake News"
        confidence = round(max(proba) * 100, 2)

        st.write(f"### Prediction: **{label}**")
        st.write(f"### Confidence: **{confidence}%**")

# ---- BATCH CSV PREDICTION ----
st.header("Batch Check (CSV Upload)")
uploaded = st.file_uploader("Upload CSV with a 'text' column", type=["csv"])

if uploaded:
    df = pd.read_csv(uploaded)

    if "text" not in df.columns:
        st.error("CSV must contain a column named 'text'")
    else:
        df_vec = tfidf.transform(df["text"])
        preds = model.predict(df_vec)
        df["prediction"] = ["Real" if p == 1 else "Fake" for p in preds]

        st.write("### Results")
        st.dataframe(df)

        st.download_button("Download Results CSV",
                           df.to_csv(index=False),
                           file_name="predictions.csv")
