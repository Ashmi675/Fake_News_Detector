import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle

# Load dataset
df = pd.read_csv("data/fake_or_real_news.csv")

# Text & labels
X = df["text"]
y = df["label"]  # fake = 0, real = 1 (or whatever your dataset uses)

# Vectorize
tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
X_vec = tfidf.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42)

# Train model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# Save vectorizer + model
with open("model/tfidf.pkl", "wb") as f:
    pickle.dump(tfidf, f)

with open("model/fake_news_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Training complete. Model saved in /model directory.")
