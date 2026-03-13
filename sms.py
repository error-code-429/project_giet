import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib

# -------- 1. Load CSV dataset (Kaggle SMS Spam) --------
df = pd.read_csv("D:\project giet\giet_hackathon\spam.csv", encoding="latin-1")

# Kaggle dataset columns: v1 (label), v2 (text)
df = df.rename(columns={"v1": "label", "v2": "text"})
df = df[["label", "text"]]  # drop extra unnamed columns

# Map labels to numeric
df["label"] = df["label"].map({"ham": 0, "spam": 1})

X = df["text"].astype(str)
y = df["label"]

# -------- 2. Train-test split --------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------- 3. TF-IDF Vectorizer (edge-friendly) --------
vectorizer = TfidfVectorizer(
    max_features=3000,      # keeps model small
    ngram_range=(1, 2),
    stop_words="english",
    lowercase=True
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# -------- 4. Train lightweight model --------
model = LogisticRegression(max_iter=1000, n_jobs=-1)
model.fit(X_train_vec, y_train)

# -------- 5. Evaluate --------
y_pred = model.predict(X_test_vec)
print("\n Model Evaluation:\n")
print(classification_report(y_test, y_pred))

# -------- 6. Save model --------
joblib.dump(model, "edge_sms_model.pkl")
joblib.dump(vectorizer, "edge_sms_vectorizer.pkl")
print("\n SMS edge model saved!")

# -------- 7. Terminal Testing --------
def predict_sms(text):
    vec = vectorizer.transform([text])
    probs = model.predict_proba(vec)[0]
    pred = model.predict(vec)[0]

    label = "SPAM / SCAM" if pred == 1 else "LEGIT"
    confidence = probs[pred] * 100

    return label, confidence

print("\n Test SMS in terminal (type 'exit' to quit)\n")

while True:
    sms = input("SMS: ")
    if sms.lower() == "exit":
        print("Exiting.")
        break

    label, confidence = predict_sms(sms)
    print(f" Prediction: {label}")
    print(f" Confidence: {confidence:.2f}%\n")
