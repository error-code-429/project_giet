import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib

# -------- 1. Load dataset --------
df = pd.read_csv("spamAssasin.csv")

# Ensure label is int
df["label"] = df["label"].astype(int)

# -------- 2. Combine all email parameters --------
df["combined_text"] = (
    "From: " + df["sender"].astype(str).fillna("") +
    " To: " + df["receiver"].astype(str).fillna("") +
    " Date: " + df["date"].astype(str).fillna("") +
    " Subject: " + df["subject"].astype(str).fillna("") +
    " URLs: " + df["urls"].astype(str).fillna("") +
    " Body: " + df["body"].astype(str).fillna("")
)

X = df["combined_text"]
y = df["label"]

# -------- 3. Train-test split --------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------- 4. TF-IDF Vectorizer --------
vectorizer = TfidfVectorizer(
    max_features=6000,
    ngram_range=(1, 2),
    stop_words="english",
    lowercase=True
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# -------- 5. Train model --------
model = LogisticRegression(max_iter=1000, n_jobs=-1)
model.fit(X_train_vec, y_train)

# -------- 6. Evaluate --------
y_pred = model.predict(X_test_vec)
print("\nModel Evaluation:\n")
print(classification_report(y_test, y_pred))

# -------- 7. Save model --------
joblib.dump(model, "edge_phishing_model.pkl")
joblib.dump(vectorizer, "edge_vectorizer.pkl")
print("\nLightweight edge model saved!")

# -------- 8. Manual structured input testing --------
def predict_email_structured(sender, receiver, date_str, subject, urls, body):
    combined = (
        f"From: {sender} "
        f"To: {receiver} "
        f"Date: {date_str} "
        f"Subject: {subject} "
        f"URLs: {urls} "
        f"Body: {body}"
    )

    vec = vectorizer.transform([combined])
    probs = model.predict_proba(vec)[0]
    pred = model.predict(vec)[0]

    label = "FAKE / PHISHING" if pred == 1 else "REAL / LEGIT"
    confidence = probs[pred] * 100

    return label, confidence


print("\nStructured Email Testing (Terminal)")
print("Type 'exit' as sender to quit.\n")

while True:
    sender = input("From (sender): ")
    if sender.lower() == "exit":
        print("Exiting test mode.")
        break

    receiver = input("To (receiver): ")
    date_str = input("Date (e.g., Thu, 22 Aug 2002 12:46:18 +0100): ")
    subject = input("Subject: ")
    urls = input("URLs (comma separated, or blank): ")
    body = input("Body: ")

    # Auto-extract URLs if user leaves it blank
    if not urls.strip():
        found_urls = re.findall(r'https?://\S+', body)
        urls = ",".join(found_urls)

    label, confidence = predict_email_structured(
        sender, receiver, date_str, subject, urls, body
    )

    print("\nPrediction:", label)
    print("Confidence: {:.2f}%\n".format(confidence))
