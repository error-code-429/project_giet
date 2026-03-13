import pandas as pd
import re
import base64
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib

# -------- 1. Load dataset safely --------
df = pd.read_csv("spamAssasin.csv", low_memory=False)

# -------- 2. Clean label column --------
df["label"] = pd.to_numeric(df["label"], errors="coerce")
df = df.dropna(subset=["label"])
df["label"] = df["label"].astype(int)

# -------- 3. Combine all email parameters --------
df["combined_text"] = (
    "From: " + df.get("sender", "").astype(str).fillna("") +
    " To: " + df.get("receiver", "").astype(str).fillna("") +
    " Date: " + df.get("date", "").astype(str).fillna("") +
    " Subject: " + df.get("subject", "").astype(str).fillna("") +
    " URLs: " + df.get("urls", "").astype(str).fillna("") +
    " Body: " + df.get("body", "").astype(str).fillna("")
)

X = df["combined_text"]
y = df["label"]

# -------- 4. Train-test split --------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------- 5. TF-IDF Vectorizer --------
vectorizer = TfidfVectorizer(
    max_features=6000,
    ngram_range=(1, 2),
    stop_words="english",
    lowercase=True
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# -------- 6. Train model --------
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    n_jobs=-1
)
model.fit(X_train_vec, y_train)

# -------- 7. Evaluate --------
y_pred = model.predict(X_test_vec)
print("\nModel Evaluation:\n")
print(classification_report(y_test, y_pred))

# -------- 8. Save model --------
joblib.dump(model, "edge_phishing_model.pkl")
joblib.dump(vectorizer, "edge_vectorizer.pkl")
print("\nLightweight edge model saved!")

# -------- 9. Prediction function --------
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


# -------- 10. Gmail fetch --------
def get_latest_emails(service, max_results=5):
    try:
        results = service.users().messages().list(userId='me', q='in:inbox', maxResults=max_results).execute()
        messages = results.get('messages', [])
        emails = []

        for msg in messages:
            msg_data = service.users().messages().get(userId='me', id=msg['id'], format='full').execute()
            headers = msg_data['payload']['headers']

            raw_body = msg_data['payload'].get('body', {}).get('data', '')
            body = ""
            if raw_body:
                body = base64.urlsafe_b64decode(raw_body).decode("utf-8", errors="ignore")

            email_dict = {
                'sender': next((h['value'] for h in headers if h['name'] == 'From'), ''),
                'receiver': next((h['value'] for h in headers if h['name'] == 'To'), ''),
                'date': next((h['value'] for h in headers if h['name'] == 'Date'), ''),
                'subject': next((h['value'] for h in headers if h['name'] == 'Subject'), ''),
                'body': body
            }
            emails.append(email_dict)

        return emails

    except Exception as e:
        print(f"Error retrieving emails: {e}")
        return []


# -------- 11. Gmail scan loop --------
def gmail_scan_loop(service, n=5):
    emails = get_latest_emails(service, max_results=n)

    for e in emails:
        sender = e["sender"]
        receiver = e["receiver"]
        date_str = e["date"]
        subject = e["subject"]
        body = e["body"]

        urls = ",".join(re.findall(r'https?://\S+', body))

        label, conf = predict_email_structured(sender, receiver, date_str, subject, urls, body)

        print("\n----------------------------")
        print("From:", sender)
        print("Subject:", subject)
        print("Prediction:", label)
        print(f"Confidence: {conf:.2f}%")
