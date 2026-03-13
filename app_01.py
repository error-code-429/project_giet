import tkinter as tk
from tkinter import ttk
import re
import joblib

# Load models
email_model = joblib.load(r"D:\project giet\giet_hackathon\edge_phishing_model.pkl")
email_vectorizer = joblib.load(r"D:\project giet\giet_hackathon\edge_vectorizer.pkl")
sms_model = joblib.load(r"D:\project giet\giet_hackathon\edge_sms_model.pkl")
sms_vectorizer = joblib.load(r"D:\project giet\giet_hackathon\edge_sms_vectorizer.pkl")

def predict_email(sender, receiver, date_str, subject, urls, body):
    combined = (
        f"From: {sender} "
        f"To: {receiver} "
        f"Date: {date_str} "
        f"Subject: {subject} "
        f"URLs: {urls} "
        f"Body: {body}"
    )
    X = email_vectorizer.transform([combined])
    probs = email_model.predict_proba(X)[0]
    pred = email_model.predict(X)[0]
    label = "PHISHING" if pred == 1 else "LEGIT"
    confidence = probs[pred] * 100
    return label, confidence

def predict_sms(text):
    X = sms_vectorizer.transform([text])
    probs = sms_model.predict_proba(X)[0]
    pred = sms_model.predict(X)[0]
    label = "SPAM" if pred == 1 else "LEGIT"
    confidence = probs[pred] * 100
    return label, confidence

root = tk.Tk()
root.title("PhishGuard")
root.geometry("980x640")
root.minsize(860, 560)
root.configure(bg="#0f1115")

style = ttk.Style()
style.theme_use("clam")

BG = "#0f1115"
PANEL = "#151a23"
PANEL_2 = "#10151d"
TEXT = "#e6e6e6"
MUTED = "#9aa4b2"
ACCENT = "#3fa9f5"
ACCENT_2 = "#7c5cff"
GOOD = "#3fb950"
BAD = "#ff6b6b"

style.configure("Root.TFrame", background=BG)
style.configure("Card.TFrame", background=PANEL)
style.configure("SubCard.TFrame", background=PANEL_2)
style.configure("TLabel", background=BG, foreground=TEXT, font=("Segoe UI", 10))
style.configure("Muted.TLabel", background=BG, foreground=MUTED, font=("Segoe UI", 10))
style.configure("Title.TLabel", background=BG, foreground=TEXT, font=("Segoe UI Semibold", 24))
style.configure("H2.TLabel", background=PANEL, foreground=TEXT, font=("Segoe UI Semibold", 12))
style.configure("Field.TLabel", background=PANEL, foreground=MUTED, font=("Segoe UI", 10))
style.configure("Result.TLabel", background=PANEL, foreground=TEXT, font=("Segoe UI Semibold", 11))
style.configure("Accent.TButton", font=("Segoe UI Semibold", 11), padding=(14, 8), background=ACCENT, foreground="#0b0f14")
style.map("Accent.TButton", background=[("active", "#69b7ff")])
style.configure("TButton", font=("Segoe UI", 11), padding=(12, 7))
style.configure("TNotebook", background=PANEL, borderwidth=0)
style.configure("TNotebook.Tab", background=PANEL_2, foreground=MUTED, padding=(14, 8), font=("Segoe UI Semibold", 10))
style.map("TNotebook.Tab", background=[("selected", PANEL)], foreground=[("selected", TEXT)])
style.configure("TProgressbar", thickness=10, background=ACCENT)

# Header
header_frame = ttk.Frame(root, style="Root.TFrame")
header_frame.pack(fill="x", pady=(12, 4))
header_frame.columnconfigure(0, weight=1)

title = ttk.Label(header_frame, text="PhishGuard", style="Title.TLabel")
title.grid(row=0, column=0, sticky="n")
subtitle = ttk.Label(
    header_frame,
    text="Real-time phishing detection for Email and SMS",
    style="Muted.TLabel",
)
subtitle.grid(row=1, column=0, sticky="n")

# Main content wrapper (centers content)
content_wrapper = ttk.Frame(root, style="Root.TFrame")
content_wrapper.pack(fill="both", expand=True, padx=20, pady=20)
content_wrapper.columnconfigure(0, weight=1)
content_wrapper.rowconfigure(0, weight=1)

# Card frame (centered)
card = ttk.Frame(content_wrapper, padding=18, style="Card.TFrame")
card.grid(row=0, column=0, sticky="nsew")
card.columnconfigure(0, weight=2)
card.columnconfigure(1, weight=5)
card.rowconfigure(0, weight=1)

info_frame = ttk.Frame(card, padding=16, style="SubCard.TFrame")
info_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
info_frame.columnconfigure(0, weight=1)

ttk.Label(info_frame, text="Live Threat Insight", style="H2.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 6))
ttk.Label(
    info_frame,
    text="Scan emails and texts with ML-backed confidence.\nBuilt for fast demo flow.",
    style="Muted.TLabel",
).grid(row=1, column=0, sticky="w")

badge_row = ttk.Frame(info_frame, style="SubCard.TFrame")
badge_row.grid(row=2, column=0, sticky="w", pady=(10, 14))
ttk.Label(badge_row, text="Edge Models", style="Muted.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 12))
ttk.Label(badge_row, text="Realtime Scan", style="Muted.TLabel").grid(row=0, column=1, sticky="w")

ttk.Label(info_frame, text="What we catch", style="H2.TLabel").grid(row=3, column=0, sticky="w", pady=(0, 6))
ttk.Label(
    info_frame,
    text="• spoofed senders\n• suspicious URLs\n• urgency + reward bait\n• credential harvesting",
    style="Muted.TLabel",
).grid(row=4, column=0, sticky="w")

ttk.Label(info_frame, text="Demo tips", style="H2.TLabel").grid(row=5, column=0, sticky="w", pady=(12, 6))
ttk.Label(
    info_frame,
    text="Paste a known phishing email/SMS\nthen show a legitimate one for contrast.",
    style="Muted.TLabel",
).grid(row=6, column=0, sticky="w")

notebook = ttk.Notebook(card)
notebook.grid(row=0, column=1, sticky="nsew")

email_tab = ttk.Frame(notebook, padding=14, style="Card.TFrame")
sms_tab = ttk.Frame(notebook, padding=14, style="Card.TFrame")
notebook.add(email_tab, text="Email")
notebook.add(sms_tab, text="SMS")

# Make tabs responsive
for tab in (email_tab, sms_tab):
    tab.columnconfigure(1, weight=1)

# Email fields
labels = ["From", "To", "Date", "Subject", "URLs"]
entries = []

for i, lbl in enumerate(labels):
    ttk.Label(email_tab, text=lbl, style="Field.TLabel").grid(row=i, column=0, sticky="w", padx=8, pady=6)
    ent = ttk.Entry(email_tab)
    ent.grid(row=i, column=1, sticky="ew", padx=8, pady=6)
    entries.append(ent)

sender_entry, receiver_entry, date_entry, subject_entry, urls_entry = entries

ttk.Label(email_tab, text="Body", style="Field.TLabel").grid(row=len(labels), column=0, sticky="nw", padx=8, pady=6)
body_text = tk.Text(
    email_tab,
    height=6,
    wrap="word",
    bg=PANEL_2,
    fg=TEXT,
    insertbackground=TEXT,
    relief="flat",
    highlightthickness=1,
    highlightbackground="#2b3240",
    highlightcolor=ACCENT,
)
body_text.grid(row=len(labels), column=1, sticky="nsew", padx=8, pady=6)

email_tab.rowconfigure(len(labels), weight=1)

email_result = ttk.Label(email_tab, text="Result will appear here", style="Result.TLabel")
email_result.grid(row=len(labels)+2, column=1, sticky="w", padx=8, pady=12)
email_bar = ttk.Progressbar(email_tab, mode="determinate")
email_bar.grid(row=len(labels)+3, column=1, sticky="ew", padx=8, pady=(0, 12))

def scan_email():
    sender = sender_entry.get()
    receiver = receiver_entry.get()
    date_str = date_entry.get()
    subject = subject_entry.get()
    urls = urls_entry.get()
    body = body_text.get("1.0", tk.END)

    if not urls.strip():
        urls = ",".join(re.findall(r'https?://\S+', body))

    label, conf = predict_email(sender, receiver, date_str, subject, urls, body)
    email_result.config(text=f"Result: {label} | Confidence: {conf:.2f}%")
    email_result.config(foreground=BAD if label == "PHISHING" else GOOD)
    email_bar.configure(style="TProgressbar")
    email_bar["value"] = conf

ttk.Button(email_tab, text="Scan Email", style="Accent.TButton", command=scan_email).grid(
    row=len(labels)+1, column=1, sticky="e", padx=8, pady=8
)

# SMS
ttk.Label(sms_tab, text="Paste SMS", style="Field.TLabel").grid(row=0, column=0, sticky="nw", padx=8, pady=8)
sms_text = tk.Text(
    sms_tab,
    height=6,
    wrap="word",
    bg=PANEL_2,
    fg=TEXT,
    insertbackground=TEXT,
    relief="flat",
    highlightthickness=1,
    highlightbackground="#2b3240",
    highlightcolor=ACCENT_2,
)
sms_text.grid(row=0, column=1, sticky="nsew", padx=8, pady=8)

sms_tab.columnconfigure(1, weight=1)
sms_tab.rowconfigure(0, weight=1)

sms_result = ttk.Label(sms_tab, text="Result will appear here", style="Result.TLabel")
sms_result.grid(row=2, column=1, sticky="w", padx=8, pady=12)
sms_bar = ttk.Progressbar(sms_tab, mode="determinate")
sms_bar.grid(row=3, column=1, sticky="ew", padx=8, pady=(0, 12))

def scan_sms():
    text = sms_text.get("1.0", tk.END)
    label, conf = predict_sms(text)
    sms_result.config(text=f"Result: {label} | Confidence: {conf:.2f}%")
    sms_result.config(foreground=BAD if label == "SPAM" else GOOD)
    sms_bar.configure(style="TProgressbar")
    sms_bar["value"] = conf

ttk.Button(sms_tab, text="Scan SMS", style="Accent.TButton", command=scan_sms).grid(
    row=1, column=1, sticky="e", padx=8, pady=8
)

root.mainloop()
