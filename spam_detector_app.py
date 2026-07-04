# spam_detector_app.py
# Run with: streamlit run spam_detector_app.py

import streamlit as st
import numpy as np
import pandas as pd
import nltk
import string
import os
from nltk.stem.porter import PorterStemmer
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, BernoulliNB
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score
from sklearn.preprocessing import LabelEncoder

# ── Download NLTK data ────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def download_nltk():
    for pkg in ['punkt', 'punkt_tab', 'stopwords']:
        nltk.download(pkg, quiet=True)

download_nltk()
ps = PorterStemmer()

# ── Text preprocessing ────────────────────────────────────────────────────────
def transform_text(text: str) -> str:
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    cleaned = [
        ps.stem(tok)
        for tok in tokens
        if tok.isalnum() and tok not in stop_words and tok not in string.punctuation
    ]
    return " ".join(cleaned)

# ── Train all three models ────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Training ensemble models on spam.csv …")
def load_models():
    if not os.path.exists('spam.csv'):
        return None, None, None

    df = pd.read_csv('spam.csv', encoding='latin-1')
    df.rename(columns={'v1': 'target', 'v2': 'text'}, inplace=True)
    df.drop(columns=[c for c in df.columns if c.startswith('Unnamed')], inplace=True)
    df.drop_duplicates(keep='first', inplace=True)
    df['target'] = LabelEncoder().fit_transform(df['target'])
    df['transformed'] = df['text'].apply(transform_text)

    tfidf = TfidfVectorizer(max_features=3000)
    X = tfidf.fit_transform(df['transformed']).toarray()
    y = df['target'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=2
    )

    mnb = MultinomialNB()
    bnb = BernoulliNB()
    svc = SVC(kernel='sigmoid', gamma=1.0, probability=True)

    mnb.fit(X_train, y_train)
    bnb.fit(X_train, y_train)
    svc.fit(X_train, y_train)

    # Evaluate each on test set
    models = {'MultinomialNB': mnb, 'BernoulliNB': bnb, 'SVC': svc}
    metrics = {}
    for name, clf in models.items():
        y_pred = clf.predict(X_test)
        metrics[name] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
        }

    return tfidf, (mnb, bnb, svc), metrics

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Spam Email Detector", page_icon="📧", layout="centered")

st.title("📧 Spam Email Detector")
st.caption("Voting ensemble — MultinomialNB + BernoulliNB + SVC")

# ── Load ──────────────────────────────────────────────────────────────────────
tfidf, models, metrics = load_models()

if tfidf is None:
    st.error("⚠️ **spam.csv not found.** Place it in the same folder and restart.")
    st.stop()

mnb, bnb, svc = models

# ── Model info expander ───────────────────────────────────────────────────────
with st.expander("Model performance", expanded=False):
    cols = st.columns(3)
    names = ['MultinomialNB', 'BernoulliNB', 'SVC']
    for col, name in zip(cols, names):
        col.metric(
            name,
            f"Acc {metrics[name]['accuracy']*100:.1f}%",
            f"Prec {metrics[name]['precision']*100:.1f}%",
        )
    st.caption("Prediction = majority vote across all three models")

# ── Input ─────────────────────────────────────────────────────────────────────
st.divider()
email_input = st.text_area(
    label="Message",
    placeholder="Paste your email or SMS here…",
    height=220,
    label_visibility="collapsed",
)

check = st.button("Check", type="primary")

# ── Predict ───────────────────────────────────────────────────────────────────
if check:
    if not email_input.strip():
        st.warning("Please paste some text first.")
    else:
        transformed = transform_text(email_input)
        vector = tfidf.transform([transformed]).toarray()

        # Individual predictions & probabilities
        pred_mnb = mnb.predict(vector)[0]
        pred_bnb = bnb.predict(vector)[0]
        pred_svc = svc.predict(vector)[0]

        prob_mnb = mnb.predict_proba(vector)[0][1]  # spam probability
        prob_bnb = bnb.predict_proba(vector)[0][1]
        prob_svc = svc.predict_proba(vector)[0][1]

        votes = pred_mnb + pred_bnb + pred_svc   # 0-3; spam if >= 2
        avg_spam_prob = (prob_mnb + prob_bnb + prob_svc) / 3
        is_spam = votes >= 2

        st.divider()
        if is_spam:
            st.error(f"🚨 **SPAM** — {votes}/3 models flagged this as spam.")
        else:
            st.success(f"✅ **NOT SPAM** — {3 - votes}/3 models say this is legitimate.")

        st.progress(
            float(avg_spam_prob),
            text=f"Average spam probability: {avg_spam_prob*100:.1f}%"
        )

        # Per-model breakdown
        with st.expander("Model breakdown", expanded=True):
            c1, c2, c3 = st.columns(3)
            def verdict(pred, prob):
                icon = "🚨" if pred == 1 else "✅"
                label = "Spam" if pred == 1 else "Ham"
                return f"{icon} {label}\n\n_{prob*100:.1f}% spam prob_"

            c1.markdown(f"**MultinomialNB**\n\n{verdict(pred_mnb, prob_mnb)}")
            c2.markdown(f"**BernoulliNB**\n\n{verdict(pred_bnb, prob_bnb)}")
            c3.markdown(f"**SVC**\n\n{verdict(pred_svc, prob_svc)}")

        with st.expander("Processed tokens", expanded=False):
            st.code(transformed if transformed else "(no tokens after cleaning)")
