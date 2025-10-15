import os
import joblib
import numpy as np
import streamlit as st

# gensim imports
try:
    from gensim.utils import simple_preprocess
    from gensim.models import Word2Vec
except Exception:
    simple_preprocess = None
    Word2Vec = None

st.set_page_config(page_title="Sentiment Predictor", layout="centered")

MODEL_DIR = "models"
TFIDF_LR_PATH = os.path.join(MODEL_DIR, "tfidf_lr.joblib")
W2V_MODEL_PATH = os.path.join(MODEL_DIR, "w2v.model")
RF_W2V_PATH = os.path.join(MODEL_DIR, "rf_w2v.joblib")

st.title("Product Review Sentiment Predictor")
st.write("Enter a product review below and pick a model to predict sentiment (Positive / Negative).")

available_models = []
if os.path.exists(TFIDF_LR_PATH):
    available_models.append("TF-IDF + LogisticRegression")
if os.path.exists(W2V_MODEL_PATH) and os.path.exists(RF_W2V_PATH):
    available_models.append("Word2Vec(avg) + RandomForest")

if not available_models:
    st.error("No saved models found in the 'models' directory. Run the notebook save cell or save_models.py to create artifacts.")
    st.stop()

model_choice = st.sidebar.selectbox("Choose model", available_models)

# Lazy load when user requests prediction
tfidf_pipeline = None
w2v_model = None
rf_w2v = None

if model_choice == "TF-IDF + LogisticRegression":
    try:
        data = joblib.load(TFIDF_LR_PATH)
        tfidf_pipeline = data
    except Exception as e:
        st.error(f"Failed to load TF-IDF pipeline: {e}")
elif model_choice == "Word2Vec(avg) + RandomForest":
    if simple_preprocess is None or Word2Vec is None:
        st.error("gensim is not available in this environment. Install gensim to use Word2Vec model.")
        st.stop()
    try:
        w2v_model = Word2Vec.load(W2V_MODEL_PATH)
        rf_w2v = joblib.load(RF_W2V_PATH)
    except Exception as e:
        st.error(f"Failed to load Word2Vec/RF artifacts: {e}")
        st.stop()

st.markdown("---")
user_text = st.text_area("Paste or type a product review here:", height=150)

if st.button("Predict"):
    text = (user_text or "").strip()
    if not text:
        st.warning("Please enter a review to predict.")
    else:
        if model_choice == "TF-IDF + LogisticRegression" and tfidf_pipeline is not None:
            vectorizer = tfidf_pipeline["vectorizer"]
            clf = tfidf_pipeline["clf"]
            X = vectorizer.transform([text])
            proba = clf.predict_proba(X)[0, 1] if hasattr(clf, "predict_proba") else None
            pred = clf.predict(X)[0]
            label = "Positive" if int(pred) == 1 else "Negative"
            st.success(f"Predicted sentiment: {label}")
            if proba is not None:
                st.write(f"Confidence (pos probability): {proba:.3f}")
        elif model_choice == "Word2Vec(avg) + RandomForest" and w2v_model is not None and rf_w2v is not None:
            tokens = simple_preprocess(text, deacc=True)
            vector_size = rf_w2v.get("vector_size", w2v_model.vector_size)
            vecs = [w2v_model.wv[t] for t in tokens if t in w2v_model.wv.key_to_index]
            if len(vecs) == 0:
                st.warning("No in-vocabulary tokens found for this input. Cannot compute averaged embedding.")
            else:
                avg_vec = np.mean(vecs, axis=0).reshape(1, -1)
                clf = rf_w2v["clf"]
                proba = clf.predict_proba(avg_vec)[0, 1] if hasattr(clf, "predict_proba") else None
                pred = clf.predict(avg_vec)[0]
                label = "Positive" if int(pred) == 1 else "Negative"
                st.success(f"Predicted sentiment: {label}")
                if proba is not None:
                    st.write(f"Confidence (pos probability): {proba:.3f}")
        else:
            st.error("Model artifacts not available or failed to load.")

st.markdown("---")
st.write("Tip: Train on your full dataset in the notebook, validate with cross-validation, calibrate probabilities if you need reliable confidences, and add monitoring when you deploy.")