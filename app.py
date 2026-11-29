import re
import json
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(page_title="AG News Topic Classifier (CNN vs RNN)", page_icon="📰", layout="wide")

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

@st.cache_resource
def load_assets():
    with open("artifacts/tokenizer.pkl", "rb") as f:
        meta = pickle.load(f)
    with open("artifacts/tuned_metrics.json", "r") as f:
        metrics = json.load(f)
    cnn_model = tf.keras.models.load_model("artifacts/best_cnn.keras")
    rnn_model = tf.keras.models.load_model("artifacts/best_rnn.keras")
    return meta, metrics, {
        "Volet A2 — TextCNN (Multi-Scale)": cnn_model,
        "Volet B — Bi-LSTM": rnn_model,
    }

try:
    meta, metrics, models = load_assets()
except Exception as e:
    st.error(f"Failed to load model artifacts. Make sure `tune_best.py` finished running. Details: {e}")
    st.stop()

tokenizer = meta["tokenizer"]
class_names = meta["class_names"]

# --- Sidebar: Model Selection & Model Card ---
st.sidebar.header("⚙️ Configuration & Model Card")
selected_label = st.sidebar.selectbox("Choose Architecture", list(models.keys()))
model = models[selected_label]
arch_key = "TextCNN_MultiScale" if "TextCNN" in selected_label else "Bi-LSTM"
info = metrics[arch_key]

st.sidebar.markdown(
    f"""
**Selected Model:** `{arch_key}`  
**Dataset:** AG News (127,600 articles, 4 classes)  
**Parameters:** `{info['params']:,}`  
**Test Accuracy:** `{info['test_acc']}%`  
**Test Macro F1:** `{info['test_f1']}%`  
**Tuned Hyperparameters:**
"""
)
st.sidebar.json(info["best_hp"])

# --- Main App Interface ---
st.title("📰 News Topic Classifier — 1D-CNN vs. Bi-LSTM")
st.write("Enter any news headline and article snippet below to classify it into **World**, **Sports**, **Business**, or **Sci/Tech**.")

sample_presets = {
    "Custom Input": "",
    "World Example": "UN Security Council convenes emergency session over Red Sea shipping security and diplomatic talks.",
    "Sports Example": "Champions League quarterfinal ends in dramatic penalty shootout after late equalizer in Madrid.",
    "Business Example": "Central bank signals steady interest rates as quarterly inflation cools and tech stocks rally.",
    "Sci/Tech Example": "Researchers unveil open-weight multimodal AI model capable of running locally on consumer GPUs.",
}
preset = st.selectbox("Quick test presets (or write your own below):", list(sample_presets.keys()))
user_text = st.text_area(
    "Article Headline / Text",
    value=sample_presets[preset],
    height=140,
    placeholder="Paste a news headline or paragraph here...",
)

if st.button("Classify Article", type="primary"):
    cleaned = clean_text(user_text)
    if not cleaned or len(cleaned.split()) < 2:
        st.error("⚠️ Please enter a valid news headline or text (at least 2 words).")
    else:
        maxlen = info["best_hp"]["maxlen"]
        seq = pad_sequences(
            tokenizer.texts_to_sequences([cleaned]),
            maxlen=maxlen,
            padding="post",
            truncating="post",
        )
        probs = model.predict(seq, verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        pred_class = class_names[pred_idx]
        confidence = float(probs[pred_idx]) * 100

        col1, col2 = st.columns([1, 1.4])
        with col1:
            st.success(f"### Predicted Category: **{pred_class}**")
            st.metric("Confidence Score", f"{confidence:.2f}%")
        with col2:
            prob_df = pd.DataFrame(
                {"Category": class_names, "Probability (%)": np.round(probs * 100, 2)}
            ).set_index("Category")
            st.bar_chart(prob_df)