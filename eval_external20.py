import re
import json
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

with open("artifacts/tokenizer.pkl", "rb") as f:
    meta = pickle.load(f)
with open("artifacts/tuned_metrics.json", "r") as f:
    metrics = json.load(f)

cnn_model = tf.keras.models.load_model("artifacts/best_cnn.keras")
rnn_model = tf.keras.models.load_model("artifacts/best_rnn.keras")
tokenizer = meta["tokenizer"]
class_names = meta["class_names"]

samples = [
    ("World", "UN Security Council holds emergency talks over Red Sea maritime security and ceasefire negotiations."),
    ("World", "European Union leaders meet in Brussels to finalize new migration pact and border funding rules."),
    ("World", "Earthquake relief teams arrive in eastern Turkey after magnitude 6.1 tremor damages residential districts."),
    ("World", "Foreign ministers sign bilateral water-sharing treaty following three days of diplomatic mediation."),
    ("World", "Peacekeeping mission expands mandate in West Africa amid rising regional security concerns."),
    ("Sports", "Real Madrid advances to Champions League semifinals after dramatic penalty shootout win in Munich."),
    ("Sports", "Olympic marathon gold medalist breaks course record at Tokyo autumn championship race."),
    ("Sports", "NBA Western Conference finals head to Game 7 after overtime buzzer-beater thriller."),
    ("Sports", "Formula 1 team unveils aerodynamic floor upgrade ahead of weekend Grand Prix qualifying."),
    ("Sports", "Tennis world number one withdraws from tournament due to persistent shoulder injury."),
    ("Business", "Federal Reserve holds benchmark interest rates steady as inflation cools and bond yields slip."),
    ("Business", "Global crude oil prices drop to 93 dollars per barrel after IEA reports rising supply surplus."),
    ("Business", "S&P Global upgrades sovereign local-currency credit rating citing fiscal reform and lower borrowing costs."),
    ("Business", "Major airline reports record third-quarter revenue driven by transatlantic passenger demand."),
    ("Business", "Retail giant announces supply-chain restructuring and 500 million dollar share buyback program."),
    ("Sci/Tech", "Open-source AI lab releases quantized multimodal language model optimized for consumer GPUs."),
    ("Sci/Tech", "Quantum computing researchers demonstrate error-corrected logical qubit stability over ten milliseconds."),
    ("Sci/Tech", "Cybersecurity agency issues urgent patch advisory for critical zero-day vulnerability in enterprise routers."),
    ("Sci/Tech", "Space agency launches next-generation weather satellite to monitor stratospheric wind patterns."),
    ("Sci/Tech", "Semiconductor manufacturer begins volume production of 2-nanometer chips using high-NA EUV lithography."),
]

def predict_batch(model, maxlen, texts):
    cleaned = [clean_text(t) for t in texts]
    seqs = pad_sequences(tokenizer.texts_to_sequences(cleaned), maxlen=maxlen, padding="post", truncating="post")
    probs = model.predict(seqs, verbose=0)
    preds = [class_names[i] for i in np.argmax(probs, axis=1)]
    confs = [round(float(np.max(p)) * 100, 1) for p in probs]
    return preds, confs

texts = [t for _, t in samples]
cnn_preds, cnn_confs = predict_batch(cnn_model, metrics["TextCNN_MultiScale"]["best_hp"]["maxlen"], texts)
rnn_preds, rnn_confs = predict_batch(rnn_model, metrics["Bi-LSTM"]["best_hp"]["maxlen"], texts)

rows = []
for idx, ((true_lbl, txt), cp, cc, rp, rc) in enumerate(zip(samples, cnn_preds, cnn_confs, rnn_preds, rnn_confs), 1):
    rows.append({
        "#": idx,
        "Headline": txt[:48] + "...",
        "True": true_lbl,
        "TextCNN Pred": f"{cp} ({cc}%)",
        "TextCNN OK": "✅" if cp == true_lbl else "❌",
        "Bi-LSTM Pred": f"{rp} ({rc}%)",
        "Bi-LSTM OK": "✅" if rp == true_lbl else "❌",
    })

df_ext = pd.DataFrame(rows)
df_ext.to_csv("artifacts/external_20_results.csv", index=False)
print(df_ext.to_markdown(index=False))
print(f"\nTextCNN External Acc: {(df_ext['TextCNN OK'] == '✅').mean()*100:.1f}% | Bi-LSTM External Acc: {(df_ext['Bi-LSTM OK'] == '✅').mean()*100:.1f}%")