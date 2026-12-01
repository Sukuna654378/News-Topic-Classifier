import os
import re
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

os.makedirs("artifacts", exist_ok=True)

CLASS_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
MAX_WORDS = 25000
MAX_LEN = 80
SEED = 42

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

print("Downloading AG News dataset (direct CSV)...")
TRAIN_URL = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv"
TEST_URL  = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv"

cols = ["Class Index", "Title", "Description"]
df_train_raw = pd.read_csv(TRAIN_URL, names=cols)
df_test_raw  = pd.read_csv(TEST_URL, names=cols)
df = pd.concat([df_train_raw, df_test_raw], ignore_index=True)

# Original AG News CSV labels are 1..4 -> shift to 0..3
df["label"] = df["Class Index"].astype(int) - 1
df["text"] = df["Title"].fillna("") + " " + df["Description"].fillna("")
df["clean_text"] = df["text"].apply(clean_text)
df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)

print(f"\nTotal articles: {len(df):,}")
print("Class distribution:")
for idx, name in enumerate(CLASS_NAMES):
    count = (df["label"] == idx).sum()
    print(f"  {idx} ({name:<8}): {count:,}")

X_text = df["clean_text"].to_numpy(dtype=str)
y = df["label"].to_numpy(dtype=np.int64)

# Stratified 70% Train / 15% Validation / 15% Test split
X_train_txt, X_temp_txt, y_train, y_temp = train_test_split(
    X_text, y, test_size=0.30, stratify=y, random_state=SEED
)
X_val_txt, X_test_txt, y_val, y_test = train_test_split(
    X_temp_txt, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
)

print(f"\nSplit sizes -> Train: {len(X_train_txt):,} | Val: {len(X_val_txt):,} | Test: {len(X_test_txt):,}")

# Fit Tokenizer ONLY on training split
tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train_txt)

X_train = pad_sequences(tokenizer.texts_to_sequences(X_train_txt), maxlen=MAX_LEN, padding="post", truncating="post")
X_val   = pad_sequences(tokenizer.texts_to_sequences(X_val_txt),   maxlen=MAX_LEN, padding="post", truncating="post")
X_test  = pad_sequences(tokenizer.texts_to_sequences(X_test_txt),  maxlen=MAX_LEN, padding="post", truncating="post")

# Save preprocessed arrays, raw text splits (for TF-IDF baseline), and tokenizer
np.save("artifacts/X_train.npy", X_train)
np.save("artifacts/X_val.npy", X_val)
np.save("artifacts/X_test.npy", X_test)
np.save("artifacts/y_train.npy", y_train)
np.save("artifacts/y_val.npy", y_val)
np.save("artifacts/y_test.npy", y_test)

with open("artifacts/raw_splits.pkl", "wb") as f:
    pickle.dump((X_train_txt, X_val_txt, X_test_txt), f)

with open("artifacts/tokenizer.pkl", "wb") as f:
    pickle.dump({"tokenizer": tokenizer, "max_len": MAX_LEN, "max_words": MAX_WORDS, "class_names": CLASS_NAMES}, f)

print("\nSaved all preprocessed datasets and tokenizer to artifacts/.")