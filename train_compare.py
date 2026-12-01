import os
import time
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

# Enable dynamic VRAM allocation for RTX 3050 (6 GB)
for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)

os.makedirs("artifacts/plots", exist_ok=True)

X_train = np.load("artifacts/X_train.npy")
X_val   = np.load("artifacts/X_val.npy")
y_train = np.load("artifacts/y_train.npy")
y_val   = np.load("artifacts/y_val.npy")

with open("artifacts/raw_splits.pkl", "rb") as f:
    X_train_txt, X_val_txt, _ = pickle.load(f)

with open("artifacts/tokenizer.pkl", "rb") as f:
    meta = pickle.load(f)

MAX_LEN = meta["max_len"]
VOCAB_SIZE = min(meta["max_words"], len(meta["tokenizer"].word_index) + 1)
NUM_CLASSES = len(meta["class_names"])
EMBED_DIM = 64
SEEDS = [42, 123, 2026]
BATCH_SIZE = 128
EPOCHS = 8

results_records = []

# --- 1. Classical ML Baseline (TF-IDF + Logistic Regression) ---
print("=== Training Baseline: TF-IDF + Logistic Regression ===")
t0 = time.time()
tfidf = TfidfVectorizer(max_features=25000, ngram_range=(1, 2))
X_tr_tfidf = tfidf.fit_transform(X_train_txt)
X_va_tfidf = tfidf.transform(X_val_txt)

clf = LogisticRegression(max_iter=1000)
clf.fit(X_tr_tfidf, y_train)
baseline_time = time.time() - t0
val_preds_base = clf.predict(X_va_tfidf)

results_records.append({
    "Volet": "Baseline",
    "Model": "TF-IDF + LogReg",
    "Seed": "Deterministic",
    "Params": X_tr_tfidf.shape[1] * NUM_CLASSES,
    "Val Accuracy": accuracy_score(y_val, val_preds_base),
    "Val Macro F1": f1_score(y_val, val_preds_base, average="macro"),
    "Train Time (s)": baseline_time,
})

# --- 2. Deep Learning Model Builders (Volet A2 CNNs & Volet B RNNs) ---
def build_architecture(arch_name: str) -> keras.Model:
    inputs = keras.Input(shape=(MAX_LEN,))
    # Note: mask_zero=False for Conv1D compatibility; Recurrent layers handle post-padding cleanly at 80 tokens
    x = layers.Embedding(input_dim=VOCAB_SIZE, output_dim=EMBED_DIM)(inputs)

    if arch_name == "CNN_Shallow":
        x = layers.Conv1D(64, kernel_size=3, activation="relu", padding="same")(x)
        x = layers.GlobalMaxPooling1D()(x)
    elif arch_name == "CNN_Deep":
        x = layers.Conv1D(128, kernel_size=5, activation="relu", padding="same")(x)
        x = layers.MaxPooling1D(pool_size=2)(x)
        x = layers.Conv1D(128, kernel_size=3, activation="relu", padding="same")(x)
        x = layers.GlobalMaxPooling1D()(x)
    elif arch_name == "TextCNN_MultiScale":
        b3 = layers.GlobalMaxPooling1D()(layers.Conv1D(64, 3, activation="relu", padding="same")(x))
        b4 = layers.GlobalMaxPooling1D()(layers.Conv1D(64, 4, activation="relu", padding="same")(x))
        b5 = layers.GlobalMaxPooling1D()(layers.Conv1D(64, 5, activation="relu", padding="same")(x))
        x = layers.Concatenate()([b3, b4, b5])
    elif arch_name == "SimpleRNN":
        x = layers.SimpleRNN(64)(x)
    elif arch_name == "LSTM":
        x = layers.LSTM(64)(x)
    elif arch_name == "GRU":
        x = layers.GRU(64)(x)
    elif arch_name == "Bi-LSTM":
        x = layers.Bidirectional(layers.LSTM(64))(x)
    else:
        raise ValueError(f"Unknown architecture: {arch_name}")

    x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name=arch_name)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

ARCHITECTURES = [
    ("Volet A2 (CNN)", "CNN_Shallow"),
    ("Volet A2 (CNN)", "CNN_Deep"),
    ("Volet A2 (CNN)", "TextCNN_MultiScale"),
    ("Volet B (RNN)", "SimpleRNN"),
    ("Volet B (RNN)", "LSTM"),
    ("Volet B (RNN)", "GRU"),
    ("Volet B (RNN)", "Bi-LSTM"),
]

seed42_histories = {}

for volet, arch_name in ARCHITECTURES:
    for seed in SEEDS:
        keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)

        model = build_architecture(arch_name)
        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=2, restore_best_weights=True
        )

        print(f"\n--- {volet} | {arch_name} | Seed {seed} ({model.count_params():,} params) ---")
        t0 = time.time()
        hist = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=[early_stop],
            verbose=1,
        )
        elapsed = time.time() - t0

        val_probs = model.predict(X_val, batch_size=256, verbose=0)
        val_preds = np.argmax(val_probs, axis=1)

        results_records.append({
            "Volet": volet,
            "Model": arch_name,
            "Seed": seed,
            "Params": model.count_params(),
            "Val Accuracy": accuracy_score(y_val, val_preds),
            "Val Macro F1": f1_score(y_val, val_preds, average="macro"),
            "Train Time (s)": elapsed,
        })

        if seed == 42:
            seed42_histories[arch_name] = hist.history

# Save raw run records & aggregated Mean ± Std table
df_runs = pd.DataFrame(results_records)
df_runs.to_csv("artifacts/all_seed_runs.csv", index=False)

summary = (
    df_runs.groupby(["Volet", "Model"], sort=False)
    .agg(
        Params=("Params", "first"),
        Acc_Mean=("Val Accuracy", "mean"),
        Acc_Std=("Val Accuracy", "std"),
        F1_Mean=("Val Macro F1", "mean"),
        F1_Std=("Val Macro F1", "std"),
        Time_Mean=("Train Time (s)", "mean"),
    )
    .reset_index()
)
summary["Acc_Std"] = summary["Acc_Std"].fillna(0.0)
summary["F1_Std"] = summary["F1_Std"].fillna(0.0)
summary["Val Accuracy (mean ± std)"] = summary.apply(lambda r: f"{r['Acc_Mean']*100:.2f}% ± {r['Acc_Std']*100:.2f}%", axis=1)
summary["Val Macro F1 (mean ± std)"] = summary.apply(lambda r: f"{r['F1_Mean']*100:.2f}% ± {r['F1_Std']*100:.2f}%", axis=1)
summary["Avg Time (s)"] = summary["Time_Mean"].round(1)

summary.to_csv("artifacts/comparison_summary.csv", index=False)
print("\n" + "=" * 95)
print("COMPARATIVE VALIDATION BENCHMARK (3 SEEDS)")
print("=" * 95)
print(summary[["Volet", "Model", "Params", "Val Accuracy (mean ± std)", "Val Macro F1 (mean ± std)", "Avg Time (s)"]].to_string(index=False))

# Plot Seed 42 Learning Curves (Loss & Accuracy)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for name, h in seed42_histories.items():
    axes[0].plot(h["val_loss"], marker="o", label=name)
    axes[1].plot(h["val_accuracy"], marker="s", label=name)

axes[0].set_title("Validation Loss Curves (Seed 42)")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Sparse Categorical Cross-Entropy")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].set_title("Validation Accuracy Curves (Seed 42)")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("artifacts/plots/learning_curves_seed42.png", dpi=150)
print("\nSaved learning curves to artifacts/plots/learning_curves_seed42.png")