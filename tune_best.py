import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.sequence import pad_sequences
import keras_tuner as kt
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

# Dynamic VRAM growth for RTX 3050 (6 GB)
for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)

tf.keras.utils.set_random_seed(42)

with open("artifacts/raw_splits.pkl", "rb") as f:
    X_train_txt, X_val_txt, X_test_txt = pickle.load(f)

y_train = np.load("artifacts/y_train.npy")
y_val   = np.load("artifacts/y_val.npy")
y_test  = np.load("artifacts/y_test.npy")

with open("artifacts/tokenizer.pkl", "rb") as f:
    meta = pickle.load(f)

tokenizer   = meta["tokenizer"]
CLASS_NAMES = meta["class_names"]
VOCAB_SIZE  = min(meta["max_words"], len(tokenizer.word_index) + 1)
NUM_CLASSES = len(CLASS_NAMES)

# Precompute tokenized sequences so Tuner can explore Data family (MAX_LEN: 60, 80, 100)
SEQ_TRAIN = tokenizer.texts_to_sequences(X_train_txt)
SEQ_VAL   = tokenizer.texts_to_sequences(X_val_txt)
SEQ_TEST  = tokenizer.texts_to_sequences(X_test_txt)

def get_padded(maxlen: int):
    return (
        pad_sequences(SEQ_TRAIN, maxlen=maxlen, padding="post", truncating="post"),
        pad_sequences(SEQ_VAL,   maxlen=maxlen, padding="post", truncating="post"),
        pad_sequences(SEQ_TEST,  maxlen=maxlen, padding="post", truncating="post"),
    )

# ==============================================================================
# Custom HyperModel exploring 4 Hyperparameter Families (Section 4 Rubric):
#   1. Architecture:   embed_dim (64, 128), filters/units (64, 128)
#   2. Regularization: dropout_rate (0.3, 0.4, 0.5)
#   3. Optimization:   learning_rate (1e-3, 5e-4), batch_size (128, 256)
#   4. Data:           maxlen (60, 80, 100)
# ==============================================================================
class TextHyperModel(kt.HyperModel):
    def __init__(self, arch_type: str):
        self.arch_type = arch_type

    def build(self, hp: kt.HyperParameters) -> keras.Model:
        maxlen       = hp.Choice("maxlen", [60, 80, 100])
        embed_dim    = hp.Choice("embed_dim", [64, 128])
        units        = hp.Choice("units", [64, 128])
        dropout_rate = hp.Choice("dropout_rate", [0.3, 0.4, 0.5])
        lr           = hp.Choice("learning_rate", [1e-3, 5e-4])

        inputs = keras.Input(shape=(maxlen,))
        x = layers.Embedding(input_dim=VOCAB_SIZE, output_dim=embed_dim)(inputs)

        if self.arch_type == "TextCNN_MultiScale":
            b3 = layers.GlobalMaxPooling1D()(layers.Conv1D(units, 3, activation="relu", padding="same")(x))
            b4 = layers.GlobalMaxPooling1D()(layers.Conv1D(units, 4, activation="relu", padding="same")(x))
            b5 = layers.GlobalMaxPooling1D()(layers.Conv1D(units, 5, activation="relu", padding="same")(x))
            x = layers.Concatenate()([b3, b4, b5])
        elif self.arch_type == "Bi-LSTM":
            x = layers.Bidirectional(layers.LSTM(units))(x)
        else:
            raise ValueError(self.arch_type)

        x = layers.Dropout(dropout_rate)(x)
        x = layers.Dense(64, activation="relu")(x)
        outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

        model = keras.Model(inputs, outputs)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=lr),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model

    def fit(self, hp: kt.HyperParameters, model: keras.Model, *args, **kwargs):
        maxlen = hp.get("maxlen")
        batch_size = hp.Choice("batch_size", [128, 256])
        X_tr, X_va, _ = get_padded(maxlen)
        return model.fit(
            X_tr, y_train,
            validation_data=(X_va, y_val),
            batch_size=batch_size,
            **kwargs,
        )

def run_tuning(arch_type: str, save_path: str, max_trials: int = 8):
    print(f"\n{'='*70}\nTUNING {arch_type} (Keras Tuner RandomSearch — {max_trials} trials)\n{'='*70}")
    keras.backend.clear_session()

    tuner = kt.RandomSearch(
        hypermodel=TextHyperModel(arch_type),
        objective="val_accuracy",
        max_trials=max_trials,
        executions_per_trial=1,
        directory="artifacts/tuner_logs",
        project_name=arch_type,
        overwrite=True,
        seed=42,
    )

    early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    tuner.search(epochs=6, callbacks=[early_stop], verbose=1)

    best_hp = tuner.get_best_hyperparameters(num_trials=1)[0]
    best_model = tuner.get_best_models(num_models=1)[0]
    best_model.save(save_path)

    best_maxlen = best_hp.get("maxlen")
    _, X_va, X_te = get_padded(best_maxlen)

    val_preds = np.argmax(best_model.predict(X_va, batch_size=256, verbose=0), axis=1)
    val_acc = accuracy_score(y_val, val_preds)
    val_f1  = f1_score(y_val, val_preds, average="macro")

    # SINGLE FINAL EVALUATION ON HELD-OUT TEST SET (Section 3 Rule)
    test_preds = np.argmax(best_model.predict(X_te, batch_size=256, verbose=0), axis=1)
    test_acc = accuracy_score(y_test, test_preds)
    test_f1  = f1_score(y_test, test_preds, average="macro")

    print(f"\nBest Hyperparameters for {arch_type}: {best_hp.values}")
    print(f"Tuned Val Accuracy:  {val_acc*100:.2f}% | Tuned Val Macro F1:  {val_f1*100:.2f}%")
    print(f"FINAL Test Accuracy: {test_acc*100:.2f}% | FINAL Test Macro F1: {test_f1*100:.2f}%")
    print("\nTest Classification Report:")
    print(classification_report(y_test, test_preds, target_names=CLASS_NAMES, digits=4))

    return {
        "arch": arch_type,
        "best_hp": best_hp.values,
        "val_acc": round(val_acc * 100, 2),
        "val_f1": round(val_f1 * 100, 2),
        "test_acc": round(test_acc * 100, 2),
        "test_f1": round(test_f1 * 100, 2),
        "params": int(best_model.count_params()),
        "cm": confusion_matrix(y_test, test_preds),
    }

res_cnn = run_tuning("TextCNN_MultiScale", "artifacts/best_cnn.keras", max_trials=8)
res_rnn = run_tuning("Bi-LSTM", "artifacts/best_rnn.keras", max_trials=8)

# Save tuning metadata for Streamlit model card
summary_meta = {
    "TextCNN_MultiScale": {k: v for k, v in res_cnn.items() if k != "cm"},
    "Bi-LSTM": {k: v for k, v in res_rnn.items() if k != "cm"},
}
with open("artifacts/tuned_metrics.json", "w") as f:
    json.dump(summary_meta, f, indent=2)

# Plot final test confusion matrices side-by-side
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for ax, res in zip(axes, [res_cnn, res_rnn]):
    sns.heatmap(
        res["cm"], annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES
    )
    ax.set_title(f"{res['arch']} — Final Test Confusion Matrix\n(Acc: {res['test_acc']}% | Macro F1: {res['test_f1']}%)")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")

plt.tight_layout()
plt.savefig("artifacts/plots/final_test_confusion_matrices.png", dpi=150)
print("\nSaved final confusion matrices to artifacts/plots/final_test_confusion_matrices.png")