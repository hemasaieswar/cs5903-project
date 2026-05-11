import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout, Conv1D, MaxPooling1D, Flatten, LSTM
from tensorflow.keras.callbacks import EarlyStopping

from config import MAIN_DATASET_CSV, RANDOM_STATE, TEST_SIZE, RESULTS_DIR
from utils import ensure_dir, summarize_metrics, save_metrics
from visualize import plot_confusion_matrix, plot_roc_curve, plot_training_history, plot_metrics_comparison
FEATURES = [
    "total_bytes", "packet_count", "duration", "byte_rate", "packet_rate",
    "bytes_per_packet", "directional_asymmetry", "upload_bytes",
    "download_bytes", "upload_rate"
]

def build_mlp(input_dim):
    model = Sequential([
        Dense(64, activation="relu", input_shape=(input_dim,)),
        Dropout(0.3),
        Dense(32, activation="relu"),
        Dropout(0.2),
        Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

def build_cnn(input_len):
    model = Sequential([
        Conv1D(32, kernel_size=3, activation="relu", input_shape=(input_len, 1)),
        MaxPooling1D(pool_size=2),
        Flatten(),
        Dense(32, activation="relu"),
        Dropout(0.2),
        Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

def build_lstm(input_len):
    model = Sequential([
        LSTM(32, input_shape=(input_len, 1)),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

def run():
    ensure_dir(RESULTS_DIR / "metrics")

    df = pd.read_csv(MAIN_DATASET_CSV)
    df = df.dropna(subset=["label"])

    X = df[FEATURES].values
    y = df["label"].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    early = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

    # MLP
    mlp = build_mlp(X_train_scaled.shape[1])
    history_mlp = mlp.fit(
        X_train_scaled, y_train,
        validation_split=0.2,
        epochs=30,
        batch_size=128,
        callbacks=[early],
        verbose=0
    )
    mlp_prob = mlp.predict(X_test_scaled).flatten()
    mlp_pred = (mlp_prob > 0.5).astype(int)
    mlp_metrics = summarize_metrics(y_test, mlp_pred)
    save_metrics(mlp_metrics, RESULTS_DIR / "metrics" / "mlp_metrics.csv")
    plot_training_history(history_mlp, "MLP")
    plot_confusion_matrix(y_test, mlp_pred, "MLP")
    plot_roc_curve(y_test, mlp_prob, "MLP")
    print("MLP complete")

    # CNN input shape: (samples, timesteps/features, channels)
    X_train_cnn = X_train_scaled.reshape((X_train_scaled.shape[0], X_train_scaled.shape[1], 1))
    X_test_cnn = X_test_scaled.reshape((X_test_scaled.shape[0], X_test_scaled.shape[1], 1))

    cnn = build_cnn(X_train_scaled.shape[1])
    history_cnn = cnn.fit(
        X_train_cnn, y_train,
        validation_split=0.2,
        epochs=30,
        batch_size=128,
        callbacks=[early],
        verbose=0
    )
    cnn_prob = cnn.predict(X_test_cnn).flatten()
    cnn_pred = (cnn_prob > 0.5).astype(int)
    cnn_metrics = summarize_metrics(y_test, cnn_pred)
    save_metrics(cnn_metrics, RESULTS_DIR / "metrics" / "cnn_metrics.csv")
    plot_training_history(history_cnn, "1D CNN")
    plot_confusion_matrix(y_test, cnn_pred, "1D CNN")
    plot_roc_curve(y_test, cnn_prob, "1D CNN")
    print("1D CNN complete")

    # LSTM on same feature sequence shape
    lstm = build_lstm(X_train_scaled.shape[1])
    history_lstm = lstm.fit(
        X_train_cnn, y_train,
        validation_split=0.2,
        epochs=30,
        batch_size=128,
        callbacks=[early],
        verbose=0
    )
    lstm_prob = lstm.predict(X_test_cnn).flatten()
    lstm_pred = (lstm_prob > 0.5).astype(int)
    lstm_metrics = summarize_metrics(y_test, lstm_pred)
    save_metrics(lstm_metrics, RESULTS_DIR / "metrics" / "lstm_metrics.csv")
    plot_training_history(history_lstm, "LSTM")
    plot_confusion_matrix(y_test, lstm_pred, "LSTM")
    plot_roc_curve(y_test, lstm_prob, "LSTM")
    print("LSTM complete")

    print("\nMLP:\n", mlp_metrics["classification_report"])
    print("\nCNN:\n", cnn_metrics["classification_report"])
    print("\nLSTM:\n", lstm_metrics["classification_report"])
    
    # Generate comparative plot
    plot_metrics_comparison()

if __name__ == "__main__":
    run()
