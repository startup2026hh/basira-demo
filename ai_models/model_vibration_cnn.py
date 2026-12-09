"""
ai_models/model_vibration_cnn.py

Trains a 1D Convolutional Neural Network to classify vibration windows into
4 classes: Normal, Inner race fault, Ball fault, Outer race fault.

Uses the preprocessed data from data/processed/ (created by preprocessing.py).

Run with:
    python ai_models/model_vibration_cnn.py
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

PROCESSED_DIR = os.path.join("data", "processed")
MODELS_DIR = os.path.join("ai_models", "saved_models")
LABEL_NAMES = ["Normal", "Inner race fault", "Ball fault", "Outer race fault"]

WINDOW_SIZE = 1024
EPOCHS = 20
BATCH_SIZE = 32


def load_data():
    X_train = np.load(os.path.join(PROCESSED_DIR, "X_train.npy"))
    X_test = np.load(os.path.join(PROCESSED_DIR, "X_test.npy"))
    y_train = np.load(os.path.join(PROCESSED_DIR, "y_train.npy"))
    y_test = np.load(os.path.join(PROCESSED_DIR, "y_test.npy"))

    # Conv1D layers expect 3D input: (n_samples, n_timesteps, n_channels).
    # Our data is currently (n_samples, WINDOW_SIZE) -> add a channel dimension of 1.
    X_train = X_train.reshape(-1, WINDOW_SIZE, 1)
    X_test = X_test.reshape(-1, WINDOW_SIZE, 1)

    return X_train, X_test, y_train, y_test


def build_model():
    model = keras.Sequential([
        layers.Input(shape=(WINDOW_SIZE, 1)),

        layers.Conv1D(filters=16, kernel_size=5, activation="relu"),
        layers.MaxPooling1D(pool_size=2),

        layers.Conv1D(filters=32, kernel_size=5, activation="relu"),
        layers.MaxPooling1D(pool_size=2),

        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),  # randomly disables 30% of neurons during training to reduce overfitting

        layers.Dense(4, activation="softmax"),  # 4 classes, outputs a probability per class
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",  # correct loss for integer labels (0,1,2,3)
        metrics=["accuracy"],
    )
    return model


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("Loading preprocessed data...")
    X_train, X_test, y_train, y_test = load_data()
    print(f"Train: {X_train.shape} | Test: {X_test.shape}")

    print("\nBuilding model...")
    model = build_model()
    model.summary()

    print("\nTraining...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1,
    )

    # ---- Evaluate ----
    print("\nEvaluating on test set...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}")

    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=LABEL_NAMES))

    print("Confusion matrix (rows=actual, columns=predicted):")
    print(confusion_matrix(y_test, y_pred))

    # ---- Save the trained model ----
    model_path = os.path.join(MODELS_DIR, "vibration_model.keras")
    model.save(model_path)
    print(f"\nModel saved to {model_path}")

    # ---- Save a training curve plot (useful for chapter 3/4 figures) ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["accuracy"], label="train")
    axes[0].plot(history.history["val_accuracy"], label="test")
    axes[0].set_title("Accuracy over epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="train")
    axes[1].plot(history.history["val_loss"], label="test")
    axes[1].set_title("Loss over epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plot_path = os.path.join(MODELS_DIR, "training_curves.png")
    plt.savefig(plot_path, dpi=150)
    print(f"Training curve plot saved to {plot_path} — use this in chapter 4.")


if __name__ == "__main__":
    main()
