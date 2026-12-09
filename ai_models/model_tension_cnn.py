"""
ai_models/model_tension_cnn.py

Trains a small 1D-CNN to classify voltage windows as normal (0) or
faulty (1). A CNN suits this signal because sags and swells are LOCAL
events (a short stretch of abnormal voltage), which convolution filters
detect well wherever they occur in the window.

Run with:
    python ai_models/model_tension_cnn.py
"""

import os
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

PROCESSED_DIR = os.path.join("data", "processed")
MODELS_DIR = os.path.join("ai_models", "saved_models")
WINDOW_SIZE = 50
EPOCHS = 15
BATCH_SIZE = 32
LABEL_NAMES = ["Normal", "Fault (voltage)"]


def load_data():
    X_train = np.load(os.path.join(PROCESSED_DIR, "tension_X_train.npy"))
    X_test = np.load(os.path.join(PROCESSED_DIR, "tension_X_test.npy"))
    y_train = np.load(os.path.join(PROCESSED_DIR, "tension_y_train.npy"))
    y_test = np.load(os.path.join(PROCESSED_DIR, "tension_y_test.npy"))
    return X_train, X_test, y_train, y_test


def build_model():
    model = keras.Sequential([
        layers.Input(shape=(WINDOW_SIZE, 1)),
        layers.Conv1D(16, kernel_size=5, activation="relu"),
        layers.MaxPooling1D(2),
        layers.Conv1D(32, kernel_size=3, activation="relu"),
        layers.GlobalAveragePooling1D(),
        layers.Dense(16, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("Loading preprocessed tension data...")
    X_train, X_test, y_train, y_test = load_data()
    print(f"Train: {X_train.shape} | Test: {X_test.shape}")

    model = build_model()
    model.summary()

    print("\nTraining...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=1,
    )

    print("\nEvaluating on test set...")
    _, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}")

    y_pred = (model.predict(X_test, verbose=0) > 0.5).astype(int).flatten()
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=LABEL_NAMES))
    print("Confusion matrix (rows=actual, columns=predicted):")
    print(confusion_matrix(y_test, y_pred))

    model_path = os.path.join(MODELS_DIR, "tension_model.keras")
    model.save(model_path)
    print(f"\nModel saved to {model_path}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["accuracy"], label="train")
    axes[0].plot(history.history["val_accuracy"], label="test")
    axes[0].set_title("Accuracy over epochs")
    axes[0].legend()
    axes[1].plot(history.history["loss"], label="train")
    axes[1].plot(history.history["val_loss"], label="test")
    axes[1].set_title("Loss over epochs")
    axes[1].legend()
    plt.tight_layout()
    plot_path = os.path.join(MODELS_DIR, "tension_training_curves.png")
    plt.savefig(plot_path, dpi=150)
    print(f"Training curve plot saved to {plot_path}")


if __name__ == "__main__":
    main()
