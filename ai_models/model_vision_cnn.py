"""
ai_models/model_vision_cnn.py

Trains an image classifier to detect defective vs. good hazelnuts, using
transfer learning (MobileNetV2 pretrained on ImageNet) so it trains fast
even on a CPU.

Why transfer learning? MobileNetV2 already learned to recognize general
visual patterns (edges, textures, shapes) from 1.4 million images. We reuse
that knowledge and only train a small new "head" on top for our specific
task — much faster and more accurate than training a CNN from scratch on
a small dataset like ours (~500 images).

MVTec's folder structure is built for anomaly detection (train/ has ONLY
good images). We instead pool everything together and make our own
train/test split, so this works as a normal supervised classifier,
consistent with the vibration model.

Run with:
    python ai_models/model_vision_cnn.py
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

DATA_DIR = os.path.join("data", "raw", "mvtec", "hazelnut")
MODELS_DIR = os.path.join("ai_models", "saved_models")
IMG_SIZE = (128, 128)
EPOCHS = 10
BATCH_SIZE = 16
LABEL_NAMES = ["Good", "Defective"]


def collect_image_paths():
    """Walks the MVTec hazelnut folders and builds a (path, label) list.
    label 0 = good, label 1 = any defect type (crack, cut, hole, print, etc.)"""
    paths, labels = [], []

    # train/good/ -> all label 0
    train_good_dir = os.path.join(DATA_DIR, "train", "good")
    for fname in os.listdir(train_good_dir):
        paths.append(os.path.join(train_good_dir, fname))
        labels.append(0)

    # test/<subfolder>/ -> "good" subfolder = 0, every other subfolder = 1 (defective)
    test_dir = os.path.join(DATA_DIR, "test")
    for subfolder in os.listdir(test_dir):
        subfolder_path = os.path.join(test_dir, subfolder)
        if not os.path.isdir(subfolder_path):
            continue
        label = 0 if subfolder == "good" else 1
        for fname in os.listdir(subfolder_path):
            paths.append(os.path.join(subfolder_path, fname))
            labels.append(label)

    return paths, labels


def load_images(paths):
    """Loads and preprocesses a list of image file paths into a single array."""
    images = []
    for path in paths:
        img = keras.utils.load_img(path, target_size=IMG_SIZE)
        img_array = keras.utils.img_to_array(img)
        images.append(img_array)
    images = np.array(images)
    return preprocess_input(images)  # MobileNetV2-specific normalization


def build_model():
    base_model = keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,),
        include_top=False,       # don't include MobileNet's original 1000-class classifier
        weights="imagenet",
    )
    base_model.trainable = False  # freeze pretrained weights — we only train the new head

    model = keras.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),  # binary output: probability of "defective"
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("Collecting image paths...")
    paths, labels = collect_image_paths()
    print(f"Found {len(paths)} images total "
          f"({labels.count(0)} good, {labels.count(1)} defective)")

    print("\nSplitting into train/test...")
    paths_train, paths_test, y_train, y_test = train_test_split(
        paths, labels, test_size=0.2, random_state=42, stratify=labels
    )
    print(f"Train: {len(paths_train)} images | Test: {len(paths_test)} images")

    print("\nLoading and preprocessing images (this takes a moment)...")
    X_train = load_images(paths_train)
    X_test = load_images(paths_test)
    y_train = np.array(y_train)
    y_test = np.array(y_test)

    print("\nBuilding model (MobileNetV2 transfer learning)...")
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

    print("\nEvaluating on test set...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}")

    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = (y_pred_probs > 0.5).astype(int).flatten()

    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=LABEL_NAMES))

    print("Confusion matrix (rows=actual, columns=predicted):")
    print(confusion_matrix(y_test, y_pred))

    model_path = os.path.join(MODELS_DIR, "vision_model.keras")
    model.save(model_path)
    print(f"\nModel saved to {model_path}")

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
    plot_path = os.path.join(MODELS_DIR, "vision_training_curves.png")
    plt.savefig(plot_path, dpi=150)
    print(f"Training curve plot saved to {plot_path}")


if __name__ == "__main__":
    main()
