import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from collections import Counter


# ------------------------------------------------------
# ✅ PATHS (FIXED FOR: dataset/model/train_cnn.py)
# ------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))                 # civic-pothole-ai/dataset/model
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))     # civic-pothole-ai
DATASET_DIR = os.path.join(PROJECT_DIR, "dataset")                    # civic-pothole-ai/dataset

TRAIN_IMG_DIR = os.path.join(DATASET_DIR, "train", "images")
TRAIN_CSV = os.path.join(DATASET_DIR, "severity_labels_train.csv")

MODEL_OUT = os.path.join(PROJECT_DIR, "model", "cnn_pothole_severity.h5")


# ------------------------------------------------------
# ✅ SETTINGS
# ------------------------------------------------------
IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 15

# 4 classes
CLASS_NAMES = ["no_pothole", "normal", "medium", "deep"]


# ------------------------------------------------------
# ✅ Load CSV and Images
# ------------------------------------------------------
def load_dataset(csv_path, img_dir):
    df = pd.read_csv(csv_path)

    X, y = [], []

    for _, row in df.iterrows():
        img_name = row["image"]
        label = row["label"]

        img_path = os.path.join(img_dir, img_name)
        if not os.path.exists(img_path):
            continue

        img = cv2.imread(img_path)
        if img is None:
            continue

        # ✅ Convert to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0

        X.append(img)
        y.append(label)

    X = np.array(X, dtype=np.float32)
    y = np.array(y)

    print(f"✅ Loaded {len(X)} images from: {csv_path}")
    print("✅ Label distribution:", Counter(y))
    return X, y


# ------------------------------------------------------
# ✅ CNN MODEL (FROM SCRATCH)
# ------------------------------------------------------
def build_cnn(num_classes):
    model = models.Sequential([
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),

        layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


# ------------------------------------------------------
# ✅ MAIN
# ------------------------------------------------------
if __name__ == "__main__":
    print("✅ PROJECT_DIR:", PROJECT_DIR)
    print("✅ DATASET_DIR:", DATASET_DIR)
    print("✅ TRAIN_CSV:", TRAIN_CSV)
    print("✅ TRAIN_IMG_DIR:", TRAIN_IMG_DIR)

    # Check files exist
    if not os.path.exists(TRAIN_CSV):
        raise FileNotFoundError(f"❌ Train CSV not found: {TRAIN_CSV}")

    if not os.path.exists(TRAIN_IMG_DIR):
        raise FileNotFoundError(f"❌ Train images folder not found: {TRAIN_IMG_DIR}")

    # Load full dataset
    X, y = load_dataset(TRAIN_CSV, TRAIN_IMG_DIR)

    if len(X) == 0:
        raise ValueError("❌ No images loaded. Check CSV image names and folder paths.")

    # Encode labels
    le = LabelEncoder()
    le.fit(CLASS_NAMES)

    y_enc = le.transform(y)
    print("✅ Label mapping:", dict(zip(le.classes_, le.transform(le.classes_))))

    # ✅ Internal split (80/20)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y_enc,
        test_size=0.2,
        random_state=42,
        stratify=y_enc
    )

    print(f"✅ Training samples: {len(X_train)}")
    print(f"✅ Validation samples: {len(X_val)}")

    # Build model
    model = build_cnn(num_classes=len(CLASS_NAMES))
    model.summary()

    # Train
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE
    )

    # Save model
    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    model.save(MODEL_OUT)
    print("\n✅ Model saved at:", MODEL_OUT)

    # Evaluate
    loss, acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"✅ Validation Accuracy: {acc*100:.2f}%")
