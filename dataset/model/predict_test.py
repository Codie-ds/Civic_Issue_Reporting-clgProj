import os
import cv2
import numpy as np
import tensorflow as tf

# ------------------------------------------------------
# ✅ PATHS (same logic as train_cnn.py)
# ------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))                 # dataset/model
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))     # project root

MODEL_PATH = os.path.join(PROJECT_DIR, "model", "cnn_pothole_severity.h5")

# ------------------------------------------------------
# ✅ SETTINGS
# ------------------------------------------------------
IMG_SIZE = 128
CLASS_NAMES = ["deep", "medium", "normal"]

# ------------------------------------------------------
# ✅ Priority mapping
# ------------------------------------------------------
def priority_from_label(label):
    if label == "deep":
        return "HIGH"
    elif label == "medium":
        return "MEDIUM"
    elif label == "normal":
        return "LOW"
    else:
        return "REJECT / NO POTHOLE"

# ------------------------------------------------------
# ✅ Preprocess image
# ------------------------------------------------------
def preprocess_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"❌ Cannot read image: {img_path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)  # (1, 128, 128, 3)

    return img

# ------------------------------------------------------
# ✅ MAIN
# ------------------------------------------------------
if __name__ == "__main__":
    print("✅ Loading model from:", MODEL_PATH)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"❌ Model not found at: {MODEL_PATH}\nTrain model first.")

    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Model loaded successfully!")

    # 🔥 Put your test image path here
    TEST_IMAGE = r"dataset\train\images\1_jpg.rf.2c39bb4ef6bf88763a4e19afa9d87679.jpg"   # <-- change this

    if not os.path.exists(TEST_IMAGE):
        raise FileNotFoundError(f"❌ Test image not found: {TEST_IMAGE}")

    x = preprocess_image(TEST_IMAGE)

    # prediction
    preds = model.predict(x)[0]  # 1D array of 4 probabilities
    pred_index = int(np.argmax(preds))
    confidence = float(preds[pred_index])

    label = CLASS_NAMES[pred_index]
    priority = priority_from_label(label)

    print("\n✅ Prediction Result")
    print("-------------------")
    print("Image:", TEST_IMAGE)
    print("Predicted label:", label)
    print("Confidence:", round(confidence * 100, 2), "%")
    print("Priority:", priority)

    print("\n✅ Full Probabilities:")
    for i, c in enumerate(CLASS_NAMES):
        print(f"{c}: {preds[i]:.4f}")
