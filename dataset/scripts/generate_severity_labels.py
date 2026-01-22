import os
import cv2
from collections import Counter

# -----------------------------------------------------------
# ✅ AUTO PATH HANDLING (No confusion, works from anywhere)
# -----------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))      # dataset/scripts/
DATASET_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))  # dataset/

TRAIN_IMG_DIR = os.path.join(DATASET_DIR, "train", "images")
TRAIN_LBL_DIR = os.path.join(DATASET_DIR, "train", "labels")

VAL_IMG_DIR = os.path.join(DATASET_DIR, "val", "images")
VAL_LBL_DIR = os.path.join(DATASET_DIR, "val", "labels")

OUT_TRAIN_CSV = os.path.join(DATASET_DIR, "severity_labels_train.csv")
OUT_VAL_CSV = os.path.join(DATASET_DIR, "severity_labels_val.csv")


# -----------------------------------------------------------
# ✅ SEVERITY LABEL RULES (You can adjust thresholds)
# -----------------------------------------------------------
def severity_from_area(area_ratio: float) -> str:
    """
    area_ratio = pothole_bbox_area / image_area
    """
    if area_ratio < 0.02:
        return "normal"
    elif area_ratio < 0.06:
        return "medium"
    else:
        return "deep"


# -----------------------------------------------------------
# ✅ Main labeling function
# -----------------------------------------------------------
def generate_csv(img_dir, lbl_dir, out_csv):
    results = []

    if not os.path.exists(img_dir):
        raise FileNotFoundError(f"Images folder not found: {img_dir}")
    if not os.path.exists(lbl_dir):
        raise FileNotFoundError(f"Labels folder not found: {lbl_dir}")

    for img_name in os.listdir(img_dir):
        if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        img_path = os.path.join(img_dir, img_name)
        label_path = os.path.join(lbl_dir, os.path.splitext(img_name)[0] + ".txt")

        img = cv2.imread(img_path)
        if img is None:
            continue

        h, w = img.shape[:2]

        # ✅ if label file missing or empty => no pothole
        if not os.path.exists(label_path) or os.path.getsize(label_path) == 0:
            results.append((img_name, "no_pothole"))
            continue

        with open(label_path, "r") as f:
            lines = [ln.strip() for ln in f.readlines() if ln.strip()]

        if len(lines) == 0:
            results.append((img_name, "no_pothole"))
            continue

        # ✅ pick largest bounding box (if multiple)
        max_area = 0

        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                continue

            cls, x, y, bw, bh = map(float, parts)

            box_w = bw * w
            box_h = bh * h
            area = box_w * box_h
            max_area = max(max_area, area)

        area_ratio = max_area / (w * h)
        sev = severity_from_area(area_ratio)
        results.append((img_name, sev))

    # ✅ Save CSV
    with open(out_csv, "w") as f:
        f.write("image,label\n")
        for img, lab in results:
            f.write(f"{img},{lab}\n")

    print("✅ Saved CSV:", out_csv)
    print("✅ Total images processed:", len(results))
    print("✅ Label counts:", Counter([lab for _, lab in results]))

    return results


# -----------------------------------------------------------
# ✅ Run script
# -----------------------------------------------------------
if __name__ == "__main__":
    print("\n--- Generating severity labels (TRAIN) ---")
    generate_csv(TRAIN_IMG_DIR, TRAIN_LBL_DIR, OUT_TRAIN_CSV)

    # Optional validation set
    if os.path.exists(VAL_IMG_DIR) and os.path.exists(VAL_LBL_DIR):
        print("\n--- Generating severity labels (VAL) ---")
        generate_csv(VAL_IMG_DIR, VAL_LBL_DIR, OUT_VAL_CSV)
    else:
        print("\n⚠️ Validation folders not found, skipping VAL CSV.")
        print("Expected:", VAL_IMG_DIR)
        print("Expected:", VAL_LBL_DIR)
