
import cv2
import mediapipe as mp
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm

# Project paths
ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "datasets" / "raw_static"
OUTPUT = ROOT / "datasets" / "processed_npy"

OUTPUT.mkdir(parents=True, exist_ok=True)

# MediaPipe setup
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=2,
    min_detection_confidence=0.5
)

def extract_features(image):
    """Extract normalized hand landmarks from an image."""
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = hands.process(image_rgb)

    features = np.zeros(126, dtype=np.float32)

    if not result.multi_hand_landmarks:
        return features, False

    for hand_landmarks, handedness in zip(
        result.multi_hand_landmarks,
        result.multi_handedness
    ):
        points = np.array(
            [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
            dtype=np.float32
        )

        # Normalize relative to wrist
        points -= points[0]
        scale = np.max(np.linalg.norm(points, axis=1))

        if scale > 0:
            points /= scale

        # Assign to left or right hand slot
        label = handedness.classification[0].label

        if label == "Left":
            features[:63] = points.flatten()
        else:
            features[63:] = points.flatten()

    return features, True


X = []
y = []
labels = sorted(
    folder.name for folder in DATASET.iterdir()
    if folder.is_dir() and len(folder.name) == 1
    and folder.name.isalpha()
)

label_map = {i: label for i, label in enumerate(labels)}

print("Alphabet classes:", labels)

for label_id, label in enumerate(labels):
    folder = DATASET / label

    image_files = list(folder.glob("*.jpg"))
    image_files += list(folder.glob("*.jpeg"))
    image_files += list(folder.glob("*.png"))

    print(f"Processing {label}: {len(image_files)} images")

    for image_path in tqdm(image_files, desc=label):
        image = cv2.imread(str(image_path))

        if image is None:
            continue

        features, detected = extract_features(image)

        if detected:
            X.append(features)
            y.append(label_id)

np.save(OUTPUT / "X_static.npy", np.array(X, dtype=np.float32))
np.save(OUTPUT / "y_static.npy", np.array(y, dtype=np.int32))

with open(OUTPUT / "static_label_map.json", "w") as file:
    json.dump(label_map, file, indent=4)

print("\nExtraction completed!")
print("Samples extracted:", len(X))
print("Feature shape:", np.array(X).shape)
print("Saved in:", OUTPUT)

hands.close()
