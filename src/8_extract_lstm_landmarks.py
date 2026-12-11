
import cv2
import mediapipe as mp
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm

# Project paths
ROOT = Path(__file__).resolve().parents[1]

VIDEO_DIR = ROOT / "datasets" / "raw_lstm_videos"
OUTPUT_DIR = ROOT / "datasets" / "lstm_sequences"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# LSTM configuration
SEQUENCE_LENGTH = 30
FEATURE_COUNT = 126

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


def extract_features(frame):
    """Extract normalized left/right hand landmarks."""

    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(image_rgb)

    features = np.zeros(FEATURE_COUNT, dtype=np.float32)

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

        label = handedness.classification[0].label

        if label == "Left":
            features[:63] = points.flatten()
        else:
            features[63:] = points.flatten()

    return features, True


def process_video(video_path):
    """Convert one video into a fixed 30-frame sequence."""

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Cannot open: {video_path.name}")
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        return None

    # Select 30 evenly spaced frames
    frame_indices = np.linspace(
        0,
        total_frames - 1,
        SEQUENCE_LENGTH
    ).astype(int)

    sequence = []
    detected_count = 0

    for frame_index in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))

        success, frame = cap.read()

        if not success:
            sequence.append(
                np.zeros(FEATURE_COUNT, dtype=np.float32)
            )
            continue

        features, detected = extract_features(frame)

        sequence.append(features)

        if detected:
            detected_count += 1

    cap.release()

    # Reject videos where hands were barely detected
    if detected_count < 5:
        print(
            f"Skipped {video_path.name}: "
            f"only {detected_count} frames detected"
        )
        return None

    return np.array(sequence, dtype=np.float32)


# Alphabet classes
labels = sorted(
    folder.name
    for folder in VIDEO_DIR.iterdir()
    if folder.is_dir()
    and len(folder.name) == 1
    and folder.name.isalpha()
)

label_map = {
    index: label
    for index, label in enumerate(labels)
}

X = []
y = []

print("Alphabet classes:", labels)
print("Sequence length:", SEQUENCE_LENGTH)
print("Features per frame:", FEATURE_COUNT)

# Process all videos
for label_id, label in enumerate(labels):

    folder = VIDEO_DIR / label

    videos = sorted(folder.glob("*.mp4"))

    print(f"\nProcessing {label}: {len(videos)} videos")

    for video_path in tqdm(videos, desc=label):

        sequence = process_video(video_path)

        if sequence is not None:
            X.append(sequence)
            y.append(label_id)

hands.close()

# Save processed sequences
X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int32)

np.save(OUTPUT_DIR / "X_lstm.npy", X)
np.save(OUTPUT_DIR / "y_lstm.npy", y)

with open(OUTPUT_DIR / "lstm_label_map.json", "w") as file:
    json.dump(label_map, file, indent=4)

print("\nLSTM LANDMARK EXTRACTION COMPLETED")
print("Accepted videos:", len(X))
print("Rejected videos:", len(y) if len(X) == 0 else "See messages above")
print("X shape:", X.shape)
print("y shape:", y.shape)
print("Saved in:", OUTPUT_DIR)
