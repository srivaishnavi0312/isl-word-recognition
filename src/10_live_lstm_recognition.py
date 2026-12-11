
import cv2
import mediapipe as mp
import numpy as np
import json
from pathlib import Path
from collections import deque, Counter
from tensorflow.keras.models import load_model

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "lstm" / "isl_lstm.keras"
LABEL_PATH = ROOT / "models" / "lstm" / "lstm_label_map.json"

SEQUENCE_LENGTH = 30
FEATURE_COUNT = 126
CONFIDENCE_THRESHOLD = 0.60

# Load trained LSTM
model = load_model(MODEL_PATH)

with open(LABEL_PATH, "r") as f:
    label_map = json.load(f)

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def extract_features(frame):
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(image_rgb)

    features = np.zeros(FEATURE_COUNT, dtype=np.float32)

    if not result.multi_hand_landmarks:
        return features, False, result

    for hand_landmarks, handedness in zip(
        result.multi_hand_landmarks,
        result.multi_handedness
    ):
        points = np.array(
            [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
            dtype=np.float32
        )

        points -= points[0]
        scale = np.max(np.linalg.norm(points, axis=1))

        if scale > 0:
            points /= scale

        label = handedness.classification[0].label

        if label == "Left":
            features[:63] = points.flatten()
        else:
            features[63:] = points.flatten()

    return features, True, result


sequence = deque(maxlen=SEQUENCE_LENGTH)
predictions = deque(maxlen=5)

word = ""
current_letter = ""
last_added_letter = ""

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open webcam.")
    hands.close()
    raise SystemExit

print("\nLIVE LSTM RECOGNITION STARTED")
print("Hold a sign steadily for prediction.")
print("A = Add predicted letter")
print("U = Undo last letter")
print("C = Clear word")
print("Q = Quit")

try:
    while True:
        success, frame = cap.read()

        if not success:
            print("Webcam frame could not be read.")
            break

        frame = cv2.flip(frame, 1)

        features, detected, result = extract_features(frame)

        if detected:
            sequence.append(features)

            for hand_landmarks in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )
        else:
            sequence.clear()
            predictions.clear()
            current_letter = ""

        if len(sequence) == SEQUENCE_LENGTH:
            input_data = np.expand_dims(
                np.array(sequence, dtype=np.float32),
                axis=0
            )

            probabilities = model.predict(input_data, verbose=0)[0]
            predicted_id = int(np.argmax(probabilities))
            confidence = float(probabilities[predicted_id])

            predicted_letter = label_map[str(predicted_id)]

            if confidence >= CONFIDENCE_THRESHOLD:
                predictions.append(predicted_letter)

                if predictions:
                    current_letter = Counter(predictions).most_common(1)[0][0]
            else:
                current_letter = ""

        cv2.putText(
            frame,
            f"Prediction: {current_letter}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Word: {word}",
            (20, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 200, 0),
            2
        )

        cv2.putText(
            frame,
            f"Frames: {len(sequence)}/{SEQUENCE_LENGTH}",
            (20, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.imshow("ISL Live LSTM Recognition", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("a"):
            if current_letter:
                word += current_letter
                print("Current word:", word)
                sequence.clear()
                predictions.clear()
                current_letter = ""

        elif key == ord("u"):
            word = word[:-1]
            print("Undo:", word)

        elif key == ord("c"):
            word = ""
            print("Word cleared")

        elif key == ord("q"):
            break

finally:
    cap.release()
    hands.close()
    cv2.destroyAllWindows()

print("Final word:", word)
