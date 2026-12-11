
import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import joblib
import json

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "isl_ensemble.joblib"
LABEL_PATH = ROOT / "datasets" / "processed_npy" / "static_label_map.json"

st.set_page_config(
    page_title="ISL Alphabet Recognition",
    page_icon="🤟",
    layout="centered"
)

st.title("ISL Alphabet Recognition")
st.write("Upload an image of an ISL alphabet sign.")

@st.cache_resource
def load_resources():
    model = joblib.load(MODEL_PATH)

    with open(LABEL_PATH, "r") as file:
        label_map = json.load(file)

    return model, label_map

model, label_map = load_resources()

def extract_features(image):
    mp_hands = mp.solutions.hands

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.5
    ) as hands:

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        features = np.zeros(126, dtype=np.float32)

        if not result.multi_hand_landmarks:
            return features, False

        for hand_landmarks, handedness in zip(
            result.multi_hand_landmarks,
            result.multi_handedness
        ):
            points = np.array(
                [[lm.x, lm.y, lm.z]
                 for lm in hand_landmarks.landmark],
                dtype=np.float32
            )

            points -= points[0]

            scale = np.max(
                np.linalg.norm(points, axis=1)
            )

            if scale > 0:
                points /= scale

            label = handedness.classification[0].label

            if label == "Left":
                features[:63] = points.flatten()
            else:
                features[63:] = points.flatten()

        return features, True


uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    file_bytes = np.frombuffer(
        uploaded_file.read(),
        np.uint8
    )

    image = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    if image is None:
        st.error("Could not read this image.")
    else:
        st.image(
    cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
    caption="Uploaded image",
    width=400
)

        if st.button("Recognize ISL Alphabet"):

            features, detected = extract_features(image)

            if not detected:
                st.warning(
                    "No hand detected. Please upload a clear "
                    "image showing the hand sign."
                )
            else:
                probabilities = model.predict_proba(
                    features.reshape(1, -1)
                )[0]

                predicted_id = int(np.argmax(probabilities))
                predicted_letter = label_map[str(predicted_id)]
                confidence = float(probabilities[predicted_id]) * 100

                st.success(
                    f"Recognized Alphabet: {predicted_letter}"
                )

                st.write(
                    f"Model confidence: {confidence:.2f}%"
                )
