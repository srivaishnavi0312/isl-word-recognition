import gc
import importlib.util
import json
import tempfile
import threading
from collections import Counter, deque
from pathlib import Path

import av
import cv2
import gdown
import joblib
import mediapipe as mp
import numpy as np
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer


# ============================================================
# 1. STREAMLIT PAGE CONFIGURATION (MUST BE FIRST ST COMMAND)
# ============================================================

st.set_page_config(
    page_title="ISL Recognition System",
    page_icon="🤟",
    layout="wide",
)


# ============================================================
# 2. PATHS, MODEL DOWNLOADER, AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

STATIC_MODEL_PATH = ROOT / "models" / "isl_ensemble.joblib"
STATIC_LABEL_PATH = (
    ROOT / "datasets" / "processed_npy" / "static_label_map.json"
)
STATIC_DATASET_DIR = ROOT / "datasets" / "static_isl"

DYNAMIC_MODEL_PATH = ROOT / "models" / "lstm" / "isl_lstm.h5"
DYNAMIC_LABEL_PATH = (
    ROOT / "models" / "lstm" / "lstm_label_map.json"
)

SEQUENCE_LENGTH = 30
FEATURE_COUNT = 126

CONFIDENCE_THRESHOLD = 0.60
MAX_VIDEO_FRAMES = 1800
FRAME_SAMPLE_INTERVAL = 3


@st.cache_resource
def ensure_models_downloaded():
    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_files = {
        models_dir / "isl_ensemble.joblib": "https://drive.google.com/uc?id=1jKztuBVZEIV42RkuKTrNB7DsZyqFUrMK",
    }
    for path, url in model_files.items():
        if not path.exists() or path.stat().st_size < 1024 * 1024:
            with st.spinner(f"Downloading {path.name}..."):
                gdown.download(url, str(path), quiet=False)


ensure_models_downloaded()


# ============================================================
# 3. LOAD GEMINI AND OFFLINE TTS MODULES
# ============================================================

def load_local_module(module_name, file_name):
    module_path = ROOT / "src" / file_name

    if not module_path.exists():
        raise FileNotFoundError(
            f"Required module not found: {module_path}"
        )

    spec = importlib.util.spec_from_file_location(
        module_name,
        module_path,
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            f"Could not load {file_name}"
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


gemini_module = load_local_module(
    "gemini_grammar",
    "11_gemini_grammar.py",
)

tts_module = load_local_module(
    "text_to_speech",
    "12_text_to_speech.py",
)

correct_grammar = gemini_module.correct_grammar
speak_text = tts_module.speak_text


# ============================================================
# 4. HEADER DISPLAY
# ============================================================

st.title("🤟 Real-Time AI Indian Sign Language Recognition")

st.write(
    "Static ISL alphabet recognition using RF + KNN and "
    "dynamic ISL alphabet recognition using LSTM, "
    "with Gemini English grammar correction and offline speech."
)


# ============================================================
# 5. LOAD TRAINED MODELS
# ============================================================

@st.cache_resource
def load_static_resources():
    if not STATIC_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Static model missing: {STATIC_MODEL_PATH}"
        )

    if not STATIC_LABEL_PATH.exists():
        raise FileNotFoundError(
            f"Static label map missing: {STATIC_LABEL_PATH}"
        )

    model = joblib.load(STATIC_MODEL_PATH)

    with open(
        STATIC_LABEL_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        labels = json.load(file)

    return model, labels


@st.cache_resource
def load_dynamic_resources():
    from tensorflow.keras.models import load_model
    if not DYNAMIC_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"LSTM model missing: {DYNAMIC_MODEL_PATH}"
        )

    if not DYNAMIC_LABEL_PATH.exists():
        raise FileNotFoundError(
            f"LSTM label map missing: {DYNAMIC_LABEL_PATH}"
        )

    model = load_model(DYNAMIC_MODEL_PATH, compile=False)

    with open(
        DYNAMIC_LABEL_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        labels = json.load(file)

    return model, labels


@st.cache_resource
def load_static_dataset_index(dataset_dir: Path):
    index_items = []

    if not dataset_dir.exists():
        return index_items

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    for file_path in sorted(dataset_dir.rglob("*")):
        if not file_path.is_file() or file_path.suffix.lower() not in image_exts:
            continue

        label_name = file_path.parent.name.strip()

        if not label_name or label_name == dataset_dir.name:
            continue

        img = cv2.imread(str(file_path))

        if img is None:
            continue

        feats = extract_static_features(img)

        if feats is not None and len(feats) == FEATURE_COUNT:
            norm = np.linalg.norm(feats)
            if norm > 0:
                feats = feats / norm
            index_items.append((label_name, feats))

    return index_items


try:
    static_model, static_labels = load_static_resources()
    dynamic_model, dynamic_labels = load_dynamic_resources()
    static_dataset_index = load_static_dataset_index(STATIC_DATASET_DIR)
except Exception as error:
    st.error(f"Model loading error: {error}")
    st.stop()


# ============================================================
# 6. LABEL MAP CONVERSION
# ============================================================

def decode_label(prediction, labels):
    prediction = prediction.item() if hasattr(
        prediction, "item"
    ) else prediction

    prediction_string = str(prediction)

    # Mapping format: {"0": "A", "1": "B"}
    if prediction_string in labels:
        return str(labels[prediction_string])

    # Mapping format: {"A": 0, "B": 1}
    for label, index in labels.items():
        if str(index) == prediction_string:
            return str(label)

    # Mapping may use numeric classes and model output indices.
    if isinstance(prediction, (int, np.integer)):
        values = list(labels.keys())
        if 0 <= int(prediction) < len(values):
            return str(values[int(prediction)])

    return prediction_string


# ============================================================
# 7. MEDIAPIPE HAND FEATURE EXTRACTION & LANDMARK DRAWING
# ============================================================

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
@st.cache_resource
def get_static_hands_detector():
    return mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.5,
    )

def draw_hand_landmarks(image, result):
    if result and result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                image,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style(),
            )


def extract_features_from_result(result):
    left_features = np.zeros(63, dtype=np.float32)
    right_features = np.zeros(63, dtype=np.float32)

    if not result.multi_hand_landmarks:
        return np.concatenate([left_features, right_features])

    for index, hand_landmarks in enumerate(result.multi_hand_landmarks):
        if index >= 2:
            break

        coordinates = np.array(
            [
                [landmark.x, landmark.y, landmark.z]
                for landmark in hand_landmarks.landmark
            ],
            dtype=np.float32,
        )

        coordinates -= coordinates[0]
        scale = np.max(np.abs(coordinates))
        if scale > 0:
            coordinates /= scale

        hand_vector = coordinates.flatten()
        handedness = "Right"
        if result.multi_handedness and index < len(result.multi_handedness):
            handedness = result.multi_handedness[index].classification[0].label

        if handedness == "Left":
            left_features = hand_vector
        else:
            right_features = hand_vector

    return np.concatenate([left_features, right_features]).astype(np.float32)


def extract_static_features(image):
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = get_static_hands_detector().process(rgb_image)

    if not result.multi_hand_landmarks:
        return None

    return extract_features_from_result(result)


# ============================================================
# 8. STATIC IMAGE RECOGNITION
# ============================================================

def predict_static_image(image):
    features = extract_static_features(image)
    static_model, static_labels = load_static_resources()

    if features is None:
        return None, 0.0, "No hand detected in the image."

    if len(features) != FEATURE_COUNT:
        return None, 0.0, "Invalid landmark feature count."

    input_data = features.reshape(1, FEATURE_COUNT)
    probabilities = static_model.predict_proba(input_data)[0]
    best_index = int(np.argmax(probabilities))
    predicted_class = static_model.classes_[best_index]
    predicted_label = decode_label(predicted_class, static_labels)
    confidence = float(probabilities[best_index])

    if confidence < CONFIDENCE_THRESHOLD:
        return (
            "?",
            confidence,
            "Low confidence. Please try another image.",
        )

    return predicted_label, confidence, None


# ============================================================
# 9. DYNAMIC LSTM SEQUENCE FEATURE EXTRACTION + STATIC CHECK
# ============================================================

def extract_lstm_features_from_result(result):
    left_features = np.zeros(63, dtype=np.float32)
    right_features = np.zeros(63, dtype=np.float32)

    if not result.multi_hand_landmarks:
        return np.concatenate([left_features, right_features])

    for hand_landmarks, handedness in zip(
        result.multi_hand_landmarks,
        result.multi_handedness,
    ):
        points = np.array(
            [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
            dtype=np.float32,
        )

        points -= points[0]
        scale = np.max(np.linalg.norm(points, axis=1))
        if scale > 0:
            points /= scale

        hand_vector = points.flatten()
        label = handedness.classification[0].label

        if label == "Left":
            left_features = hand_vector
        else:
            right_features = hand_vector

    return np.concatenate([left_features, right_features]).astype(np.float32)


def cross_check_with_static_model(lstm_letter, lstm_conf, reference_features):
    if reference_features is None or len(reference_features) != FEATURE_COUNT:
        return lstm_letter, lstm_conf

    probs = static_model.predict_proba(
        reference_features.reshape(1, FEATURE_COUNT)
    )[0]
    best_idx = int(np.argmax(probs))
    static_letter = decode_label(static_model.classes_[best_idx], static_labels)
    static_conf = float(probs[best_idx])

    if static_letter == lstm_letter:
        return lstm_letter, min(1.0, max(lstm_conf, (lstm_conf + static_conf) / 2))

    if static_conf >= CONFIDENCE_THRESHOLD and static_conf > lstm_conf + 0.15:
        return static_letter, static_conf

    return lstm_letter, lstm_conf


def extract_sequence_features(frames):
    sequence_features = []
    detected_frames = 0
    last_valid_features = None

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as hands:
        for frame in frames:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb_frame)
            features = extract_lstm_features_from_result(result)

            if result.multi_hand_landmarks:
                detected_frames += 1
                last_valid_features = features.copy()

            sequence_features.append(features)

    if detected_frames < 5:
        return None, None, (
            "Hands were detected in fewer than 5 frames. "
            "Please record the sign clearly."
        )

    sequence = np.asarray(sequence_features, dtype=np.float32)
    if sequence.shape != (SEQUENCE_LENGTH, FEATURE_COUNT):
        return None, None, "Invalid LSTM input sequence shape."

    return sequence, last_valid_features, None


# ============================================================
# 10. DYNAMIC LSTM PREDICTION (30 FRAMES + MAJORITY VOTE)
# ============================================================

def predict_dynamic_sequence(frames):
    if len(frames) != SEQUENCE_LENGTH:
        return None, 0.0, (
            f"LSTM requires exactly {SEQUENCE_LENGTH} frames."
        )

    sequence, frame_matches, error = extract_sequence_features(frames)

    if error:
        return None, 0.0, error
    dynamic_model, dynamic_labels = load_dynamic_resources()
    input_data = sequence.reshape(1, SEQUENCE_LENGTH, FEATURE_COUNT)
    predictions = dynamic_model(input_data, training=False).numpy()
    probabilities = predictions[0]
    best_index = int(np.argmax(probabilities))

    lstm_letter = decode_label(best_index, dynamic_labels)
    lstm_conf = float(probabilities[best_index])

    final_letter, final_conf = majority_vote_letter(
        lstm_letter,
        lstm_conf,
        frame_matches,
    )

    if final_conf < CONFIDENCE_THRESHOLD or final_letter == "?":
        return "?", final_conf, "Low confidence prediction."

    return final_letter, final_conf, None


# ============================================================
# 11. PROCESS COMPLETE VIDEO INTO 30-FRAME LETTERS
# ============================================================

def recognize_dynamic_video(frames):
    if len(frames) < SEQUENCE_LENGTH:
        return [], (
            f"Video is too short. At least {SEQUENCE_LENGTH} sampled frames "
            "are required per letter."
        )

    results = []
    total_sequences = len(frames) // SEQUENCE_LENGTH

    for index in range(total_sequences):
        start = index * SEQUENCE_LENGTH
        end = start + SEQUENCE_LENGTH
        sequence_frames = frames[start:end]

        letter, confidence, error = predict_dynamic_sequence(sequence_frames)
        if error and letter is None:
            continue

        if letter != "?":
            results.append((letter, confidence))

    if not results:
        return [], "No valid signs were detected. Try recording the video again."

    return results, None


# ============================================================
# 12. VIDEO UPLOAD FRAME EXTRACTION
# ============================================================

def read_video_frames(video_bytes, suffix):
    temporary_path = None
    frames = []

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix,
        ) as temporary_file:
            temporary_file.write(video_bytes)
            temporary_path = temporary_file.name

        capture = cv2.VideoCapture(temporary_path)

        if not capture.isOpened():
            return [], "Unable to open uploaded video."

        frame_count = 0

        while len(frames) < MAX_VIDEO_FRAMES:
            success, frame = capture.read()

            if not success:
                break

            if frame_count % FRAME_SAMPLE_INTERVAL == 0:
                frame = cv2.resize(frame, (640, 480))
                frames.append(frame)

            frame_count += 1

        capture.release()

        if not frames:
            return [], "No frames found in the video."

        return frames, None

    except Exception as error:
        return [], str(error)

    finally:
        if temporary_path:
            Path(temporary_path).unlink(missing_ok=True)


# ============================================================
# 13. STATIC DATASET MATCHING, MAJORITY VOTE & LIVE COLLECTOR
# ============================================================

# ============================================================
# 13. STATIC DATASET MATCHING, MAJORITY VOTE & LIVE COLLECTOR
# ============================================================

def match_frame_to_static_dataset(frame, hands_detector=None):
    """Matches a single BGR frame against static_dataset_index (or static_model)."""
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    if hands_detector is not None:
        result = hands_detector.process(rgb_frame)
        if not result.multi_hand_landmarks:
            return None, 0.0
        feats = extract_features_from_result(result)
    else:
        feats = extract_static_features(frame)

    if feats is None or len(feats) != FEATURE_COUNT:
        return None, 0.0

    if static_dataset_index:
        norm = np.linalg.norm(feats)
        query = feats / norm if norm > 0 else feats

        best_label = None
        best_score = -1.0

        for ds_label, ds_vec in static_dataset_index:
            score = float(np.dot(query, ds_vec))
            if score > best_score:
                best_score = score
                best_label = ds_label

        if best_label is not None and best_score >= CONFIDENCE_THRESHOLD:
            return best_label, max(0.0, min(1.0, best_score))

    probs = static_model.predict_proba(feats.reshape(1, FEATURE_COUNT))[0]
    best_idx = int(np.argmax(probs))
    label = decode_label(static_model.classes_[best_idx], static_labels)
    conf = float(probs[best_idx])

    if conf >= CONFIDENCE_THRESHOLD:
        return label, conf

    return None, conf


def majority_vote_letter(lstm_letter, lstm_conf, frame_matches):
    """Combines LSTM sequence prediction and static dataset frame matches via majority vote."""
    votes = []
    conf_by_letter = {}

    if lstm_letter and lstm_letter != "?":
        votes.extend([lstm_letter, lstm_letter])
        conf_by_letter[lstm_letter] = max(
            conf_by_letter.get(lstm_letter, 0.0),
            lstm_conf,
        )

    if frame_matches is not None and not isinstance(frame_matches, np.ndarray):
        for m_letter, m_conf in frame_matches:
            if m_letter:
                votes.append(m_letter)
                conf_by_letter[m_letter] = max(
                    conf_by_letter.get(m_letter, 0.0),
                    m_conf,
                )

    if not votes:
        return "?", 0.0

    counts = Counter(votes)
    winner, win_votes = counts.most_common(1)[0]
    vote_ratio = win_votes / len(votes)
    combined_conf = min(
        1.0,
        0.5 * conf_by_letter.get(winner, lstm_conf) + 0.5 * vote_ratio,
    )

    return winner, combined_conf


class FrameCollector(VideoProcessorBase):
    def __init__(self):
        self.letter_buffer = deque(maxlen=SEQUENCE_LENGTH)
        self.letter_frame_samples = deque(maxlen=SEQUENCE_LENGTH)
        self.saved_letters = []
        self.frame_count = 0
        self.detected_frames = 0

        self.is_recording = False
        self.is_stopped = False
        self.quit_requested = False

        self.lock = threading.Lock()
        self.last_error = None

        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self.current_letter = ""
        self.confidence = 0.0

    def start_recording(self):
        with self.lock:
            self.is_recording = True
            self.is_stopped = False

    def next_letter(self):
        with self.lock:
            if len(self.letter_buffer) >= 15:
                self._predict_buffer_locked()
            self.letter_buffer.clear()
            self.letter_frame_samples.clear()

    def save_and_stop(self):
        with self.lock:
            if len(self.letter_buffer) >= 15:
                self._predict_buffer_locked()
            self.letter_buffer.clear()
            self.letter_frame_samples.clear()
            self.is_recording = False
            self.is_stopped = True

    def quit_session(self):
        with self.lock:
            if len(self.letter_buffer) >= 15:
                self._predict_buffer_locked()
            self.letter_buffer.clear()
            self.letter_frame_samples.clear()
            self.is_recording = False
            self.is_stopped = True
            self.quit_requested = True

    def reset_session(self):
        with self.lock:
            self.letter_buffer.clear()
            self.letter_frame_samples.clear()
            self.saved_letters.clear()
            self.current_letter = ""
            self.confidence = 0.0
            self.is_recording = False
            self.is_stopped = False
            self.quit_requested = False
        gc.collect()

    def _predict_buffer_locked(self):
        if len(self.letter_buffer) < 15:
            return

        buf = list(self.letter_buffer)[:SEQUENCE_LENGTH]
        if len(buf) < SEQUENCE_LENGTH:
            buf.extend([buf[-1]] * (SEQUENCE_LENGTH - len(buf)))

        seq = np.asarray(buf, dtype=np.float32)
        if seq.shape != (SEQUENCE_LENGTH, FEATURE_COUNT):
            return

        probs = dynamic_model(
            seq.reshape(1, SEQUENCE_LENGTH, FEATURE_COUNT),
            training=False,
        ).numpy()[0]
        best_idx = int(np.argmax(probs))
        lstm_letter = decode_label(best_idx, dynamic_labels)
        lstm_conf = float(probs[best_idx])

        frame_matches = []
        samples_list = list(self.letter_frame_samples)
        for sample_img in samples_list[::5]:
            m_letter, m_conf = match_frame_to_static_dataset(sample_img)
            if m_letter:
                frame_matches.append((m_letter, m_conf))

        letter, conf = majority_vote_letter(
            lstm_letter,
            lstm_conf,
            frame_matches,
        )

        self.current_letter = letter
        self.confidence = conf

        if letter != "?" and conf >= CONFIDENCE_THRESHOLD:
            self.saved_letters.append((letter, conf))

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        image = cv2.flip(image, 1)

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb)
        draw_hand_landmarks(image, result)
        features = extract_lstm_features_from_result(result)

        with self.lock:
            self.frame_count += 1
            if result.multi_hand_landmarks:
                self.detected_frames += 1

            if self.is_recording and not self.is_stopped:
                self.letter_buffer.append(features)
                self.letter_frame_samples.append(image.copy())
                if len(self.letter_buffer) == SEQUENCE_LENGTH:
                    self._predict_buffer_locked()
                    self.letter_buffer.clear()
                    self.letter_frame_samples.clear()

            buf_len = len(self.letter_buffer)
            word = "".join(item[0] for item in self.saved_letters)
            state_lbl = (
                "REC [R]" if self.is_recording
                else ("STOPPED [S]" if self.is_stopped else "IDLE [R]")
            )
            cur_let = self.current_letter or "-"
            cur_conf = self.confidence

        cv2.putText(
            image,
            f"{state_lbl} | Frames: {buf_len}/{SEQUENCE_LENGTH} | Letter: {cur_let} ({cur_conf:.0%})",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            image,
            f"Word: {word} | R=Rec  N=Next  S=Save  Q=Quit",
            (15, 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2,
        )

        return av.VideoFrame.from_ndarray(image, format="bgr24")

    def get_snapshot(self):
        with self.lock:
            return {
                "received": self.frame_count,
                "detected": self.detected_frames,
                "buffer_count": len(self.letter_buffer),
                "current_letter": self.current_letter,
                "confidence": self.confidence,
                "saved_letters": list(self.saved_letters),
                "is_recording": self.is_recording,
                "is_stopped": self.is_stopped,
                "quit_requested": self.quit_requested,
            }


# ============================================================
# 14. SESSION STATE
# ============================================================

if "dynamic_word" not in st.session_state:
    st.session_state.dynamic_word = ""

if "dynamic_confidences" not in st.session_state:
    st.session_state.dynamic_confidences = []

if "dynamic_input" not in st.session_state:
    st.session_state.dynamic_input = ""

if "sync_dynamic_input" not in st.session_state:
    st.session_state.sync_dynamic_input = False

if "corrected_dynamic_text" not in st.session_state:
    st.session_state.corrected_dynamic_text = ""

if "pending_webcam_results" not in st.session_state:
    st.session_state.pending_webcam_results = []

if "clear_dynamic_flag" not in st.session_state:
    st.session_state.clear_dynamic_flag = False

if "static_prediction" not in st.session_state:
    st.session_state.static_prediction = None


# ============================================================
# 15. STATIC RECOGNITION INTERFACE
# ============================================================

def static_recognition_section():
    st.header("1. Static ISL Alphabet Recognition")

    st.write(
        "Upload an image containing an ISL alphabet sign. "
        "The RF + KNN ensemble model predicts the letter."
    )

    uploaded_image = st.file_uploader(
        "Upload ISL Image",
        type=["jpg", "jpeg", "png"],
        key="static_image_upload",
    )

    if uploaded_image is not None:
        image_bytes = np.frombuffer(
            uploaded_image.getvalue(),
            dtype=np.uint8,
        )

        image = cv2.imdecode(
            image_bytes,
            cv2.IMREAD_COLOR,
        )

        if image is None:
            st.error("Unable to read the uploaded image.")
            return

        st.image(
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
            caption="Uploaded ISL Image",
            use_column_width=True,
        )

        if st.button(
            "Recognize Static Letter",
            key="recognize_static",
        ):
            with st.spinner("Recognizing static ISL alphabet..."):
                label, confidence, error = predict_static_image(image)

            if error:
                st.warning(error)
            else:
                st.session_state.static_prediction = (label, confidence)

    if st.session_state.static_prediction:
        label, confidence = st.session_state.static_prediction
        st.success("Static recognition completed.")
        st.subheader("Predicted Letter")
        st.title(label)
        st.write(f"Confidence: {confidence:.2%}")


# ============================================================
# 16. DYNAMIC RECOGNITION RESULT DISPLAY
# ============================================================

def display_dynamic_result(results, run_gemini: bool = False):
    if not results:
        return

    letters = [item[0] for item in results]
    confidences = [item[1] for item in results]
    candidate_word = "".join(letters)

    st.session_state.dynamic_word = candidate_word
    st.session_state.dynamic_confidences = confidences
    st.session_state.sync_dynamic_input = True

    if run_gemini and candidate_word:
        try:
            corrected = correct_grammar(candidate_word)
            st.session_state.corrected_dynamic_text = (
                corrected.strip()
                if corrected and corrected.strip()
                else candidate_word
            )
        except Exception as error:
            st.session_state.corrected_dynamic_text = candidate_word
            st.warning(f"Gemini correction fallback used: {error}")


# ============================================================
# 17. DYNAMIC VIDEO UPLOAD
# ============================================================

def dynamic_video_upload_section():
    st.subheader("Upload ISL Video")

    uploaded_video = st.file_uploader(
        "Upload Dynamic ISL Video",
        type=["mp4", "avi", "mov", "mkv"],
        key="dynamic_video_upload",
    )

    if uploaded_video is None:
        return

    st.video(uploaded_video)

    if st.button(
        "Recognize Dynamic Video",
        key="recognize_dynamic_video",
    ):
        suffix = Path(uploaded_video.name).suffix or ".mp4"

        with st.spinner("Extracting video frames and running LSTM..."):
            frames, error = read_video_frames(
                uploaded_video.getvalue(),
                suffix,
            )

            if error:
                st.error(error)
            else:
                results, error = recognize_dynamic_video(frames)

                if error:
                    st.warning(error)
                else:
                    display_dynamic_result(results)
                    st.success("Dynamic LSTM recognition completed.")


# ============================================================
# 18. DYNAMIC LIVE WEBCAM (R / N / S / Q)
# ============================================================

def dynamic_webcam_section():
    st.subheader("Live Dynamic ISL Recognition (30 Frames Per Letter)")
    st.info(
        "**R**: Start Recording | **N**: Next Letter | "
        "**S**: Save & Stop | **Q**: Quit, Show Output & Run Gemini"
    )

    context = webrtc_streamer(
        key="isl_dynamic_webcam",
        video_processor_factory=FrameCollector,
        rtc_configuration={
            "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
        },
        media_stream_constraints={
            "video": {
                "width": {"ideal": 640},
                "height": {"ideal": 480},
                "frameRate": {"ideal": 20, "max": 30},
            },
            "audio": False,
        },
    )

    if context.video_processor is None:
        if st.session_state.pending_webcam_results and not st.session_state.dynamic_word:
            display_dynamic_result(
                st.session_state.pending_webcam_results,
                run_gemini=True,
            )
            st.session_state.pending_webcam_results = []
        st.warning("Webcam stopped or waiting for connection.")
        return

    processor = context.video_processor
    snap = processor.get_snapshot()

    if snap["saved_letters"]:
        st.session_state.pending_webcam_results = snap["saved_letters"]

    b1, b2, b3, b4 = st.columns(4)
    if b1.button("R — Record", key="action_r"):
        processor.start_recording()
    if b2.button("N — Next Letter", key="action_n"):
        processor.next_letter()
    if b3.button("S — Save & Stop", key="action_s"):
        processor.save_and_stop()
    if b4.button("Q — Quit & Gemini", key="action_q"):
        processor.quit_session()
        latest_snap = processor.get_snapshot()
        final_letters = (
            latest_snap["saved_letters"]
            or st.session_state.pending_webcam_results
        )
        processor.reset_session()
        if final_letters:
            with st.spinner("Running Gemini correction on predicted word..."):
                display_dynamic_result(final_letters, run_gemini=True)
            st.session_state.pending_webcam_results = []
        else:
            st.warning("No letters captured yet. Press R to record first.")

    status_label = (
        "RECORDING (R)" if snap["is_recording"]
        else ("STOPPED (S)" if snap["is_stopped"] else "IDLE — Click R")
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Status", status_label)
    c2.metric("Predicted Letter", snap["current_letter"] or "-")
    c3.metric("Captured Letters", len(snap["saved_letters"]))

    if snap["saved_letters"]:
        st.write(
            "Predicted Letter / Word: **"
            + "".join(item[0] for item in snap["saved_letters"])
            + "**"
        )


# ============================================================
# 19. OUTPUT TEXT DISPLAY & SPEECH
# ============================================================

def dynamic_language_section():
    st.divider()
    st.header("Output Text & Voice")

    if st.session_state.sync_dynamic_input:
        st.session_state.dynamic_input = st.session_state.dynamic_word
        st.session_state.sync_dynamic_input = False

    st.text_area(
        "Predicted Letter / Word",
        key="dynamic_input",
        height=80,
    )

    final_output = (
        st.session_state.corrected_dynamic_text.strip()
        or st.session_state.dynamic_word.strip()
    )

    if final_output:
        st.subheader("Final Output Text")
        st.success(final_output)

        if st.button("🔊 Speak Output", key="speak_dynamic_text"):
            try:
                with st.spinner("Speaking output..."):
                    speak_text(final_output)
            except Exception as error:
                st.error(f"TTS error: {error}")


# ============================================================
# 20. DYNAMIC RECOGNITION INTERFACE
# ============================================================

def dynamic_recognition_section():
    st.header("2. Dynamic ISL Alphabet Recognition")

    if st.session_state.clear_dynamic_flag:
        st.session_state.dynamic_word = ""
        st.session_state.dynamic_confidences = []
        st.session_state.corrected_dynamic_text = ""
        st.session_state.pending_webcam_results = []
        st.session_state.sync_dynamic_input = True
        st.session_state.clear_dynamic_flag = False
        gc.collect()

    input_method = st.radio(
        "Select Dynamic Input Method",
        ["Upload Video", "Live Webcam"],
        horizontal=True,
        key="dynamic_input_method",
    )

    if input_method == "Upload Video":
        dynamic_video_upload_section()
    else:
        dynamic_webcam_section()

    if st.session_state.dynamic_word:
        st.divider()
        st.header("LSTM Recognition Results")
        st.subheader("Predicted Candidate Word")
        st.title(st.session_state.dynamic_word)
        st.write(
            "Predicted letters:",
            " → ".join(st.session_state.dynamic_word),
        )

        dynamic_language_section()

        if st.button("Clear Dynamic Result", key="clear_dynamic_result"):
            st.session_state.clear_dynamic_flag = True


# ============================================================
# 21. MAIN APPLICATION
# ============================================================

mode = st.radio(
    "Choose Recognition Mode",
    [
        "Static Recognition",
        "Dynamic Recognition",
    ],
    horizontal=True,
)

st.divider()

if mode == "Static Recognition":
    static_recognition_section()
else:
    dynamic_recognition_section()


# ============================================================
# 22. FOOTER
# ============================================================

st.divider()

st.caption(
    "Real-Time AI Indian Sign Language Recognition System | "
    "Static RF + KNN | Dynamic LSTM | Gemini | Offline TTS"
)