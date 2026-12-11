
import json
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "datasets" / "lstm_sequences"
MODEL_DIR = ROOT / "models" / "lstm"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Load sequences
X = np.load(DATA_DIR / "X_lstm.npy")
y = np.load(DATA_DIR / "y_lstm.npy")

with open(DATA_DIR / "lstm_label_map.json") as f:
    label_map = json.load(f)

print("Input shape:", X.shape)
print("Labels shape:", y.shape)

# Basic validation
if len(X) < 26:
    raise ValueError("Insufficient samples.")

if len(np.unique(y)) < 2:
    raise ValueError("At least two classes are required.")

# Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

num_classes = len(encoder.classes_)

# A stratified split is not suitable when many classes have only one sample.
# This prototype uses the data for a technical training demonstration only.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42
)

y_train_cat = to_categorical(y_train, num_classes)
y_test_cat = to_categorical(y_test, num_classes)

# Small model suitable for the available laptop
model = Sequential([
    Input(shape=(30, 126)),
    LSTM(32, return_sequences=False),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

early_stop = EarlyStopping(
    monitor="loss",
    patience=5,
    restore_best_weights=True
)

print("\nStarting experimental LSTM training...")

model.fit(
    X_train,
    y_train_cat,
    epochs=30,
    batch_size=4,
    callbacks=[early_stop],
    verbose=1
)

loss, accuracy = model.evaluate(
    X_test,
    y_test_cat,
    verbose=0
)

# Save model and label map
model.save(MODEL_DIR / "isl_lstm.keras")

with open(MODEL_DIR / "lstm_label_map.json", "w") as f:
    json.dump(
        {int(i): str(label_map[str(i)]) for i in range(len(label_map))},
        f,
        indent=4
    )

print("\nEXPERIMENTAL TRAINING COMPLETED")
print(f"Test accuracy (not reliable): {accuracy * 100:.2f}%")
print("Model saved:", MODEL_DIR / "isl_lstm.keras")
