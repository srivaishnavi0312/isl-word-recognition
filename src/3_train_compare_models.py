
import numpy as np
import joblib
import time

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "datasets" / "processed_npy"
MODEL_DIR = ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("Loading training and testing data...")

X_train = np.load(DATA_DIR / "X_train.npy")
X_test = np.load(DATA_DIR / "X_test.npy")
y_train = np.load(DATA_DIR / "y_train.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Three supervised classifiers
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    ),

    "SVM": make_pipeline(
        StandardScaler(),
        LinearSVC(
            C=1.0,
            class_weight="balanced",
            max_iter=5000,
            random_state=42
        )
    ),

    "KNN": make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(
            n_neighbors=5,
            weights="distance",
            n_jobs=-1
        )
    )
}

results = {}

for name, model in models.items():

    print("\n" + "=" * 50)
    print("Training:", name)

    start_time = time.time()

    model.fit(X_train, y_train)

    training_time = time.time() - start_time

    print("Testing:", name)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions) * 100

    results[name] = {
        "accuracy": accuracy,
        "training_time": training_time
    }

    # Save the trained model
    filename = name.lower().replace(" ", "_") + ".joblib"
    save_path = MODEL_DIR / filename

    joblib.dump(model, save_path)

    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Training time: {training_time:.2f} seconds")
    print("Saved:", save_path)

# Display final comparison
print("\n" + "=" * 50)
print("FINAL MODEL COMPARISON")
print("=" * 50)

for name, result in results.items():
    print(
        f"{name}: "
        f"{result['accuracy']:.2f}% accuracy | "
        f"{result['training_time']:.2f} seconds"
    )

best_model = max(
    results,
    key=lambda name: results[name]["accuracy"]
)

print("\nBest model:", best_model)
print(
    "Best test accuracy:",
    f"{results[best_model]['accuracy']:.2f}%"
)

print("\nAll three models trained and saved successfully!")
