
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "datasets" / "processed_npy"
MODEL_DIR = ROOT / "models"

print("Loading dataset...")

X_train = np.load(DATA_DIR / "X_train.npy")
X_test = np.load(DATA_DIR / "X_test.npy")
y_train = np.load(DATA_DIR / "y_train.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

# Load the two trained classifiers
random_forest = joblib.load(
    MODEL_DIR / "random_forest.joblib"
)

knn = joblib.load(
    MODEL_DIR / "knn.joblib"
)

# Create soft voting ensemble
ensemble = VotingClassifier(
    estimators=[
        ("random_forest", random_forest),
        ("knn", knn)
    ],
    voting="soft",
    weights=[1, 1],
    n_jobs=1
)

print("Training Random Forest + KNN ensemble...")

ensemble.fit(X_train, y_train)

print("Testing ensemble...")

predictions = ensemble.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
) * 100

print("\nEnsemble test accuracy:", f"{accuracy:.2f}%")

# Save final ensemble
save_path = MODEL_DIR / "isl_ensemble.joblib"

joblib.dump(ensemble, save_path)

print("\nEnsemble model saved successfully!")
print("Saved at:", save_path)
