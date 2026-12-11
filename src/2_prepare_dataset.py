
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "datasets" / "processed_npy"

print("Loading extracted landmarks...")

X = np.load(DATA_DIR / "X_static.npy")
y = np.load(DATA_DIR / "y_static.npy")

print("Original feature shape:", X.shape)
print("Original label shape:", y.shape)

# Split while preserving the proportion of each alphabet
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Save the prepared datasets
np.save(DATA_DIR / "X_train.npy", X_train)
np.save(DATA_DIR / "X_test.npy", X_test)
np.save(DATA_DIR / "y_train.npy", y_train)
np.save(DATA_DIR / "y_test.npy", y_test)

print("\nDataset preparation completed!")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nAll alphabet classes in training:",
      len(np.unique(y_train)))

print("All alphabet classes in testing:",
      len(np.unique(y_test)))

print("\nFiles saved successfully!")
