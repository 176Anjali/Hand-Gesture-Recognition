
import pandas as pd
import joblib
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

DATA_PATH = "dataset/gestures.csv"

if not os.path.exists(DATA_PATH):
    raise SystemExit("Dataset not found. Run collect_data.py first.")

data = pd.read_csv(DATA_PATH).dropna()

if data["label"].nunique() < 2:
    raise SystemExit("Collect at least two different gesture classes.")

counts = data["label"].value_counts()

if counts.min() < 2:
    raise SystemExit("Collect at least 2 samples for every gesture.")

X = data.drop("label", axis=1)
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(
    n_estimators=150,
    random_state=42,
    class_weight="balanced"
)

print("Training model...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Training Completed!")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, predictions))

os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/gesture_model.pkl")

print("\nModel saved successfully!")
