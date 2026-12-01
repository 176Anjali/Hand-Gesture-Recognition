
from __future__ import annotations

from src.data_manager import load_dataset
from src.model_trainer import save_model_artifacts, train_random_forest


data = load_dataset()
if data.empty:
    raise SystemExit("Dataset not found or empty. Run collect_data.py first.")

print("Training Random Forest...")
try:
    result = train_random_forest(data, n_estimators=150, test_size=0.2)
except ValueError as error:
    if not str(error).startswith("Leakage-safe evaluation needs"):
        raise SystemExit(str(error)) from error
    print(f"{error}\nTraining full dataset without test metrics.")
    result = train_random_forest(
        data,
        n_estimators=150,
        test_size=0.2,
        fit_without_evaluation=True,
    )

save_model_artifacts(result["model"], result["metadata"])
evaluation = result["metadata"]["evaluation"]
if evaluation:
    print(f"Session-held-out accuracy: {evaluation['accuracy']:.2%}")
    print(f"Macro F1: {evaluation['macro_f1']:.2%}")
else:
    print("No evaluation metrics recorded (session metadata unavailable).")
print("Model and metadata saved successfully.")
