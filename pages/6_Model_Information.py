from __future__ import annotations

from datetime import datetime

import streamlit as st

from src.data_manager import load_dataset
from src.model_trainer import (
    METADATA_PATH,
    MODEL_PATH,
    load_metadata,
    load_model,
)
from src.ui import page_heading


page_heading(
    "Model Information",
    "Inspect the saved classifier, its training record, and evaluation evidence.",
)

try:
    dataset = load_dataset()
    metadata = load_metadata()
except (OSError, ValueError) as error:
    st.error(f"Could not read project information: {error}")
    st.stop()

model_exists = MODEL_PATH.is_file()
model = None
if model_exists:
    try:
        model = load_model()
        model_status = "Available and loadable"
    except (OSError, ValueError, ImportError) as error:
        model_status = "File exists but could not be loaded"
        st.error(f"Model load error: {error}")
else:
    model_status = "Not trained"

class_names = (
    metadata.get("class_names")
    if metadata
    else list(getattr(model, "classes_", [])) if model is not None else []
)
algorithm = (
    metadata.get("algorithm", "RandomForestClassifier")
    if metadata
    else type(model).__name__ if model is not None else "Not available"
)
training_size = metadata.get("training_samples") if metadata else "Not recorded"
trained_at = metadata.get("trained_at") if metadata else None
evaluation = metadata.get("evaluation") if metadata else None

info_columns = st.columns(3)
info_columns[0].metric("Model status", model_status)
info_columns[1].metric("Algorithm", algorithm)
info_columns[2].metric("Trained classes", len(class_names))
info_columns = st.columns(3)
info_columns[0].metric("Training samples", training_size)
info_columns[1].metric("Current dataset samples", len(dataset))
info_columns[2].metric(
    "Feature inputs",
    metadata.get("feature_count", 63) if metadata else 63,
)

st.subheader("Artifact files")
if model_exists:
    model_updated = datetime.fromtimestamp(MODEL_PATH.stat().st_mtime)
    st.write(f"Model: `{MODEL_PATH}`")
    st.caption(f"Last file update: {model_updated:%Y-%m-%d %H:%M:%S}")
else:
    st.info(f"No model file found at `{MODEL_PATH}`.")
if METADATA_PATH.is_file():
    st.write(f"Metadata: `{METADATA_PATH}`")
else:
    st.caption("No metadata file exists for the current model (legacy artifact).")

st.subheader("Training record")
if trained_at:
    st.write(f"Training time: {trained_at}")
else:
    st.write("Training time: Not recorded")
if class_names:
    st.write("**Classes:** " + ", ".join(str(name) for name in class_names))
if evaluation:
    st.write(
        f"**Session-held-out accuracy:** {evaluation['accuracy']:.1%} · "
        f"**Macro F1:** {evaluation['macro_f1']:.1%} · "
        f"**Test rows:** {evaluation['test_samples']}"
    )
else:
    st.info("No held-out evaluation metrics are recorded for this model.")

if len(dataset) > 0 and st.button("Go to model training", type="primary"):
    st.switch_page("pages/4_Model_Training.py")
