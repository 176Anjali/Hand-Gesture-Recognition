from __future__ import annotations

from datetime import datetime

import streamlit as st

from src.data_manager import DATASET_PATH, class_distribution, load_dataset
from src.model_trainer import (
    METADATA_PATH,
    MODEL_PATH,
    last_training_summary,
    load_metadata,
    load_model,
)
from src.ui import distribution_chart, metric_row, page_heading


page_heading(
    "Overview",
    "A clear view of your gesture data, model readiness, and recent work.",
)
st.markdown(
    '<div class="hero-kicker">LOCAL MACHINE LEARNING WORKSPACE</div>'
    '<div class="hero-title">HAND GESTURE AI</div>'
    '<div class="hero-subtitle">Real-Time Hand Gesture Recognition and Classification System</div>',
    unsafe_allow_html=True,
)
st.write("")

try:
    dataset = load_dataset()
    metadata = load_metadata()
except (OSError, ValueError) as error:
    st.error(f"Could not load project data: {error}")
    st.stop()

model_available = MODEL_PATH.is_file()
if model_available:
    try:
        load_model()
        model_status = "Ready"
    except (OSError, ValueError, ImportError) as error:
        model_status = "Needs attention"
        st.warning(f"The model file exists but could not be loaded: {error}")
else:
    model_status = "Not trained"

distribution = class_distribution(dataset)
accuracy_text = last_training_summary(metadata)
metric_row([
    ("Dataset samples", f"{len(dataset):,}", None),
    ("Gesture classes", f"{len(distribution):,}", None),
    ("Model status", model_status, None),
    ("Last test accuracy", accuracy_text, "Only shown when a session-held-out evaluation was saved."),
])

left, right = st.columns([1.2, 1])
with left:
    st.subheader("Dataset distribution")
    distribution_chart(distribution)
with right:
    st.subheader("Gesture class summary")
    if distribution.empty:
        st.info("Upload a landmark CSV or collect webcam samples to get started.")
    else:
        summary = distribution.rename_axis("Gesture").rename("Samples").reset_index()
        summary["Share"] = (summary["Samples"] / len(dataset) * 100).round(1).map(
            lambda value: f"{value:.1f}%"
        )
        st.dataframe(summary, use_container_width=True, hide_index=True)

st.subheader("Recent activity")
activity = []
if dataset.empty:
    activity.append("No dataset samples have been recorded.")
else:
    updated = datetime.fromtimestamp(DATASET_PATH.stat().st_mtime)
    activity.append(f"Dataset contains {len(dataset):,} samples; last file update {updated:%b %d, %Y %H:%M}.")
if model_available:
    if metadata and metadata.get("trained_at"):
        activity.append(f"Model trained {metadata['trained_at']}.")
    else:
        model_time = datetime.fromtimestamp(MODEL_PATH.stat().st_mtime)
        activity.append(f"Existing model artifact found; last file update {model_time:%b %d, %Y %H:%M}.")
else:
    activity.append("No trained model artifact found yet.")
for entry in activity:
    st.markdown(f"- {entry}")

st.subheader("Quick navigation")
links = st.columns(5)
quick_links = [
    ("Collect or upload", "pages/2_Dataset_Manager.py"),
    ("Explore data", "pages/3_Dataset_Explorer.py"),
    ("Train model", "pages/4_Model_Training.py"),
    ("Predict live", "pages/5_Live_Prediction.py"),
    ("Model details", "pages/6_Model_Information.py"),
]
for column, (label, page_path) in zip(links, quick_links):
    with column:
        st.page_link(page_path, label=label, icon=":material/arrow_forward:")
