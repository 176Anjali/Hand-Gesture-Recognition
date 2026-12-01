from __future__ import annotations

import pandas as pd
import streamlit as st

from src.data_manager import load_dataset
from src.model_trainer import (
    load_metadata,
    save_model_artifacts,
    session_coverage,
    train_random_forest,
)
from src.ui import page_heading


page_heading(
    "Model Training",
    "Train the Random Forest with the shared 63-value preprocessing pipeline.",
)

try:
    dataset = load_dataset()
except (OSError, ValueError) as error:
    st.error(f"Dataset could not be loaded: {error}")
    st.stop()

if dataset.empty:
    st.info("Add dataset samples before training.")
    st.stop()

counts = dataset["label"].value_counts()
st.write(f"**Dataset:** {len(dataset):,} samples across {len(counts)} classes.")
st.dataframe(
    counts.rename_axis("Gesture").rename("Samples").reset_index(),
    use_container_width=True,
    hide_index=True,
)

st.subheader("Capture session coverage")
recorded_sessions = session_coverage(dataset)
coverage = pd.DataFrame({
    "Gesture": counts.index,
    "Samples": counts.to_numpy(),
})
coverage["Recorded sessions"] = (
    coverage["Gesture"].map(recorded_sessions).fillna(0).astype(int)
)
coverage["Evaluation ready"] = coverage["Recorded sessions"].ge(2).map(
    {True: "Yes", False: "Collect more"}
)
st.dataframe(coverage, use_container_width=True, hide_index=True)
if (coverage["Recorded sessions"] < 2).any():
    st.caption(
        "For session-held-out metrics, collect every gesture in at least two distinct "
        "webcam sessions. Legacy samples without session IDs do not count."
    )

with st.form("training_settings"):
    algorithm = st.selectbox("Algorithm", ["Random Forest"])
    n_estimators = st.slider("Number of estimators", 10, 1000, 150, step=10)
    test_size = st.slider("Test split", 0.1, 0.5, 0.2, step=0.05)
    evaluation_mode = st.radio(
        "Evaluation",
        [
            "Session-held-out evaluation (recommended)",
            "Fit all rows without evaluation",
        ],
        help=(
            "The coverage table above shows which gestures have enough recorded "
            "sessions. The full-data option reports no test metrics; it avoids "
            "presenting a leakage-prone random row split."
        ),
    )
    train_clicked = st.form_submit_button("Train and save model", type="primary")

if train_clicked:
    try:
        with st.spinner("Training and evaluating the Random Forest..."):
            result = train_random_forest(
                dataset,
                n_estimators=n_estimators,
                test_size=test_size,
                fit_without_evaluation=(
                    evaluation_mode == "Fit all rows without evaluation"
                ),
            )
            save_model_artifacts(result["model"], result["metadata"])
    except (OSError, ValueError, RuntimeError) as error:
        st.error(f"Training did not complete: {error}")
    else:
        st.session_state["_last_training_metadata"] = result["metadata"]
        st.success("Model and metadata saved successfully.")
        st.rerun()

try:
    metadata = st.session_state.get("_last_training_metadata") or load_metadata()
except (OSError, ValueError) as error:
    st.error(f"Could not read saved model metadata: {error}")
    st.stop()

if metadata:
    evaluation = metadata.get("evaluation")
    if not evaluation:
        st.info(
            "The model was fit using all dataset rows. No test metrics are available "
            "because session metadata is insufficient for a leakage-safe evaluation."
        )
    else:
        st.subheader("Held-out evaluation")
        metrics = st.columns(4)
        metrics[0].metric("Accuracy", f"{evaluation['accuracy']:.1%}")
        metrics[1].metric("Macro precision", f"{evaluation['macro_precision']:.1%}")
        metrics[2].metric("Macro recall", f"{evaluation['macro_recall']:.1%}")
        metrics[3].metric("Macro F1", f"{evaluation['macro_f1']:.1%}")
        st.caption(
            f"Session-held-out split · {evaluation['train_samples']} train rows · "
            f"{evaluation['test_samples']} test rows."
        )

        report = evaluation["classification_report"]
        class_rows = [
            {"Gesture": label, **values}
            for label, values in report.items()
            if label in evaluation["class_names"]
        ]
        st.subheader("Per-class report")
        st.dataframe(
            pd.DataFrame(class_rows).set_index("Gesture").round(3),
            use_container_width=True,
        )

        st.subheader("Confusion matrix")
        matrix = pd.DataFrame(
            evaluation["confusion_matrix"],
            index=evaluation["class_names"],
            columns=evaluation["class_names"],
        )
        st.dataframe(matrix.style.background_gradient(cmap="Purples"), use_container_width=True)
