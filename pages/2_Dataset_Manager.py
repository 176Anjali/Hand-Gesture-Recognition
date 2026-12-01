from __future__ import annotations

import pandas as pd
import streamlit as st

from src.data_manager import (
    DATASET_PATH,
    add_samples,
    class_distribution,
    empty_dataset,
    load_dataset,
    merge_datasets,
    save_dataset,
    validate_dataset_frame,
)
from src.hand_detection import HandCamera
from src.ui import distribution_chart, page_heading


page_heading(
    "Dataset Management",
    "Import validated landmark data or collect labeled samples from your webcam.",
)

upload_tab, webcam_tab = st.tabs(["Upload dataset", "Webcam collection"])

with upload_tab:
    uploaded_file = st.file_uploader("Choose a landmark CSV", type=["csv"], key="dataset_upload")
    if uploaded_file is not None:
        try:
            uploaded_frame = pd.read_csv(uploaded_file)
            validation = validate_dataset_frame(uploaded_frame)
        except (
            OSError,
            UnicodeDecodeError,
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            ValueError,
        ) as error:
            st.error(f"Could not read this CSV: {error}")
            validation = None

        if validation is not None:
            if validation.issues:
                for issue in validation.issues:
                    st.error(issue)
            else:
                st.success(
                    f"{len(validation.data):,} valid sample(s), "
                    f"{validation.data['label'].nunique():,} gesture class(es)."
                )
                if validation.invalid_rows:
                    st.warning(
                        f"{len(validation.invalid_rows)} invalid row(s) will be excluded. "
                        + "; ".join(validation.invalid_rows[:8])
                    )
                    accept_valid_only = st.checkbox(
                        "Continue using valid rows only; invalid rows will not be imported.",
                        key="accept_valid_rows",
                    )
                else:
                    accept_valid_only = True

                st.dataframe(validation.data.head(12), use_container_width=True, hide_index=True)
                st.subheader("Uploaded class distribution")
                distribution_chart(class_distribution(validation.data), height=220)
                mode = st.radio(
                    "How should this file be applied?",
                    ["Merge with existing data", "Replace existing data"],
                    horizontal=True,
                    key="upload_mode",
                )
                replace_confirmation = ""
                if mode == "Replace existing data":
                    st.warning("Replacing will remove the current dataset rows from the active CSV.")
                    replace_confirmation = st.text_input(
                        'Type "REPLACE" to confirm replacing the current dataset.',
                        key="replace_confirmation",
                    )

                if mode == "Replace existing data":
                    existing = empty_dataset()
                else:
                    try:
                        existing = load_dataset()
                    except (OSError, ValueError) as error:
                        st.error(f"Current dataset could not be loaded: {error}")
                        existing = None
                if existing is not None and not validation.data.empty:
                    if mode == "Merge with existing data":
                        output = merge_datasets(existing, validation.data)
                    else:
                        output = validation.data
                    st.download_button(
                        "Download resulting dataset",
                        output.to_csv(index=False).encode("utf-8"),
                        file_name="gestures_combined.csv",
                        mime="text/csv",
                        key="download_uploaded_dataset",
                    )
                    can_import = (
                        (accept_valid_only or not validation.invalid_rows)
                        and (mode != "Replace existing data" or replace_confirmation == "REPLACE")
                    )
                    if st.button(
                        "Import and save",
                        type="primary",
                        disabled=not can_import,
                        key="import_dataset",
                    ):
                        try:
                            save_dataset(output)
                        except (OSError, ValueError) as error:
                            st.error(f"Dataset was not saved: {error}")
                        else:
                            st.success(
                                f"Saved {len(output):,} sample(s) to {DATASET_PATH.name}."
                            )
                elif validation.data.empty:
                    st.info("There are no valid rows to import.")
    else:
        st.info(
            "CSV format: `label`, `f0` through `f62`, and optional `session_id`. "
            "Raw images are not landmark CSVs; extract the 21 MediaPipe landmarks first."
        )

with webcam_tab:
    try:
        data = load_dataset()
    except (OSError, ValueError) as error:
        st.error(f"Current dataset could not be loaded: {error}")
        data = pd.DataFrame()
    existing_labels = sorted(data["label"].unique()) if not data.empty else []
    label_options = [*existing_labels, "＋ Add a new gesture"]
    selected_label = st.selectbox("Gesture label", label_options, key="collection_label_choice")
    if selected_label == "＋ Add a new gesture":
        label = st.text_input("New gesture name", key="new_gesture_label").strip()
    else:
        label = selected_label

    target_samples = st.number_input(
        "Collection progress target (samples for this gesture)",
        min_value=1,
        max_value=1000,
        value=25,
        step=1,
    )
    collected = int((data["label"] == label).sum()) if label and not data.empty else 0
    st.progress(min(collected / target_samples, 1.0) if target_samples else 0.0)
    st.caption(f"{collected} existing sample(s) for {label or 'the selected gesture'}.")
    distribution_chart(class_distribution(data), height=200)

    if st.session_state.get("_camera_mode") == "collection":
        st.info("Camera active. Place one hand in frame, then capture one sample per click.")
    elif st.button("Start webcam collection", type="primary", key="start_collection"):
        try:
            st.session_state["_hand_camera"] = HandCamera()
            st.session_state["_camera_mode"] = "collection"
            st.session_state["_collection_session_id"] = (
                st.session_state["_hand_camera"].session_id
            )
            st.rerun()
        except (RuntimeError, OSError) as error:
            st.error(f"Could not start webcam collection: {error}")

    @st.fragment(
        run_every=0.15
        if st.session_state.get("_camera_mode") == "collection"
        else None
    )
    def collection_feed():
        camera = st.session_state.get("_hand_camera")
        if camera is None or st.session_state.get("_camera_mode") != "collection":
            st.caption("Start the webcam to see a live preview.")
            return

        success, frame, features = camera.read()
        if not success:
            camera.close()
            st.session_state.pop("_hand_camera", None)
            st.session_state.pop("_camera_mode", None)
            st.error("Camera frame could not be read; the camera has been released.")
            return

        st.image(frame, channels="BGR", use_container_width=True)
        st.caption("Hand detected" if features is not None else "No hand detected")
        capture_col, stop_col = st.columns(2)
        with capture_col:
            capture_clicked = st.button(
                "Capture sample",
                type="primary",
                disabled=features is None or not label,
                key="capture_dataset_sample",
            )
        with stop_col:
            stop_clicked = st.button("Stop webcam", key="stop_collection")

        if capture_clicked:
            try:
                added = add_samples(
                    label,
                    [features],
                    st.session_state["_collection_session_id"],
                )
            except (OSError, ValueError, KeyError) as error:
                st.error(f"Sample was not saved: {error}")
            else:
                st.success(f"Saved sample {added} for {label}.")
                st.rerun(scope="app")
        if stop_clicked:
            camera.close()
            st.session_state.pop("_hand_camera", None)
            st.session_state.pop("_camera_mode", None)
            st.rerun(scope="app")

    collection_feed()
