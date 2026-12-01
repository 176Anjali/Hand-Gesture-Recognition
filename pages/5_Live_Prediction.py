from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from src.hand_detection import HandCamera
from src.model_trainer import MODEL_PATH, load_model
from src.prediction import predict_features
from src.ui import page_heading


page_heading(
    "Live Prediction",
    "Run the trained classifier against the live MediaPipe landmark stream.",
)

if not MODEL_PATH.is_file():
    st.warning("No trained model is available. Train a model before starting prediction.")
    st.stop()

try:
    model = load_model()
except (OSError, ValueError, ImportError) as error:
    st.error(f"Model could not be loaded: {error}")
    st.stop()

threshold = st.slider(
    "Unknown-gesture confidence threshold",
    min_value=0.25,
    max_value=0.95,
    value=0.50,
    step=0.05,
    help="Predictions below this confidence are displayed as Unknown.",
)
st.session_state["_prediction_threshold"] = threshold

if st.session_state.get("_camera_mode") == "prediction":
    st.info("Camera active. Allow camera access in Windows and your browser.")
elif st.button("Start live prediction", type="primary", key="start_prediction"):
    try:
        st.session_state["_hand_camera"] = HandCamera()
        st.session_state["_camera_mode"] = "prediction"
        st.session_state["_prediction_history"] = []
        st.session_state["_last_prediction_time"] = 0.0
        st.rerun()
    except (RuntimeError, OSError) as error:
        st.error(f"Could not start prediction camera: {error}")


@st.fragment(
    run_every=0.15
    if st.session_state.get("_camera_mode") == "prediction"
    else None
)
def prediction_feed():
    camera = st.session_state.get("_hand_camera")
    if camera is None or st.session_state.get("_camera_mode") != "prediction":
        st.caption("Start live prediction to open the webcam.")
        return

    success, frame, features = camera.read()
    if not success:
        camera.close()
        st.session_state.pop("_hand_camera", None)
        st.session_state.pop("_camera_mode", None)
        st.error("Camera frame could not be read; the camera has been released.")
        return

    image_column, status_column = st.columns([1.4, 1])
    with image_column:
        st.image(frame, channels="BGR", use_container_width=True)
    with status_column:
        if features is None:
            st.metric("Prediction status", "No hand detected")
            st.caption("Show one hand clearly inside the camera frame.")
        else:
            try:
                prediction = predict_features(
                    model,
                    features,
                    st.session_state.get("_prediction_threshold", 0.5),
                )
            except (ValueError, RuntimeError) as error:
                st.error(f"Prediction failed: {error}")
                prediction = None
            if prediction is not None:
                st.metric("Gesture", prediction["label"])
                st.metric("Confidence", f"{prediction['confidence']:.1%}")
                st.caption(
                    "Unknown gesture" if prediction["label"] == "Unknown"
                    else f"Candidate: {prediction['candidate']}"
                )
                now = time.monotonic()
                if now - st.session_state.get("_last_prediction_time", 0.0) >= 0.5:
                    history = st.session_state.setdefault("_prediction_history", [])
                    history.append({
                        "time": time.strftime("%H:%M:%S"),
                        "gesture": prediction["label"],
                        "confidence": prediction["confidence"],
                    })
                    del history[:-20]
                    st.session_state["_last_prediction_time"] = now

    history = st.session_state.get("_prediction_history", [])
    if history:
        st.subheader("Recent prediction confidence")
        st.line_chart(
            pd.DataFrame(
                [{"Confidence": item["confidence"]} for item in history]
            ),
            height=170,
            color="#a78bfa",
        )
        st.dataframe(
            pd.DataFrame(history[::-1]),
            use_container_width=True,
            hide_index=True,
        )

    if st.button("Stop webcam", key="stop_prediction"):
        camera.close()
        st.session_state.pop("_hand_camera", None)
        st.session_state.pop("_camera_mode", None)
        st.rerun(scope="app")


prediction_feed()
