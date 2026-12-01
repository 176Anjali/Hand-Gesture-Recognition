from __future__ import annotations

import cv2

from src.hand_detection import HandCamera
from src.model_trainer import MODEL_PATH, load_model
from src.prediction import predict_features


if not MODEL_PATH.is_file():
    raise SystemExit("Model not found. Run train_model.py first.")

model = load_model()
try:
    camera = HandCamera()
except RuntimeError as error:
    raise SystemExit(str(error)) from error

try:
    print("Real-Time Hand Gesture Recognition Started!")
    print("Press Q to exit.")

    while True:
        success, frame, features = camera.read()
        if not success:
            print("Unable to read a webcam frame.")
            break

        gesture_text = "No Hand Detected"
        if features is not None:
            prediction = predict_features(model, features, confidence_threshold=0.5)
            if prediction["label"] == "Unknown":
                gesture_text = "Unknown Gesture"
            else:
                gesture_text = (
                    f"{prediction['label']} ({prediction['confidence'] * 100:.1f}%)"
                )

        frame_width = frame.shape[1]
        cv2.rectangle(frame, (0, 0), (frame_width, 75), (30, 30, 30), -1)
        cv2.putText(
            frame,
            "HAND GESTURE RECOGNITION",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
        )
        cv2.putText(
            frame,
            gesture_text,
            (10, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        cv2.imshow("Real-Time Gesture Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    camera.close()
    cv2.destroyAllWindows()
