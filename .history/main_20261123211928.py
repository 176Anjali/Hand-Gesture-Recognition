
import cv2
import mediapipe as mp
import numpy as np
import joblib
import os

MODEL_PATH = "model/gesture_model.pkl"

if not os.path.exists(MODEL_PATH):
    raise SystemExit("Model not found. Run train_model.py first.")

model = joblib.load(MODEL_PATH)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

def extract_features(hand):
    points = np.array([
        [lm.x, lm.y, lm.z] for lm in hand.landmark
    ], dtype=np.float32)

    points -= points[0]
    scale = np.max(np.abs(points))

    if scale > 0:
        points /= scale

    return points.flatten().reshape(1, -1)

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise SystemExit("Unable to open webcam.")

with mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
) as hands:

    print("Real-Time Hand Gesture Recognition Started!")
    print("Press Q to exit.")

    while camera.isOpened():
        success, frame = camera.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        gesture_text = "No Hand Detected"

        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

            features = extract_features(hand)

            probabilities = model.predict_proba(features)[0]
            best_index = np.argmax(probabilities)

            confidence = probabilities[best_index] * 100

            if confidence >= 50:
                gesture_text = (
                    model.classes_[best_index]
                    + f" ({confidence:.1f}%)"
                )
            else:
                gesture_text = "Unknown Gesture"

        cv2.rectangle(frame, (0, 0), (640, 75), (30, 30, 30), -1)

        cv2.putText(
            frame,
            "HAND GESTURE RECOGNITION",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65, (0, 255, 255), 2
        )

        cv2.putText(
            frame,
            gesture_text,
            (10, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 255, 0), 2
        )

        cv2.imshow("Real-Time Gesture Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

camera.release()
cv2.destroyAllWindows()
