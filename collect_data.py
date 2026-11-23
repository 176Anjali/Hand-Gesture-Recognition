
import cv2
import mediapipe as mp
import csv
import os
import numpy as np

GESTURES = {
    "1": "Open_Palm",
    "2": "Fist",
    "3": "Thumbs_Up",
    "4": "Peace",
    "5": "OK"
}

os.makedirs("dataset", exist_ok=True)
file_path = "dataset/gestures.csv"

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

    return points.flatten()

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise SystemExit("Camera not found. Check webcam connection.")

new_file = not os.path.exists(file_path)

with open(file_path, "a", newline="") as f:
    writer = csv.writer(f)

    if new_file:
        writer.writerow(["label"] + [f"f{i}" for i in range(63)])

    with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    ) as hands:

        print("Press 1-5 to collect gesture samples.")
        print("Press Q to quit.")

        frame_count = 0

        while camera.isOpened():
            success, frame = camera.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            if result.multi_hand_landmarks:
                hand = result.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(
                    frame, hand, mp_hands.HAND_CONNECTIONS
                )

            cv2.putText(
                frame,
                "1:Palm 2:Fist 3:Thumb 4:Peace 5:OK",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 255, 0), 2
            )

            cv2.imshow("Gesture Data Collection", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if chr(key) in GESTURES and result.multi_hand_landmarks:
                frame_count += 1

                if frame_count % 5 == 0:
                    label = GESTURES[chr(key)]
                    features = extract_features(
                        result.multi_hand_landmarks[0]
                    )
                    writer.writerow([label] + features.tolist())
                    f.flush()

                    print("Collected:", label)

camera.release()
cv2.destroyAllWindows()
