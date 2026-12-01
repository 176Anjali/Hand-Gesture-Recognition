from __future__ import annotations

import cv2

from src.data_manager import add_samples
from src.hand_detection import HandCamera


GESTURES = {
    "1": "Open_Palm",
    "2": "Fist",
    "3": "Thumbs_Up",
    "4": "Peace",
    "5": "OK",
}


try:
    camera = HandCamera()
except RuntimeError as error:
    raise SystemExit(f"Camera not found. {error}") from error

frame_count = 0
samples_collected = 0
try:
    print("Press 1-5 to collect gesture samples.")
    print("Press Q to quit.")
    print(f"Capture session: {camera.session_id}")

    while True:
        success, frame, features = camera.read()
        if not success:
            print("Unable to read a webcam frame.")
            break

        cv2.putText(
            frame,
            "1:Palm 2:Fist 3:Thumb 4:Peace 5:OK",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )
        cv2.imshow("Gesture Data Collection", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

        if features is not None and chr(key) in GESTURES:
            frame_count += 1
            if frame_count % 5 == 0:
                label = GESTURES[chr(key)]
                samples_collected += add_samples(
                    label, [features], camera.session_id
                )
                print(f"Collected {samples_collected}: {label}")
finally:
    camera.close()
    cv2.destroyAllWindows()
