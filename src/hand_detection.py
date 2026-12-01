from __future__ import annotations

import atexit
import uuid
import weakref

from src.feature_extraction import extract_features


_ACTIVE_CAMERAS = weakref.WeakSet()


class HandCamera:
    def __init__(self, camera_index: int = 0):
        self.closed = False
        self.hands = None
        self.capture = None
        self.session_id = uuid.uuid4().hex
        import cv2
        import mediapipe as mp

        self.cv2 = cv2
        self.mp = mp
        self.capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not self.capture.isOpened():
            self.capture.release()
            self.capture = cv2.VideoCapture(camera_index)
        if not self.capture.isOpened():
            self.close()
            raise RuntimeError("Unable to open webcam. Check camera permissions and connection.")
        try:
            self.hands = self.mp.solutions.hands.Hands(
                max_num_hands=1,
                min_detection_confidence=0.6,
                min_tracking_confidence=0.6,
            )
        finally:
            if self.hands is None:
                self.close()
        self.drawer = self.mp.solutions.drawing_utils
        _ACTIVE_CAMERAS.add(self)

    def read(self):
        if self.closed:
            return False, None, None
        completed = False
        try:
            success, frame = self.capture.read()
            if not success:
                return False, None, None

            frame = self.cv2.flip(frame, 1)
            result = self.hands.process(
                self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
            )
            features = None
            if result.multi_hand_landmarks:
                hand = result.multi_hand_landmarks[0]
                self.drawer.draw_landmarks(
                    frame, hand, self.mp.solutions.hands.HAND_CONNECTIONS
                )
                features = extract_features(hand)
            completed = True
            return True, frame, features
        finally:
            if not completed:
                self.close()

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.capture is not None:
            self.capture.release()
        if self.hands is not None:
            self.hands.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __del__(self):
        self.close()


def close_active_cameras():
    for camera in list(_ACTIVE_CAMERAS):
        camera.close()


atexit.register(close_active_cameras)
