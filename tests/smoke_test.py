from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


MODEL_PATH = Path("models/face_landmarker.task")


def main() -> None:
    """Verify dependencies, webcam access and MediaPipe Face Landmarker."""

    print("OpenCV version:", cv2.__version__)
    print("MediaPipe version:", mp.__version__)
    print("NumPy version:", np.__version__)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}\n"
            "Download face_landmarker.task and place it inside models/."
        )

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError(
            "Webcam could not be opened. Check Windows camera permissions "
            "and whether another application is using the camera."
        )

    success, frame = camera.read()
    camera.release()

    if not success or frame is None:
        raise RuntimeError("Webcam opened, but no frame could be captured.")

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame,
    )

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )

    with mp.tasks.vision.FaceLandmarker.create_from_options(
        options
    ) as landmarker:
        result = landmarker.detect(mp_image)

    number_of_faces = len(result.face_landmarks)

    print("Detected faces:", number_of_faces)

    if number_of_faces == 0:
        print(
            "Environment works, but no face was detected. "
            "Try again with better lighting and face the camera directly."
        )
        return

    landmark_count = len(result.face_landmarks[0])
    blendshape_count = len(result.face_blendshapes[0])

    print("Facial landmarks:", landmark_count)
    print("Blendshape scores:", blendshape_count)
    print("Milestone 1 smoke test passed.")


if __name__ == "__main__":
    main()