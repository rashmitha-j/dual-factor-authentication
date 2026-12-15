
import cv2
import numpy as np
from pathlib import Path


class FaceRecognizer:

    def __init__(self):
        project_root = Path(__file__).resolve().parent.parent

        yunet_path = (
            project_root / "models" / "face_auth"
            / "face_detection_yunet_2023mar.onnx"
        )

        sface_path = (
            project_root / "models" / "face_auth"
            / "face_recognition_sface_2021dec.onnx"
        )

        if not yunet_path.exists():
            raise FileNotFoundError(f"YuNet model not found: {yunet_path}")

        if not sface_path.exists():
            raise FileNotFoundError(f"SFace model not found: {sface_path}")

        self.detector = cv2.FaceDetectorYN.create(
            str(yunet_path), "", (320, 320),
            0.8, 0.3, 5000
        )

        self.recognizer = cv2.FaceRecognizerSF.create(
            str(sface_path), ""
        )

        print("Face recognition models loaded successfully.")

    def detect_face(self, frame):
        if frame is None or frame.size == 0:
            return None

        height, width = frame.shape[:2]
        self.detector.setInputSize((width, height))

        _, faces = self.detector.detect(frame)

        if faces is None or len(faces) == 0:
            return None

        largest_face = max(
            faces,
            key=lambda face: face[2] * face[3]
        )

        return largest_face

    def get_embedding(self, frame):
        face = self.detect_face(frame)

        if face is None:
            return None

        aligned_face = self.recognizer.alignCrop(frame, face)
        embedding = self.recognizer.feature(aligned_face)

        embedding = embedding.flatten().astype(np.float32)

        norm = np.linalg.norm(embedding)

        if norm == 0:
            return None

        return embedding / norm

    def compare_faces(self, embedding1, embedding2):
        if embedding1 is None or embedding2 is None:
            return None

        embedding1 = np.asarray(embedding1, dtype=np.float32)
        embedding2 = np.asarray(embedding2, dtype=np.float32)

        if embedding1.shape != embedding2.shape:
            raise ValueError("Face embeddings have different dimensions.")

        similarity = float(np.dot(embedding1, embedding2))

        return similarity

    def verify_faces(self, registered_embedding, login_frame,
                     threshold=0.363):
        login_embedding = self.get_embedding(login_frame)

        if login_embedding is None:
            return {
                "matched": False,
                "similarity": None,
                "message": "No face detected."
            }

        similarity = self.compare_faces(
            registered_embedding,
            login_embedding
        )

        matched = similarity >= threshold

        return {
            "matched": matched,
            "similarity": similarity,
            "message": (
                "Face recognized."
                if matched else "Face does not match."
            )
        }
