
import cv2
import numpy as np

from face_recognizer import FaceRecognizer
from database import initialize_database, register_user


def capture_face_embedding(recognizer):
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Could not access webcam.")

    embeddings = []

    print("Look at the camera. Keep your face clearly visible.")
    print("Press Q to cancel.")

    try:
        while len(embeddings) < 15:
            ret, frame = camera.read()

            if not ret:
                continue

            embedding = recognizer.get_embedding(frame)

            if embedding is not None:
                embeddings.append(embedding)

                message = f"Face samples: {len(embeddings)}/15"
                color = (0, 255, 0)
            else:
                message = "Position your face in the camera"
                color = (0, 0, 255)

            cv2.putText(
                frame,
                message,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

            cv2.imshow("Face Enrollment", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                return None

    finally:
        camera.release()
        cv2.destroyAllWindows()

    # Average multiple embeddings for a more stable template
    final_embedding = np.mean(embeddings, axis=0)

    norm = np.linalg.norm(final_embedding)

    if norm == 0:
        raise RuntimeError("Could not create a valid face template.")

    return final_embedding / norm


def main():
    initialize_database()

    name = input("Enter your full name: ").strip()
    email = input("Enter your email: ").strip().lower()
    password = input("Create password (minimum 8 characters): ")

    if not name or not email:
        print("Name and email are required.")
        return

    if password != input("Confirm password: "):
        print("Passwords do not match.")
        return

    try:
        recognizer = FaceRecognizer()

        embedding = capture_face_embedding(recognizer)

        if embedding is None:
            print("Registration cancelled.")
            return

        user_id = register_user(
            name,
            email,
            password,
            embedding
        )

        print("\nRegistration successful!")
        print("User ID:", user_id)
        print("Name:", name)
        print("Email:", email)

    except (ValueError, RuntimeError, OSError) as error:
        print("Registration failed:", error)


if __name__ == "__main__":
    main()
