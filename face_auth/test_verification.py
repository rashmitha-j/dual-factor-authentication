
import cv2

from face_recognizer import FaceRecognizer
from database import get_user_by_email, get_face_embedding


def main():
    email = input("Enter registered email: ").strip()

    user = get_user_by_email(email)

    if user is None:
        print("User not found.")
        return

    registered_embedding = get_face_embedding(user)
    recognizer = FaceRecognizer()

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Could not access webcam.")
        return

    print("Look at the camera.")
    print("Press SPACE to verify your face or Q to quit.")

    try:
        while True:
            ret, frame = camera.read()

            if not ret:
                print("Could not read camera.")
                break

            cv2.imshow("Face Verification", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord(" "):
                result = recognizer.verify_faces(
                    registered_embedding,
                    frame
                )

                print("\nVerification result:")
                print("Matched:", result["matched"])
                print("Similarity:", result["similarity"])
                print("Message:", result["message"])
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
