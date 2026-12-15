
import sys
from pathlib import Path
from getpass import getpass
import cv2

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from database import (
    get_user_by_email,
    get_face_embedding,
    verify_password,
    record_login
)

from face_recognizer import FaceRecognizer
from pipeline.verifier import LivenessVerifier


def verify_face(registered_embedding):
    recognizer = FaceRecognizer()

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Could not access webcam.")

    print("\nLook at the camera.")
    print("Press SPACE to verify your face or Q to cancel.")

    try:
        while True:
            ret, frame = camera.read()

            if not ret:
                continue

            cv2.imshow("Face Verification", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                return False

            if key == ord(" "):
                result = recognizer.verify_faces(
                    registered_embedding,
                    frame
                )

                print("\nFace similarity:", result["similarity"])
                print("Face result:", result["message"])

                return result["matched"]

    finally:
        camera.release()
        cv2.destroyAllWindows()


def verify_liveness():
    print("\n===== EYE BLINK LIVENESS CHECK =====")
    print("Follow the challenges displayed on the screen.")

    verifier = LivenessVerifier(
        num_challenges=3,
        challenge_timeout=20,
        display=True
    )

    result = verifier.run(source=0)

    print("\n===== LIVENESS RESULT =====")
    print("Passed:", result.passed)
    print(
        "Challenges:",
        result.challenges_passed,
        "/",
        result.challenges_total
    )
    print("Total blinks:", result.total_blinks)

    if not result.passed:
        print("Failure reason:", result.failure_reason)

    return result.passed


def main():
    print("\n===== DUAL-FACTOR AUTHENTICATION =====")

    email = input("Enter email: ").strip().lower()
    password = getpass("Enter password: ")

    user = get_user_by_email(email)

    if user is None:
        record_login(None, email, "FAILED", "User not found")
        print("\nLogin failed: Account not found.")
        return

    try:
        password_valid = verify_password(
            password,
            user["password_salt"],
            user["password_hash"]
        )
    except (ValueError, TypeError):
        password_valid = False

    if not password_valid:
        record_login(
            user["id"], email, "FAILED", "Incorrect password"
        )
        print("\nLOGIN REJECTED: Incorrect password.")
        return

    print("\nPassword verified successfully!")

    try:
        # STEP 1: Face recognition
        registered_embedding = get_face_embedding(user)

        face_matched = verify_face(registered_embedding)

        if not face_matched:
            record_login(
                user["id"], email, "FAILED",
                "Face verification failed or cancelled"
            )
            print("\nLOGIN REJECTED: Face verification failed.")
            return

        print("\nFace verification successful!")

        # STEP 2: Eye-blink liveness verification
        liveness_passed = verify_liveness()

        if not liveness_passed:
            record_login(
                user["id"], email, "FAILED",
                "Eye-blink liveness verification failed"
            )
            print("\nLOGIN REJECTED: Liveness check failed.")
            return

        # STEP 3: Grant access
        record_login(
            user["id"], email, "SUCCESS",
            "Password, face and liveness verification successful"
        )

        print("\n================================")
        print("       LOGIN SUCCESSFUL!")
        print("================================")
        print("Welcome,", user["name"])
        print("Password: VERIFIED")
        print("Face: VERIFIED")
        print("Liveness: VERIFIED")
        print("Access granted!")

    except (RuntimeError, OSError, ValueError) as error:
        record_login(
            user["id"], email, "FAILED", str(error)
        )
        print("\nLogin failed:", error)


if __name__ == "__main__":
    main()
