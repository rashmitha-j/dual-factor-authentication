
import cv2
from face_recognizer import FaceRecognizer


def main():
    recognizer = FaceRecognizer()

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Error: Could not access webcam.")
        return

    print("Webcam started. Press Q to quit.")

    while True:
        ret, frame = camera.read()

        if not ret:
            print("Could not read webcam frame.")
            break

        embedding = recognizer.get_embedding(frame)

        if embedding is not None:
            cv2.putText(
                frame,
                "FACE DETECTED",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            print(
                "Embedding generated:",
                embedding.shape,
                "Norm:",
                round(float((embedding ** 2).sum() ** 0.5), 4)
            )
        else:
            cv2.putText(
                frame,
                "NO FACE DETECTED",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

        cv2.imshow("Face Recognition Test", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
