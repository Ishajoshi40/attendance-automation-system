import argparse
import cv2

from .face_recognition_engine import (
    encode_faces,
    save_encodings,
    load_known_faces,
    match_faces,
    annotate_frame
)
from .attendance_manager import mark_attendance


def register_faces(dataset_dir, output_path):
    encodings, names = encode_faces(dataset_dir)
    save_encodings(encodings, names, output_path)
    print(f"[INFO] Saved encodings to {output_path}")


def run_from_webcam(vectors, labels, threshold, attendance_file):
    cap = cv2.VideoCapture(0)
    print("[INFO] Press 'q' to exit the webcam stream.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        matches = match_faces(frame, vectors, labels, threshold)
        frame = annotate_frame(frame, matches)

        for m in matches:
            if m["name"] != "Unknown":
                mark_attendance(m["name"], attendance_file)

        cv2.imshow("Attendance Automation", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")

    reg = subparsers.add_parser("register")
    reg.add_argument("--dataset", required=True)
    reg.add_argument("--output", default="data/encodings.pkl")

    run = subparsers.add_parser("run")
    run.add_argument("--encodings", required=True)
    run.add_argument("--threshold", type=float, default=0.6)
    run.add_argument("--log", default="attendance_logs/attendance.csv")
    run.add_argument("--webcam", action="store_true")

    args = parser.parse_args()

    if args.command == "register":
        register_faces(args.dataset, args.output)

    elif args.command == "run":
        vectors, labels = load_known_faces(args.encodings)
        run_from_webcam(vectors, labels, args.threshold, args.log)


if __name__ == "__main__":
    main()
