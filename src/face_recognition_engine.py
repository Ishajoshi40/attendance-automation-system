import os
import pickle
import cv2
import numpy as np
import face_recognition


def encode_faces(dataset_dir):
    encodings = []
    names = []

    for person_name in os.listdir(dataset_dir):
        person_path = os.path.join(dataset_dir, person_name)
        if not os.path.isdir(person_path):
            continue

        for img_name in os.listdir(person_path):
            img_path = os.path.join(person_path, img_name)
            image = face_recognition.load_image_file(img_path)
            face_locations = face_recognition.face_locations(image)
            face_encs = face_recognition.face_encodings(image, face_locations)

            if len(face_encs) == 1:
                encodings.append(face_encs[0])
                names.append(person_name)

    return encodings, names


def save_encodings(encodings, names, output_path):
    with open(output_path, "wb") as f:
        pickle.dump(
            {"encodings": encodings, "names": names},
            f
        )


def load_known_faces(encodings_path):
    if not os.path.exists(encodings_path):
        raise FileNotFoundError(f"Encodings file not found: {encodings_path}")

    with open(encodings_path, "rb") as f:
        data = pickle.load(f)

    return data["encodings"], data["names"]


def match_faces(frame, known_vectors, known_labels, threshold=0.6):
    rgb = frame[:, :, ::-1]
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)

    face_locations = face_recognition.face_locations(rgb, model="hog")

    results = []

    for (top, right, bottom, left) in face_locations:
        enc_list = face_recognition.face_encodings(
            rgb,
            known_face_locations=[(top, right, bottom, left)],
            num_jitters=0
        )

        if not enc_list:
            continue

        encoding = enc_list[0]

        distances = face_recognition.face_distance(known_vectors, encoding)
        distances = np.atleast_1d(distances)

        best_idx = int(np.argmin(distances))
        best_distance = float(distances[best_idx])

        if best_distance < threshold:
            name = known_labels[best_idx]
            confidence = max(0.0, 1.0 - best_distance)
        else:
            name = "Unknown"
            confidence = 0.0

        results.append({
            "name": name,
            "confidence": confidence,
            "box": (top, right, bottom, left)
        })

    return results



def annotate_frame(frame, matches):
    for m in matches:
        top, right, bottom, left = m["box"]
        name = m["name"]
        conf = m["confidence"]

        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

        label = f"{name} ({conf:.2f})"
        cv2.putText(frame, label, (left, top - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return frame

