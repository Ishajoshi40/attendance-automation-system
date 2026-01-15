import logging
import pickle
from pathlib import Path

import cv2
import face_recognition

from src.dataset_loader import collect_dataset


def encode_faces(dataset_root: Path) -> dict[str, list[list[float]]]:
    """
    Traverse the dataset, extract face encodings for each person and return a dictionary.
    """
    dataset_root = Path(dataset_root)
    encodings = {}

    for label, image_path in collect_dataset(dataset_root):
        frame = cv2.imread(str(image_path))
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        locations = face_recognition.face_locations(rgb_frame, model="hog")
        if not locations:
            logging.warning("No face detected in %s", image_path)
            continue

        image_encodings = face_recognition.face_encodings(rgb_frame, locations)
        for encoding in image_encodings:
            encodings.setdefault(label, []).append(encoding.tolist())

    return encodings


def save_encodings(encodings: dict[str, list[list[float]]], target_path: Path) -> None:
    """
    Serialize encodings to disk using pickle.
    """
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("wb") as handle:
        pickle.dump(encodings, handle)


def load_encodings(encodings_path: Path) -> tuple[list[list[float]], list[str]]:
    """
    Load saved encodings and return flattened list of encodings and corresponding labels.
    """
    encodings_path = Path(encodings_path)
    if not encodings_path.exists():
        raise FileNotFoundError(f"Encodings file not found: {encodings_path}")

    with encodings_path.open("rb") as handle:
        raw = pickle.load(handle)

    labels = []
    vectors = []
    for label, encoding_list in raw.items():
        vectors.extend(encoding_list)
        labels.extend([label] * len(encoding_list))
    return vectors, labels
