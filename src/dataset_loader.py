import logging
from pathlib import Path
from typing import Iterable, Tuple, List

import cv2

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}


def iter_dataset_images(dataset_root: Path) -> Iterable[Tuple[str, Path]]:
    """
    Yield (person_name, image_path) for every image inside each person folder.
    """
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_root}")

    for person_dir in sorted(dataset_root.iterdir()):
        if not person_dir.is_dir():
            continue
        for image_path in sorted(person_dir.iterdir()):
            if image_path.suffix.lower() not in IMG_EXTENSIONS:
                continue
            yield person_dir.name, image_path


def validate_sample_image(image_path: Path) -> bool:
    """
    Load an image with OpenCV to ensure it is readable.
    """
    image = cv2.imread(str(image_path))
    if image is None:
        logging.warning("Unable to read image %s", image_path)
        return False
    return True


def collect_dataset(dataset_root: Path) -> List[Tuple[str, Path]]:
    """
    Validate dataset images and return list of tuples (label, path) that can be encoded.
    """
    images = []
    for label, image_path in iter_dataset_images(dataset_root):
        if validate_sample_image(image_path):
            images.append((label, image_path))
    return images
