import argparse
import logging
import shutil
from pathlib import Path
from typing import List, Sequence

import cv2

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMG_EXTENSIONS


def collect_identity_dirs(
    root: Path, min_images: int, exclude_dirs: Sequence[str]
) -> List[tuple[str, List[Path]]]:
    identities = []
    for candidate in sorted(root.rglob("*")):
        if not candidate.is_dir():
            continue
        if candidate.name in exclude_dirs:
            continue
        if any(child for child in candidate.iterdir() if child.is_dir()):
            continue
        images = [child for child in candidate.iterdir() if is_image_file(child)]
        if len(images) >= min_images:
            identities.append((candidate.name, sorted(images)))
    return identities


def prepare_dataset(
    raw_root: Path,
    prepared_root: Path,
    min_images_per_identity: int = 5,
    max_identities: int = 40,
) -> Path:
    raw_root = Path(raw_root)
    if not raw_root.exists():
        raise FileNotFoundError(f"Raw dataset root does not exist: {raw_root}")

    prepared_root = Path(prepared_root)
    if prepared_root.exists():
        shutil.rmtree(prepared_root)
    prepared_root.mkdir(parents=True, exist_ok=True)

    identities = collect_identity_dirs(raw_root, min_images_per_identity, {"prepared", "__pycache__"})
    if not identities:
        raise RuntimeError("No identities found with adequate samples.")

    selected = identities[:max_identities]
    logging.info(
        "Preparing dataset with %d identities (min images per identity: %d)",
        len(selected),
        min_images_per_identity,
    )

    total_saved = 0
    for counter, (label, images) in enumerate(selected, start=1):
        dest = prepared_root / f"Person_{counter:03d}"
        dest.mkdir(parents=True, exist_ok=True)
        saved = 0
        for idx, source in enumerate(images):
            image = cv2.imread(str(source))
            if image is None:
                logging.warning("Skipping unreadable image %s", source)
                continue
            target = dest / f"{label}_{idx:03d}{source.suffix.lower()}"
            if not cv2.imwrite(str(target), image):
                logging.warning("Failed to write %s", target)
                continue
            saved += 1
        if saved:
            total_saved += saved
            logging.info("Saved %d images for identity %s → %s", saved, label, dest.name)
    if total_saved == 0:
        raise RuntimeError("No images were saved during preparation.")

    logging.info("Prepared %d identities totaling %d images under %s", len(selected), total_saved, prepared_root)
    return prepared_root


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize raw face datasets into Person_X layout.")
    parser.add_argument(
        "--raw",
        type=Path,
        default=Path("data/dataset"),
        help="Raw dataset directory containing nested identities.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/dataset/prepared"),
        help="Target directory for normalized dataset.",
    )
    parser.add_argument(
        "--min-images",
        type=int,
        default=5,
        help="Minimum images required per identity.",
    )
    parser.add_argument(
        "--max-identities",
        type=int,
        default=40,
        help="Maximum number of identities to keep for quick execution.",
    )

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    prepared_dir = prepare_dataset(
        args.raw,
        args.output,
        min_images_per_identity=args.min_images,
        max_identities=args.max_identities,
    )
    print(f"[INFO] Normalized dataset available at {prepared_dir}")


if __name__ == "__main__":
    main()
