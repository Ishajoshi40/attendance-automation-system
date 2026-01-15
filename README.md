# Attendance Automation System

This repository implements a fully offline attendance automation workflow using Python, OpenCV, and the **face_recognition** library. It supports registering individuals from a structured dataset and recognizing them from images or live webcam feeds while logging attendance once per person per day in CSV format.

## Requirements

Install dependencies with:

```bash
pip install -r requirements.txt
```

Required packages:

- `opencv-python` for image capture and drawing
- `face_recognition` (dlib-based) for face detection and embeddings
- `numpy` for numerical arrays
- `pandas` (used in notebooks)

## Project layout

```
attendance automation/
├── attendance_logs/
│   └── attendance.csv          # auto-created log file
├── data/
│   └── dataset/                # person folders with sample faces
│       ├── Person_1/
│       ├── Person_2/
│       └── ...
├── notebooks/
│   ├── data_exploration.ipynb
│   └── face_encoding.ipynb
├── results/
│   └── sample_outputs/         # annotated inference images
├── src/
│   ├── dataset_loader.py
│   ├── face_encoder.py
│   ├── face_recognition.py
│   ├── attendance_manager.py
│   └── run_attendance.py
├── requirements.txt
└── README.md
```

## Dataset expectations

Place person-specific folders under `data/dataset`. Each folder should contain several frontal face images (JPG/PNG/BMP/TIFF). The `data_exploration.ipynb` notebook can help validate structure and sample counts.

## Usage

1. **Register faces (encodings generation)**:

```bash
python -m src.run_attendance register --dataset data/dataset --output data/encodings.pkl
```

2. **Run attendance on a pre-captured image**:

```bash
python -m src.run_attendance run --encodings data/encodings.pkl --image results/sample_inputs/group.png --log attendance_logs/attendance.csv
```

3. **Live webcam attendance**:

```bash
python -m src.run_attendance run --encodings data/encodings.pkl --webcam
```

The system updates `attendance_logs/attendance.csv` with name, date, and timestamp entries. Unknown faces are ignored for attendance.

## Accuracy & evaluation

- Face matching uses a tuned Euclidean distance threshold (default `0.55`) to balance false positives/negatives; adjust via `--threshold`.
- Confidence is reported as `1 - distance` in annotated outputs.
- Success is evaluated by verifying recognized faces and logged entries for new dates using `pandas` or manual inspection.
- Aim for >96% recognition by providing clean, well-lit dataset samples and ensuring consistent camera positioning.

## Automation highlights

1. Dataset loader validates and enumerates available face images.
2. Encodings persist to disk enabling fast inference runs.
3. Recognition annotates inputs and triggers attendance logging automatically once per person per day.
4. Webcam stream (optional) processes frames live with bounding boxes and confidence.

## Notebooks

- `notebooks/data_exploration.ipynb`: verifies dataset structure and counts files per individual.
- `notebooks/face_encoding.ipynb`: demonstrates encoding process and saves pickle file for later reuse.

## Sample results

Writer output images appear in `results/sample_outputs` with bounding boxes and confidence captions. Use provided notebooks to inspect accuracy visually.

## Notes

- Ensure `data/dataset` is populated before registering faces.
- The system is self-contained—no backend, database, or API dependencies.
