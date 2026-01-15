import csv
import os
from datetime import datetime


def mark_attendance(name, attendance_file):
    """
    Marks attendance for a person only once per day.
    """

    os.makedirs(os.path.dirname(attendance_file), exist_ok=True)

    today = datetime.now().strftime("%Y-%m-%d")
    now_time = datetime.now().strftime("%H:%M:%S")

    already_marked = set()

    if os.path.exists(attendance_file):
        with open(attendance_file, "r", newline="") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 2 and row[0] == name and row[1] == today:
                    already_marked.add(name)

    if name not in already_marked:
        with open(attendance_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([name, today, now_time])
