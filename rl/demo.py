#!/usr/bin/env python3
"""Quick demo — register a few known faces then identify in a webcam stream.

Before running, create a directory structure like::

    demo_faces/
      alice/
        alice1.jpg
        alice2.jpg
      bob/
        bob1.jpg

Then run::

    python demo.py

Press 'q' to quit the webcam window.
"""

from __future__ import annotations

import sys
from pathlib import Path

from face_recognition import (
    FaceDatabase,
    FaceDetector,
    FaceRecognitionPipeline,
    FaceRecognizer,
)


def main() -> int:
    # ------------------------------------------------------------------
    # 1. Register known faces
    # ------------------------------------------------------------------
    faces_dir = Path("demo_faces")
    db_path = Path("faces.json")

    detector = FaceDetector()
    recognizer = FaceRecognizer()
    database = FaceDatabase()

    if faces_dir.is_dir():
        print(f"Registering faces from {faces_dir} ...")
        count = database.register_from_directory(
            str(faces_dir), detector, recognizer
        )
        database.save(str(db_path))
        print(f"  Registered {count} identities: {database.list_identities()}")
    elif db_path.exists():
        print(f"Loading existing database from {db_path} ...")
        database.load(str(db_path))
        print(f"  Loaded {database.size} identities: {database.list_identities()}")
    else:
        print("No demo_faces/ directory or faces.json found.")
        print("Running with empty database — all faces will be 'Unknown'.")
        print()
        print("To register faces, create subdirectories like:")
        print("  demo_faces/alice/*.jpg")
        print("  demo_faces/bob/*.jpg")
        print()

    # ------------------------------------------------------------------
    # 2. Start live recognition
    # ------------------------------------------------------------------
    pipeline = FaceRecognitionPipeline(
        database=database,
        device=None,   # auto-detect
        match_threshold=0.6,
    )

    print("\nStarting webcam (press 'q' to quit)...\n")
    try:
        for result in pipeline.process_video(source=0, display=True):
            if result.faces:
                labels = [f"{f.identity or '?'} ({f.confidence:.2f})" for f in result.faces]
                print(f"\r  {labels}  ", end="")
    except KeyboardInterrupt:
        print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
