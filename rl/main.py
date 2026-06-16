#!/usr/bin/env python3
"""Face recognition CLI — register, identify, live-camera, and feature extraction.

Usage::

    # Register known faces from a directory
    python main.py register --db faces.json --source ./known_people/

    # Identify faces in a single image
    python main.py identify --db faces.json --image photo.jpg

    # Live webcam recognition
    python main.py live --db faces.json

    # Extract feature vectors only (no matching)
    python main.py features --image photo.jpg
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from face_recognition import (
    FaceDatabase,
    FaceDetector,
    FaceRecognitionPipeline,
    FaceRecognizer,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy arrays."""
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def _resolve_device(device: Optional[str]) -> Optional[str]:
    if device is None:
        return None  # auto-detect
    return device


def _imread(path: str) -> np.ndarray | None:
    """Read an image from disk, with Unicode-path support on Windows."""
    try:
        raw = Path(path).read_bytes()
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------

def cmd_register(args: argparse.Namespace) -> int:
    """Register known faces from a directory of person subdirectories."""
    detector = FaceDetector(device=_resolve_device(args.device))
    recognizer = FaceRecognizer(device=_resolve_device(args.device))
    database = FaceDatabase(args.db)

    print(f"Scanning {args.source} ...")
    count = database.register_from_directory(args.source, detector, recognizer)
    path = database.save()
    print(f"Registered {count} identities → {path}")
    print("Identities:", ", ".join(database.list_identities()))
    return 0


def cmd_identify(args: argparse.Namespace) -> int:
    """Identify faces in a single image."""
    database = FaceDatabase(args.db) if args.db else FaceDatabase()
    if args.db and database.size > 0:
        print(f"Loaded {database.size} identities from {args.db}")

    pipeline = FaceRecognitionPipeline(
        database=database,
        device=_resolve_device(args.device),
        match_threshold=args.threshold,
        draw_landmarks=args.landmarks,
    )

    image = _imread(args.image)
    if image is None:
        print(f"ERROR: Cannot read image: {args.image}", file=sys.stderr)
        return 1

    result = pipeline.process_image(image)

    if not result.faces:
        print("No faces detected.")
        return 0

    print(f"Detected {len(result.faces)} face(s) in {result.elapsed_ms:.0f} ms:\n")
    for i, face in enumerate(result.faces):
        label = face.identity or "mosheng"
        print(f"  Face {i + 1}: {label}  (confidence: {face.confidence:.3f})")
        print(f"           bbox: {face.bbox}")
        if face.all_scores:
            print(f"           scores: { {k: round(v, 4) for k, v in sorted(face.all_scores.items(), key=lambda x: -x[1])} }")

    if args.output:
        annotated = pipeline.annotate_frame(image, result)
        cv2.imwrite(args.output, annotated)
        print(f"\nAnnotated image saved to {args.output}")

    if args.json:
        output = {
            "elapsed_ms": result.elapsed_ms,
            "faces": [
                {
                    "bbox": list(face.bbox),
                    "identity": face.identity,
                    "confidence": float(face.confidence),
                    "all_scores": {k: float(v) for k, v in face.all_scores.items()},
                    "embedding": face.embedding.tolist() if args.include_embeddings else None,
                }
                for face in result.faces
            ],
        }
        if args.json == "-":
            json.dump(output, sys.stdout, indent=2, cls=NumpyEncoder)
        else:
            with open(args.json, "w") as f:
                json.dump(output, f, indent=2, cls=NumpyEncoder)

    return 0


def cmd_live(args: argparse.Namespace) -> int:
    """Real-time face recognition from webcam or video file."""
    database = FaceDatabase(args.db) if args.db else FaceDatabase()
    if args.db and database.size > 0:
        print(f"Loaded {database.size} identities: {', '.join(database.list_identities())}")

    pipeline = FaceRecognitionPipeline(
        database=database,
        device=_resolve_device(args.device),
        match_threshold=args.threshold,
        draw_landmarks=args.landmarks,
    )

    print(f"Starting video stream from: {args.source}")
    print("Press 'q' to quit.\n")

    source: str | int = args.source
    if source.isdigit():
        source = int(source)

    resize = None
    if args.resize:
        w, h = args.resize.split("x")
        resize = (int(w), int(h))

    try:
        for result in pipeline.process_video(
            source=source,
            display=not args.no_display,
            skip_frames=args.skip,
            resize=resize,
        ):
            if result.faces:
                identities = [f.identity or "?" for f in result.faces]
                print(f"\r  Faces: {identities}  ({result.elapsed_ms:.0f} ms)  ", end="")
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


def cmd_features(args: argparse.Namespace) -> int:
    """Extract face embeddings without matching."""
    pipeline = FaceRecognitionPipeline(device=_resolve_device(args.device))

    image = _imread(args.image)
    if image is None:
        print(f"ERROR: Cannot read image: {args.image}", file=sys.stderr)
        return 1

    features = pipeline.extract_features(image)

    if not features:
        print("No faces detected.")
        return 0

    print(f"Extracted {len(features)} embedding(s):")
    for name, emb in features.items():
        print(f"  {name}: shape={emb.shape}, norm={np.linalg.norm(emb):.4f}")

    if args.output:
        data = {k: v.tolist() for k, v in features.items()}
        with open(args.output, "w") as f:
            json.dump(data, f, indent=2)
        print(f"\nEmbeddings saved to {args.output}")

    return 0


def cmd_capture(args: argparse.Namespace) -> int:
    """Capture face samples from webcam for a named identity."""
    detector = FaceDetector(device=_resolve_device(args.device))
    recognizer = FaceRecognizer(device=_resolve_device(args.device))
    database = FaceDatabase(args.db)

    name = args.name
    count = args.count
    captured = 0

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open camera", file=sys.stderr)
        return 1

    print(f"\n  Capturing face samples for: {name}")
    print(f"  Target: {count} samples")
    print(f"  Press 'c' to capture  |  'q' to quit\n")

    cooldown = 0  # frames until next capture allowed

    try:
        while captured < count:
            ret, frame = cap.read()
            if not ret:
                break

            # Detect faces
            aligned = detector.extract_faces(frame)
            face_crops, boxes, _ = detector.detect_faces(frame)

            # Draw UI
            display = frame.copy()
            h, w = display.shape[:2]

            # Progress bar
            bar_w = int(w * 0.6)
            bar_h = 20
            bar_x = (w - bar_w) // 2
            bar_y = h - 50
            fill = int(bar_w * captured / count)
            cv2.rectangle(display, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
            cv2.rectangle(display, (bar_x, bar_y), (bar_x + fill, bar_y + bar_h), (0, 255, 0), -1)
            cv2.putText(display, f"{captured}/{count}", (bar_x + 10, bar_y + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # Draw face boxes
            for box in boxes:
                x1, y1, x2, y2 = box.astype(int)
                color = (0, 255, 255) if cooldown <= 0 else (100, 100, 100)
                cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)

            # Status text
            status = f"Name: {name}  |  Press 'c' to capture"
            if cooldown > 0:
                status += f"  (wait...)"
            cv2.putText(display, status, (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            if cooldown > 0:
                cooldown -= 1

            cv2.imshow("Face Capture", display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("c") and cooldown <= 0 and aligned:
                emb = recognizer.embed_single(aligned[0])
                database.add(name, emb)
                captured += 1
                cooldown = 10  # ~0.3s cooldown at 30fps
                print(f"  [{captured}/{count}] Captured ✓")
                # Flash effect
                cv2.rectangle(display, (0, 0), (w, h), (0, 255, 0), 8)
                cv2.imshow("Face Capture", display)
                cv2.waitKey(100)

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if captured > 0:
        path = database.save()
        print(f"\n  Saved {captured} samples for '{name}' → {path}")
        print(f"  Identities: {', '.join(database.list_identities())}")
    else:
        print("\n  No samples captured.")

    return 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Face Recognition CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--device", default=None,
        choices=["cpu", "cuda", "mps"],
        help="Compute device (default: auto-detect)",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # ---- register ----
    p_reg = sub.add_parser("register", help="Register known faces from a directory")
    p_reg.add_argument("--db", required=True, help="Path to face database JSON")
    p_reg.add_argument("--source", required=True, help="Directory of person subdirs with face images")
    p_reg.set_defaults(func=cmd_register)

    # ---- identify ----
    p_id = sub.add_parser("identify", help="Identify faces in a single image")
    p_id.add_argument("--db", default=None, help="Path to face database JSON")
    p_id.add_argument("--image", required=True, help="Path to input image")
    p_id.add_argument("--threshold", type=float, default=0.93, help="Match threshold (0-1)")
    p_id.add_argument("--output", "-o", default=None, help="Save annotated image")
    p_id.add_argument("--json", default=None, help="Save results as JSON ('-' for stdout)")
    p_id.add_argument("--include-embeddings", action="store_true", help="Include embedding vectors in JSON output")
    p_id.add_argument("--landmarks", action="store_true", help="Draw facial landmarks")
    p_id.set_defaults(func=cmd_identify)

    # ---- live ----
    p_live = sub.add_parser("live", help="Real-time recognition from webcam or video")
    p_live.add_argument("--db", default=None, help="Path to face database JSON")
    p_live.add_argument("--source", default="0", help="Camera index or video file path")
    p_live.add_argument("--threshold", type=float, default=0.93, help="Match threshold (0-1)")
    p_live.add_argument("--no-display", action="store_true", help="Don't show video window")
    p_live.add_argument("--skip", type=int, default=0, help="Process every N-th frame")
    p_live.add_argument("--resize", default=None, help="Resize frames e.g. 640x480")
    p_live.add_argument("--landmarks", action="store_true", help="Draw facial landmarks")
    p_live.set_defaults(func=cmd_live)

    # ---- features ----
    p_feat = sub.add_parser("features", help="Extract face embeddings only")
    p_feat.add_argument("--image", required=True, help="Path to input image")
    p_feat.add_argument("--output", "-o", default=None, help="Save embeddings as JSON")
    p_feat.set_defaults(func=cmd_features)

    # ---- capture ----
    p_cap = sub.add_parser("capture", help="Capture face samples from webcam")
    p_cap.add_argument("--db", required=True, help="Path to face database JSON")
    p_cap.add_argument("--name", required=True, help="Identity label for this person")
    p_cap.add_argument("--count", type=int, default=10, help="Number of samples to capture (default: 10)")
    p_cap.set_defaults(func=cmd_capture)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
