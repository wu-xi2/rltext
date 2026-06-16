"""Full face-recognition pipeline for images and video streams."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .database import FaceDatabase
from .detector import FaceDetector
from .recognizer import FaceRecognizer


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class FaceResult:
    """A single recognised or unknown face."""
    bbox: Tuple[int, int, int, int]   # x1, y1, x2, y2
    identity: Optional[str]            # None = unknown
    confidence: float                  # cosine similarity [-1, 1]
    all_scores: Dict[str, float] = field(default_factory=dict)  # per-identity scores
    embedding: np.ndarray | None = None  # (512,) face embedding
    landmark: Optional[np.ndarray] = None  # (5, 2) facial landmarks


@dataclass
class FrameResult:
    """Result for one processed frame."""
    faces: List[FaceResult] = field(default_factory=list)
    elapsed_ms: float = 0.0


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class FaceRecognitionPipeline:
    """End-to-end face recognition pipeline.

    Ties together MTCNN detection, FaceNet embedding, and identity
    matching against a FaceDatabase.

    Usage::

        pipeline = FaceRecognitionPipeline(database=db)
        results = pipeline.process_image(image_bgr)
        for r in results.faces:
            print(r.identity, r.confidence)
    """

    def __init__(
        self,
        database: Optional[FaceDatabase] = None,
        detector: Optional[FaceDetector] = None,
        recognizer: Optional[FaceRecognizer] = None,
        match_threshold: float = 0.93,
        device: Optional[str] = None,
        draw_landmarks: bool = False,
    ):
        """Initialise the pipeline.

        Args:
            database: Known-faces database.  If None, all faces are "unknown".
            detector: FaceDetector instance or None to auto-create.
            recognizer: FaceRecognizer instance or None to auto-create.
            match_threshold: Cosine-similarity threshold for a positive match.
            device: 'cpu' / 'cuda' / 'mps' / None for auto.
            draw_landmarks: Whether to include landmark coordinates in results.
        """
        self.database = database or FaceDatabase()
        self.detector = detector or FaceDetector(device=device)
        self.recognizer = recognizer or FaceRecognizer(
            device=device,
            threshold=match_threshold,
        )
        self.draw_landmarks = draw_landmarks

    # ------------------------------------------------------------------
    # Image processing
    # ------------------------------------------------------------------

    def process_image(self, image: np.ndarray) -> FrameResult:
        """Run the full pipeline on a single image.

        Args:
            image: BGR image (H, W, 3) as read by OpenCV.

        Returns:
            FrameResult with detected faces and their identities.
        """
        t0 = time.perf_counter()

        # Step 1: Detect faces & extract aligned face tensors
        aligned_faces = self.detector.extract_faces(image)

        # Also run detect_faces for bboxes + landmarks
        face_crops, boxes, landmarks = self.detector.detect_faces(image)

        if not aligned_faces:
            return FrameResult(
                faces=[],
                elapsed_ms=(time.perf_counter() - t0) * 1000,
            )

        # Step 2: Compute embeddings
        embeddings = self.recognizer.embed(aligned_faces)

        # Step 3: Match against database
        results: List[FaceResult] = []
        db = self.database._db  # access internal dict for multi-embedding matching

        for i, emb in enumerate(embeddings):
            label, score, all_scores = self.recognizer.match_against_all(emb, db)

            bbox = tuple(boxes[i].astype(int).tolist()) if i < len(boxes) else (0, 0, 0, 0)  # type: ignore[assignment]
            lm = landmarks[i] if landmarks is not None and i < len(landmarks) and self.draw_landmarks else None

            results.append(FaceResult(
                bbox=bbox,      # type: ignore[arg-type]
                identity=label,
                confidence=score,
                all_scores=all_scores,
                embedding=emb,
                landmark=lm,
            ))

        elapsed = (time.perf_counter() - t0) * 1000
        return FrameResult(faces=results, elapsed_ms=elapsed)

    # ------------------------------------------------------------------
    # Video stream processing (generator)
    # ------------------------------------------------------------------

    def process_video(
        self,
        source: str | int = 0,
        display: bool = True,
        skip_frames: int = 0,
        resize: Optional[Tuple[int, int]] = None,
    ):
        """Generator that yields FrameResult for each processed frame.

        Args:
            source: Camera index (0, 1, ...) or path to a video file.
            display: If True, show annotated frames in a window.
            skip_frames: Process every N-th frame (0 = every frame).
            resize: Optional (width, height) to resize frames for faster
                    processing.

        Yields:
            FrameResult for each processed frame.
        """
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")

        frame_idx = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_idx += 1
                if skip_frames > 0 and frame_idx % (skip_frames + 1) != 0:
                    continue

                if resize is not None:
                    frame = cv2.resize(frame, resize)

                result = self.process_image(frame)

                if display:
                    annotated = self.annotate_frame(frame, result)
                    cv2.imshow("Face Recognition", annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break

                yield result

        finally:
            cap.release()
            if display:
                cv2.destroyAllWindows()

    # ------------------------------------------------------------------
    # Annotation / visualisation
    # ------------------------------------------------------------------

    @staticmethod
    def annotate_frame(frame: np.ndarray, result: FrameResult) -> np.ndarray:
        """Draw bounding boxes and identity labels onto a frame.

        Args:
            frame: BGR image.
            result: Pipeline output for that frame.

        Returns:
            Annotated BGR image (copy).
        """
        annotated = frame.copy()

        for face in result.faces:
            x1, y1, x2, y2 = face.bbox
            label = face.identity or "mosheng"
            conf = face.confidence

            # Colour: green for known, red for mosheng
            colour = (0, 255, 0) if face.identity else (0, 0, 255)

            # Bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), colour, 2)

            # Label background
            text = f"{label} ({conf:.2f})"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 4, y1), colour, -1)
            cv2.putText(
                annotated, text, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
            )

            # Landmarks
            if face.landmark is not None:
                for pt in face.landmark:
                    px, py = int(pt[0]), int(pt[1])
                    cv2.circle(annotated, (px, py), 2, (255, 0, 0), -1)

        # FPS info
        fps_text = f"{result.elapsed_ms:.0f} ms"
        cv2.putText(
            annotated, fps_text, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2,
        )

        return annotated

    # ------------------------------------------------------------------
    # Feature extraction (post-processing)
    # ------------------------------------------------------------------

    def extract_features(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """Post-processing: extract embeddings for all faces without matching.

        Useful when you only want the feature vectors (e.g. for clustering,
        export to another system, or building a database).

        Args:
            image: BGR image.

        Returns:
            Dict mapping "face_0", "face_1", ... → (512,) embedding.
        """
        aligned = self.detector.extract_faces(image)
        embeddings = self.recognizer.embed(aligned)
        return {f"face_{i}": emb for i, emb in enumerate(embeddings)}

    def identify_known(
        self,
        embedding: np.ndarray,
        database: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[Optional[str], float]:
        """Post-processing: check whether a single embedding belongs to a
        known person.

        Args:
            embedding: (512,) embedding vector.
            database: Override database; uses the pipeline's database if None.

        Returns:
            (identity_label or None, confidence).
        """
        db = database or {
            label: np.mean(embs, axis=0)
            for label, embs in self.database._db.items()
        }
        return self.recognizer.match(embedding, db)[:2]
