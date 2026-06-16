"""Known-faces database with JSON persistence."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


class FaceDatabase:
    """Manages a database of known face identities and their embeddings.

    Supports registering new identities from image files, persisting to
    disk as JSON, and querying for matching identities.
    """

    def __init__(self, db_path: Optional[str] = None):
        """Initialise the database, optionally loading from disk.

        Args:
            db_path: Path to a JSON database file.  If it exists it is loaded;
                     otherwise an empty in-memory database is used.
        """
        # { identity_label: [embedding_0, embedding_1, ...] }
        self._db: Dict[str, List[np.ndarray]] = {}
        self._db_path = db_path

        if db_path and os.path.exists(db_path):
            self.load(db_path)

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def add(self, label: str, embedding: np.ndarray) -> None:
        """Register a single embedding for an identity.

        If the identity already exists the new embedding is appended to
        its list (enabling multi-shot recognition).
        """
        emb = embedding.astype(np.float32)
        if label not in self._db:
            self._db[label] = []
        self._db[label].append(emb)

    def add_many(self, label: str, embeddings: List[np.ndarray]) -> None:
        """Register multiple embeddings for an identity at once."""
        for emb in embeddings:
            self.add(label, emb)

    def remove(self, label: str) -> bool:
        """Remove an identity and all its embeddings.  Returns True if found."""
        if label in self._db:
            del self._db[label]
            return True
        return False

    def list_identities(self) -> List[str]:
        """Return all known identity labels."""
        return sorted(self._db.keys())

    def get_embeddings(self, label: str) -> Optional[List[np.ndarray]]:
        """Return all stored embeddings for an identity, or None."""
        return self._db.get(label)

    @property
    def size(self) -> int:
        """Number of identities in the database."""
        return len(self._db)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Serialise the database to a JSON-serialisable dict."""
        data: dict = {}
        for label, embs in self._db.items():
            data[label] = [emb.tolist() for emb in embs]
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "FaceDatabase":
        """Deserialise a FaceDatabase from a dict."""
        db = cls()
        for label, emb_list in data.items():
            db._db[label] = [np.array(emb, dtype=np.float32) for emb in emb_list]
        return db

    def save(self, path: Optional[str] = None) -> str:
        """Persist the database to a JSON file.

        Args:
            path: File path; defaults to the path given at construction.

        Returns:
            The path written to.
        """
        target = path or self._db_path
        if target is None:
            raise ValueError("No path specified for saving.")
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        self._db_path = target
        return target

    def load(self, path: str) -> None:
        """Load identities from a JSON file (merges with in-memory data)."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for label, emb_list in data.items():
            for emb in emb_list:
                self.add(label, np.array(emb, dtype=np.float32))
        self._db_path = path

    # ------------------------------------------------------------------
    # Bulk registration helpers
    # ------------------------------------------------------------------

    def register_from_directory(
        self,
        directory: str,
        detector: "FaceDetector",
        recognizer: "FaceRecognizer",
    ) -> int:
        """Register faces from a directory of images.

        Directory structure expected::

            <directory>/
              alice/
                img1.jpg
                img2.jpg
              bob/
                photo.png
              ...

        Each subdirectory name becomes the identity label.  Every image
        in that subdirectory is scanned for faces, and the first face
        detected in each image is registered.

        Args:
            directory: Path to the top-level directory.
            detector: A FaceDetector instance.
            recognizer: A FaceRecognizer instance.

        Returns:
            Number of identities registered.
        """
        root = Path(directory)
        if not root.is_dir():
            raise NotADirectoryError(f"{directory} is not a directory")

        count = 0
        for person_dir in sorted(root.iterdir()):
            if not person_dir.is_dir():
                continue
            label = person_dir.name
            count += 1

            for img_path in sorted(person_dir.iterdir()):
                if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                    continue

                import cv2

                # Work around OpenCV's non-ASCII path issue on Windows:
                # read raw bytes → imdecode
                try:
                    raw = img_path.read_bytes()
                    image = cv2.imdecode(
                        np.frombuffer(raw, dtype=np.uint8),
                        cv2.IMREAD_COLOR,
                    )
                except Exception:
                    continue
                if image is None:
                    continue

                face_tensors = detector.extract_faces(image)
                if not face_tensors:
                    continue

                embedding = recognizer.embed_single(face_tensors[0])
                self.add(label, embedding)

        return count
