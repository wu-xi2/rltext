"""Face recognition using FaceNet (InceptionResnetV1) embeddings."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1


class FaceRecognizer:
    """FaceNet-based face recognizer.

    Computes L2-normalised embeddings for face images and matches them
    against a database of known faces using cosine similarity.
    """

    def __init__(
        self,
        device: Optional[str] = None,
        threshold: float = 0.93,
        margin: float = 0.0,
    ):
        """Initialise the FaceNet model.

        Args:
            device: 'cpu', 'cuda', 'mps', or None for auto-detect.
            threshold: Cosine-similarity threshold for a positive match.
                       Range [-1, 1]; higher = stricter.  0.6 is a sensible
                       default for vggface2-trained InceptionResnetV1.
            margin: Minimum gap between best and second-best identity score
                    to accept a match.  Prevents flickering when identities
                    have similar embeddings.
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else
                                  "mps" if torch.backends.mps.is_available() else
                                  "cpu")
        self.threshold = threshold
        self.margin = margin

        self.model = InceptionResnetV1(
            pretrained="vggface2",
            device=self.device,
        ).eval()

    @torch.no_grad()
    def embed(self, face_tensors: List[torch.Tensor]) -> np.ndarray:
        """Compute L2-normalised embedding vectors for face tensors.

        Args:
            face_tensors: List of tensors, each (3, 160, 160), range [0, 1].

        Returns:
            Array of shape (N, 512) — one 512-d embedding per face.
        """
        if not face_tensors:
            return np.empty((0, 512), dtype=np.float32)

        stacked = torch.stack(face_tensors).to(self.device)
        embeddings = self.model(stacked)          # (N, 512)
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        return embeddings.cpu().numpy()

    @torch.no_grad()
    def embed_single(self, face_tensor: torch.Tensor) -> np.ndarray:
        """Convenience: compute embedding for a single face tensor.

        Returns:
            Array of shape (512,).
        """
        emb = self.embed([face_tensor])
        return emb[0]

    def match(
        self,
        query_embedding: np.ndarray,
        database: Dict[str, np.ndarray],
    ) -> Tuple[Optional[str], float, Dict[str, float]]:
        """Match a query embedding against a database of known faces.

        Args:
            query_embedding: (512,) embedding vector.
            database: Mapping from identity label → (512,) embedding.

        Returns:
            Tuple of (best_match_label, best_score, all_scores).
                best_match_label is None if no match exceeds the threshold.
        """
        if not database:
            return None, 0.0, {}

        scores: Dict[str, float] = {}
        best_label: Optional[str] = None
        best_score = -1.0

        for label, ref_emb in database.items():
            # Cosine similarity between two L2-normalised vectors
            sim = float(np.dot(query_embedding, ref_emb))
            scores[label] = sim
            if sim > best_score:
                best_score = sim
                best_label = label

        if best_score < self.threshold:
            best_label = None

        return best_label, best_score, scores

    def match_against_all(
        self,
        query_embedding: np.ndarray,
        database: Dict[str, List[np.ndarray]],
    ) -> Tuple[Optional[str], float, Dict[str, float]]:
        """Match when each known person has multiple reference embeddings.

        Averages all reference embeddings for each identity, then performs
        a standard cosine-similarity match.

        Args:
            query_embedding: (512,) embedding vector.
            database: Mapping from identity → list of (512,) embeddings.

        Returns:
            (best_label, best_score, all_scores).
        """
        # Average embeddings per identity → single vector
        flattened: Dict[str, np.ndarray] = {}
        for label, ref_list in database.items():
            flattened[label] = np.mean(ref_list, axis=0)
            flattened[label] /= np.linalg.norm(flattened[label]) + 1e-8
        return self.match(query_embedding, flattened)
