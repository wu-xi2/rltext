"""Face detection using MTCNN."""

from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from facenet_pytorch import MTCNN


class FaceDetector:
    """MTCNN-based face detector.

    Detects faces in images and returns bounding boxes, facial landmarks,
    and cropped/aligned face images ready for recognition.
    """

    def __init__(
        self,
        device: Optional[str] = None,
        min_face_size: int = 40,
        thresholds: Tuple[float, float, float] = (0.6, 0.7, 0.7),
        keep_all: bool = True,
    ):
        """Initialise the MTCNN face detector.

        Args:
            device: 'cpu', 'cuda', 'mps', or None for auto-detect.
            min_face_size: Minimum face size in pixels.
            thresholds: MTCNN stage thresholds (P-Net, R-Net, O-Net).
            keep_all: If True, return all detected faces; otherwise the largest.
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else
                                  "mps" if torch.backends.mps.is_available() else
                                  "cpu")
        self.mtcnn = MTCNN(
            device=self.device,
            min_face_size=min_face_size,
            thresholds=thresholds,
            keep_all=keep_all,
            post_process=False,  # we handle normalisation ourselves
        )

    def detect_faces(
        self, image: np.ndarray
    ) -> Tuple[List[np.ndarray], List[np.ndarray], Optional[np.ndarray]]:
        """Detect faces in an image.

        Args:
            image: BGR image as numpy array (H, W, 3), as read by OpenCV.

        Returns:
            Tuple of (face_images, boxes, landmarks):
                face_images: List of cropped face images as numpy arrays (H, W, 3).
                boxes: List of bounding boxes [x1, y1, x2, y2] as float arrays.
                landmarks: (N, 5, 2) array of facial landmarks or None.
        """
        # Convert BGR → RGB for PIL / MTCNN
        rgb = image[..., ::-1].copy()
        pil_image = Image.fromarray(rgb)

        # MTCNN returns boxes and probabilities; we also get landmarks
        boxes, probs, landmarks = self.mtcnn.detect(pil_image, landmarks=True)

        if boxes is None:
            return [], [], None

        face_images: List[np.ndarray] = []
        for box in boxes:
            x1, y1, x2, y2 = box.astype(int)
            # Clamp to image bounds
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
            face_crop = image[y1:y2, x1:x2]
            face_images.append(face_crop)

        return face_images, [b for b in boxes], landmarks

    def extract_faces(
        self, image: np.ndarray
    ) -> List[torch.Tensor]:
        """Detect and return aligned face tensors ready for embedding.

        Uses MTCNN's built-in alignment (5-point landmark → affine warp).

        Args:
            image: BGR image as numpy array (H, W, 3).

        Returns:
            List of face tensors, each shape (3, 160, 160), pixel range [0, 1].
        """
        rgb = image[..., ::-1].copy()
        pil_image = Image.fromarray(rgb)

        # mtcnn.__call__ detects + crops + aligns
        faces = self.mtcnn(pil_image)

        if faces is None:
            return []

        # mtcnn returns a single tensor if keep_all=False, else stacked
        if faces.ndim == 3:
            faces = faces.unsqueeze(0)
        return [faces[i] for i in range(faces.shape[0])]
