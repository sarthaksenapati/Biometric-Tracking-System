"""Gait Energy Image: the average of size-normalised body outlines."""

import cv2
import numpy as np

HEIGHT, WIDTH = 128, 64


class GaitModel:
    @staticmethod
    def silhouette(mask: np.ndarray | None) -> np.ndarray | None:
        """Scale an outline to a fixed height and centre it, so distance from the
        camera and position in the frame do not affect the result."""
        if mask is None or not mask.any():
            return None
        rows = np.flatnonzero(mask.any(axis=1))
        body = mask[rows[0]:rows[-1] + 1].astype(np.uint8)
        if body.shape[0] < 40:
            return None
        width = max(1, round(body.shape[1] * HEIGHT / body.shape[0]))
        body = cv2.resize(body, (width, HEIGHT), interpolation=cv2.INTER_NEAREST)

        centre = int(round(np.nonzero(body)[1].mean()))
        padded = np.pad(body, ((0, 0), (WIDTH, WIDTH)))
        start = centre + WIDTH - WIDTH // 2
        return padded[:, start:start + WIDTH].astype(np.float32)

    def get_embedding(self, silhouettes: list) -> np.ndarray | None:
        silhouettes = [s for s in silhouettes if s is not None]
        if not silhouettes:
            return None
        gei = np.mean(silhouettes, axis=0).flatten()
        norm = np.linalg.norm(gei)
        return (gei / norm).astype(np.float32) if norm > 1e-8 else None
