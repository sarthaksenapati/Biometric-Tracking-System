"""Weighted fusion of per-modality similarity scores."""

from utils.config import GALLERY_FUSION_WEIGHTS


class FusionEngine:
    def __init__(self, weights: dict | None = None):
        self.weights = dict(weights or GALLERY_FUSION_WEIGHTS)

    def compute_final_score(self, **scores) -> tuple[float, bool]:
        """Takes face=, body= and gait= scores, None for any that are missing.

        Returns (score, trusted). Weights are rescaled over what is available.
        The result is trusted only if a face took part: body and gait alone do not
        separate people reliably enough to name someone.
        """
        present = {k: v for k, v in scores.items() if v is not None}
        total = sum(self.weights[k] for k in present)
        if not total:
            return 0.0, False
        # A negative face score only means the view was unusable. Letting it count
        # would drag down a good body match.
        if "face" in present:
            present["face"] = max(0.0, present["face"])
        score = sum(self.weights[k] * v for k, v in present.items()) / total
        return float(score), "face" in present
