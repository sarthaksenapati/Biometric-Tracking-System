import numpy as np


def cosine_similarity(query, reference) -> float | None:
    """Cosine similarity of a vector against one reference vector, or against the
    closest of several, given as (N, dim). None if they cannot be compared."""
    if query is None or reference is None:
        return None
    q = np.asarray(query, dtype=np.float32).flatten()
    ref = np.atleast_2d(np.asarray(reference, dtype=np.float32))
    if ref.shape[1] != q.shape[0]:
        return None
    norms = np.linalg.norm(ref, axis=1)
    q_norm = np.linalg.norm(q)
    if q_norm < 1e-8 or not (norms > 1e-8).any():
        return None
    ref, norms = ref[norms > 1e-8], norms[norms > 1e-8]
    return float(np.max(ref @ q / (norms * q_norm)))


def find_best_match(query, db: dict, threshold: float = 0.45) -> tuple[str, float]:
    """The best name in {name: embedding}, or 'Unknown' below the threshold."""
    best_name, best_score = "Unknown", 0.0
    for name, reference in db.items():
        score = cosine_similarity(query, reference)
        if score is not None and score > best_score:
            best_name, best_score = name, score
    return (best_name if best_score >= threshold else "Unknown"), best_score
