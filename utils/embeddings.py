"""Helpers used by the registration and recognition scripts."""

from storage.db import Database


def save_embedding(person_id, embedding, modality="face"):
    """embedding: (dim,) for one vector, or (N, dim) for several samples."""
    db = Database()
    db.save_embeddings(person_id, {modality: embedding})
    print(f"[EMBEDDINGS] Saved {modality} for '{person_id}' in {db.path}")


def load_all_embeddings(modality="face"):
    return {name: data[modality]
            for name, data in Database().load_gallery().items() if modality in data}
