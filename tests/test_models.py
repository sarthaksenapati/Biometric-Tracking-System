"""Model code that can be checked without downloading weights."""

import numpy as np
import pytest

from models.gait_model import GaitModel


def outline(x, y, scale=1):
    mask = np.zeros((400, 400), bool)
    mask[y:y + 100 * scale, x:x + 30 * scale] = True
    return mask


def test_silhouette_ignores_position_and_distance():
    near, far = GaitModel.silhouette(outline(200, 50, 2)), GaitModel.silhouette(outline(20, 200))
    assert near.shape == (128, 64)
    assert np.abs(near - far).mean() < 0.03
    assert GaitModel.silhouette(np.zeros((100, 50), bool)) is None
    assert GaitModel.silhouette(None) is None


def test_gait_embedding_is_normalised():
    s = GaitModel.silhouette(outline(50, 50))
    assert np.linalg.norm(GaitModel().get_embedding([s, None, s])) == pytest.approx(1, abs=1e-3)
    assert GaitModel().get_embedding([None]) is None


def test_missing_body_weights_turn_matching_off(tmp_path):
    reid = pytest.importorskip("models.reid_model")
    model = reid.ReIDModel(tmp_path / "none.pth")
    assert not model.available
    assert model.get_embedding(np.zeros((200, 100, 3), np.uint8)) is None


def test_wrong_body_weights_are_rejected(tmp_path):
    torch = pytest.importorskip("torch")
    reid = pytest.importorskip("models.reid_model")
    torch.save({"layer.weight": torch.zeros(1)}, tmp_path / "wrong.pth")
    with pytest.raises(RuntimeError, match="does not match"):
        reid.ReIDModel(tmp_path / "wrong.pth")
