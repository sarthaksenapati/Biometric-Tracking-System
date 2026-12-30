import numpy as np
import pytest

from storage.db import Database


@pytest.fixture
def db(tmp_path):
    return Database(tmp_path / "test.db")


def vector(seed, dim=512):
    v = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def near(v, seed=99, noise=0.02):
    """A slightly different view of the same person."""
    out = v + np.random.default_rng(seed).normal(size=v.shape).astype(np.float32) * noise
    return out / np.linalg.norm(out)
