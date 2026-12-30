import cv2
import numpy as np
import pytest

from conftest import near, vector
from core.appearance import clothing_colours, clothing_histogram
from core.fusion_engine import FusionEngine
from core.identity_cache import IdentityCache
from core.matcher import Matcher
from core.search import search_by_image
from utils.similarity import cosine_similarity, find_best_match


def test_cosine_uses_closest_sample_and_rejects_mismatched_sizes():
    a, b = vector(1), vector(2)
    assert cosine_similarity(a, np.stack([b, a])) == pytest.approx(1, abs=1e-5)
    assert cosine_similarity(a, vector(1, dim=2048)) is None
    assert cosine_similarity(a, np.zeros(512)) is None
    assert find_best_match(a, {"x": b, "y": a})[0] == "y"


def test_fusion():
    f = FusionEngine({"face": .6, "body": .4, "gait": 0.0})
    assert f.compute_final_score(face=1.0, body=.5) == (pytest.approx(.8), True)
    assert f.compute_final_score(face=.7) == (pytest.approx(.7), True)
    assert f.compute_final_score(body=.9)[1] is False
    assert f.compute_final_score(face=-.5, body=1.0)[0] == pytest.approx(.4)
    assert f.compute_final_score() == (0.0, False)


def test_matcher_identifies_and_rejects(db):
    asha, ravi = vector(1), vector(2)
    db.save_embeddings("Asha", {"face": asha})
    db.save_embeddings("Ravi", {"face": ravi})
    m = Matcher(db)
    assert m.identify(near(asha))[0] == "Asha"
    assert m.identify(vector(3))[0] == "Unknown"
    assert m.identify(None, vector(4))[0] == "Unknown"          # never without a face
    between = (asha + ravi) / np.linalg.norm(asha + ravi)
    assert m.identify(between)[0] == "Unknown"                  # too close to call


def test_matcher_sees_new_people_without_restart(db):
    m = Matcher(db)
    assert m.refresh() is False
    db.save_embeddings("Asha", {"face": vector(1)})
    assert m.refresh() is True
    assert m.identify(vector(1))[0] == "Asha"


def test_cache_needs_real_evidence(monkeypatch):
    cache = IdentityCache()
    face, body, gait, cloth = vector(1), vector(2), vector(3), vector(4, 96)
    cache.deposit("NoFace", None, body, gait, cloth)
    assert cache.query(None, body, gait, cloth) == (None, 0.0)
    cache.deposit("Asha", face, body, gait, cloth)
    assert cache.query(None, near(body), gait, cloth)[0] == "Asha"
    # Same outline and clothes, different body: must not be enough.
    assert cache.query(None, vector(9), gait, cloth)[0] is None
    assert cache.query(None, None, gait, cloth)[0] is None
    # A different face must overrule matching clothes and body.
    assert cache.query(vector(8), body, gait, cloth)[0] is None
    monkeypatch.setattr("core.identity_cache.CACHE_MAX_AGE_S", -1)
    assert cache.query(face, body, gait, cloth)[0] is None


@pytest.mark.parametrize("bgr,name", [
    ((0, 0, 200), "red"), ((200, 60, 20), "blue"), ((40, 160, 40), "green"),
    ((250, 250, 250), "white"), ((15, 15, 15), "black"), ((128, 128, 128), "grey"),
    ((0, 220, 240), "yellow"), ((20, 60, 100), "brown")])
def test_colour_names(bgr, name):
    person = np.zeros((200, 80, 3), np.uint8)
    person[:100] = bgr
    person[100:] = (15, 15, 15)
    assert clothing_colours(person) == (name, "black")


def test_colours_ignore_background_and_missing_legs():
    crop = np.full((200, 80, 3), (0, 200, 0), np.uint8)     # green background
    mask = np.zeros((200, 80), bool)
    mask[:, 25:50] = True
    crop[mask] = (0, 0, 200)                                # red person
    assert clothing_colours(crop, mask) == ("red", "red")
    assert clothing_colours(crop) != ("red", "red")
    assert clothing_colours(np.full((100, 100, 3), 200, np.uint8))[1] is None
    assert clothing_histogram(crop, mask).shape == (96,)


def test_search_by_image(db):
    class Face:
        result = vector(1)

        def get_embedding(self, img):
            return self.result
    db.save_embeddings("Asha", {"face": vector(1)})
    db.add_sighting("Asha", True, 0, "Gate", 1, "face")
    photo = cv2.imencode(".png", np.zeros((50, 50, 3), np.uint8))[1].tobytes()
    face = Face()
    found = search_by_image(photo, face, db)
    assert (found["status"], found["person"], len(found["sightings"])) == ("match", "Asha", 1)
    face.result = vector(5)
    assert search_by_image(photo, face, db)["status"] == "no_match"
    face.result = None
    assert search_by_image(photo, face, db)["status"] == "no_face"
    assert search_by_image(b"not an image", face, db)["status"] == "bad_image"
    assert search_by_image(b"", face, db)["status"] == "bad_image"
