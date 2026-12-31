"""The tracking logic, driven by fake models and a controlled clock."""

import types

import numpy as np
import pytest

from conftest import near, vector
from core import multi_tracker
from core.camera import CameraReader
from core.enroller import Enroller
from core.multi_tracker import Models, MultiCameraTracker

FRAME = np.full((240, 320, 3), 120, np.uint8)


class FakeDetector:
    def __init__(self):
        self.ids = [1]

    def detect(self, frame):
        return [{"bbox": (10, 10, 90, 210), "track_id": i, "confidence": .9,
                 "mask": np.ones((200, 80), bool)} for i in self.ids]


class FakeEmbedder:
    available = True
    value = None

    def get_embedding(self, crop):
        return self.value


class Clock:
    now = 1_000_000.0

    def time(self):
        return self.now


@pytest.fixture
def world(db, monkeypatch):
    clock = Clock()
    for module in ("multi_tracker", "enroller", "identity_cache", "identity_manager"):
        monkeypatch.setattr(f"core.{module}.time",
                            types.SimpleNamespace(time=clock.time, sleep=lambda s: None))
    monkeypatch.setattr(db, "prune", lambda: None)
    gait = types.SimpleNamespace(silhouette=lambda m: None, get_embedding=lambda s: None)
    models = Models({0: FakeDetector(), 1: FakeDetector()}, FakeEmbedder(), FakeEmbedder(), gait)
    t = MultiCameraTracker({0: "a", 1: "b"}, {0: "Gate", 1: "Hall"}, db, models)

    def see(cam=0, face=None, body=None, times=3):
        models.face.value, models.body.value = face, body
        for _ in range(times):
            clock.now += 2.1
            result = t.process_frame(FRAME, cam)
        return result[0]
    return types.SimpleNamespace(t=t, db=db, clock=clock, see=see, models=models)


def test_known_person_is_identified_and_saved(world):
    world.db.save_embeddings("Asha", {"face": vector(1)})
    world.t.matcher.refresh()
    r = world.see(face=near(vector(1)))
    assert (r["name"], r["known"], r["source"]) == ("Asha", True, "face")
    assert world.db.sightings()[0]["person"] == "Asha"


def test_track_id_zero_is_valid(world):
    world.models.detectors[0].ids = [0]
    world.see(face=vector(1))
    assert (0, 0) in world.t.tracks


def test_unconfirmed_detection_is_not_identified(world):
    world.models.detectors[0].ids = [None]
    assert world.see(face=vector(1))["name"] == "Unknown"
    assert world.t.tracks == {} and world.db.sightings() == []


def test_name_survives_turning_away_but_not_a_different_face(world):
    world.db.save_embeddings("Asha", {"face": vector(1)})
    world.t.matcher.refresh()
    world.see(face=vector(1), times=7)
    r = world.see(face=None, times=5)
    assert (r["name"], r["source"]) == ("Asha", "track")
    assert world.see(face=vector(2), times=12)["name"].startswith("Person_")


def test_moving_between_cameras_is_a_handoff(world):
    world.db.save_embeddings("Asha", {"face": vector(1)})
    world.t.matcher.refresh()
    world.see(0, face=vector(1), body=vector(5))
    r = world.see(1, face=None, body=near(vector(5)))       # recognised from behind
    assert (r["name"], r["source"]) == ("Asha", "recent")
    move = world.db.handoffs()[0]
    assert (move["from_loc"], move["to_loc"]) == ("Gate", "Hall")


def test_overlapping_cameras_do_not_cause_repeated_moves(world):
    world.db.save_embeddings("Asha", {"face": vector(1)})
    world.t.matcher.refresh()
    for _ in range(10):
        world.see(0, face=vector(1), times=1)
        world.see(1, face=vector(1), times=1)
    assert len(world.db.handoffs()) == 1
    world.clock.now += 20
    world.see(0, face=vector(1), times=1)       # later, walks back
    assert len(world.db.handoffs()) == 2


def test_same_track_id_on_two_cameras_is_two_people(world):
    a = world.see(0, face=vector(1), times=6)["name"]
    b = world.see(1, face=vector(2), times=6)["name"]
    assert {a, b} == {"Person_1", "Person_2"}


def test_naming_an_unknown_person(world):
    label = world.see(face=vector(1), times=6)["name"]
    assert world.db.list_persons() == []            # nothing saved before naming
    cmd = world.db.send_command("name", label=label, name="  Asha   K ")
    world.t.tick()
    assert world.db.wait_for_command(cmd).startswith("OK")
    assert world.db.sightings()[0]["person"] == "Asha K"
    assert world.see(face=near(vector(1)))["name"] == "Asha K"
    assert [p["name"] for p in world.t.people.active()] == ["Asha K"]


def test_no_new_person_without_a_face(world):
    """A hand held up to the camera can be detected as a person."""
    r = world.see(face=None, body=vector(5), times=20)
    assert (r["name"], r["known"]) == ("Unknown", False)
    assert world.t.enroller.summary() == [] and world.db.sightings() == []
    label = world.see(face=vector(1), body=vector(5), times=6)["name"]
    assert label == "Person_1"
    world.models.detectors[0].ids = [2]         # seen again from behind
    assert world.see(face=None, body=near(vector(5)))["name"] == label


def test_passing_bad_view_does_not_create_a_person(world):
    world.see(face=vector(1), times=2)                  # too few readings
    world.see(face=vector(2), times=2)                  # and these do not agree with them
    assert world.t.enroller.summary() == []


def test_poor_view_of_an_enrolled_person_is_not_a_new_person(world):
    world.db.save_embeddings("Asha", {"face": vector(1)})
    world.t.matcher.refresh()
    poor = 0.33 * vector(1) + 0.94 * vector(7)          # too weak to name, too close to be new
    assert world.see(face=poor, times=10)["name"] == "Unknown"
    assert world.t.enroller.summary() == []
    assert world.see(face=vector(1), times=6)["name"] == "Asha"
    world.models.detectors[0].ids = [2]
    assert world.see(face=vector(2), times=6)["name"] == "Person_1"      # a real stranger


def test_one_odd_colour_reading_is_outvoted(world, monkeypatch):
    readings = iter([("blue", None), ("blue", "black"), ("grey", None), ("blue", None)])
    monkeypatch.setattr(multi_tracker, "clothing_colours", lambda c, m: next(readings))
    world.see(face=vector(1), times=3)
    assert world.t.tracks[(0, 1)].colours == ("blue", "black")
    world.see(face=vector(1), times=1)
    assert world.t.tracks[(0, 1)].colours == ("blue", "black")


def test_bad_commands_are_reported(world):
    for action, args in (("name", {"label": "Person_99", "name": "X"}), ("name", {}),
                         ("explode", {})):
        cmd = world.db.send_command(action, **args)
        world.t.tick()
        assert world.db.wait_for_command(cmd).startswith("Error")


def test_erased_person_disappears_from_running_tracker(world):
    world.db.save_embeddings("Asha", {"face": vector(1)})
    world.t.matcher.refresh()
    world.see(face=vector(1), body=vector(5))
    world.db.delete_person("Asha")
    world.t.tick()
    assert world.t.people.active() == [] and world.db.sightings() == []
    assert world.see(face=None, body=vector(5))["name"] != "Asha"


def test_old_tracks_are_dropped(world):
    world.see(face=vector(1))
    world.clock.now += 60
    world.t.tick()
    assert world.t.tracks == {} and world.t.enroller._tracks == {}


def test_enroller_groups_by_face_and_keeps_numbers_unique(db):
    def watch(enroller, key, face):
        return [enroller.observe(key, face, None) for _ in range(3)][-1]
    e = Enroller(db)
    first = watch(e, (0, 1), vector(1))
    assert e.observe((1, 7), near(vector(1)), None) == first
    second = watch(e, (0, 1), vector(2))                    # track jumped to someone else
    assert (first, second) == ("Person_1", "Person_2")
    assert watch(Enroller(db), (0, 1), vector(3)) == "Person_3"     # after a restart
    e._people[first]["face"] = e._people[first]["face"][:2]
    with pytest.raises(ValueError):
        e.name(first, "Asha")                               # only two samples


def test_camera_gives_each_frame_once_and_goes_offline(monkeypatch):
    cam = CameraReader(0, 0, "Gate")
    assert cam.get_new(0) is None and not cam.online
    clock = Clock()
    monkeypatch.setattr("core.camera.time", clock)
    cam._frame, cam._seq, cam._frame_ts = FRAME, 1, clock.now
    seq, _ = cam.get_new(0)
    assert cam.online and cam.get_new(seq) is None          # frozen: no repeats
    clock.now += 10
    assert not cam.online


def test_one_bad_frame_does_not_stop_the_tracker(world, monkeypatch):
    monkeypatch.setattr(world.t, "process_frame", lambda f, c: 1 / 0)
    cam = world.t.cameras[0]
    cam._frame, cam._seq = FRAME, 1
    assert world.t._step(display=False) is True
    assert multi_tracker.metrics.FRAME_ERRORS.labels("0")._value.get() >= 1
