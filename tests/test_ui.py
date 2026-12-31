import numpy as np

import dashboard_ui as ui
from core import overlay

T = 1_000_000.0


def seen(ts, person="Asha", location="Gate", known=1):
    return {"ts": T + ts, "person": person, "location": location, "known": known,
            "source": "face", "confidence": .7, "upper": "blue", "lower": None}


def test_visits_join_until_someone_leaves_or_moves():
    v = ui.visits([seen(20), seen(0), seen(10), seen(200), seen(205, location="Hall")])
    assert [(x["location"], x["start"] - T, x["end"] - T) for x in v] == [
        ("Gate", 0, 30), ("Gate", 200, 205), ("Hall", 205, 215)]


def test_names_cannot_inject_html():
    bad = "<img src=x onerror=alert(1)>"
    rows = [seen(0, person=bad, location=bad)]
    for html in (ui.timeline(rows, T - 60, T + 60, [bad]), ui.sightings_table(rows)):
        assert "<img" not in html and "&lt;img" in html


def test_headline_says_who_is_where():
    def state(*people):
        return {"written_at": T, "active_people": [
            {"name": n, "location": "Gate", "known": k, "last_seen": T - ago}
            for n, k, ago in people]}
    assert ui.headline(None, True)[0] == "The tracker has not run yet"
    assert ui.headline(state(), True, T)[0] == "The tracker is stopped"
    assert ui.headline(state(("Asha", True, 1)), False, T)[0] == "Asha is at Gate"
    assert ui.headline(state(("Asha", True, 90)), False, T) == (
        "Nobody in view", "Last seen: Asha at Gate, 1 min ago.")
    assert ui.headline(state(("Asha", True, 1), ("Person_2", False, 1)), False, T) == (
        "Asha and Person_2 are in view", "Asha at Gate, Person_2 at Gate.")


def test_video_panels_keep_shape_and_survive_boxes_off_the_edge():
    frame = np.full((480, 640, 3), 90, np.uint8)
    people = [{"bbox": b, "name": n, "known": k, "track_id": 1} for b, n, k in (
        ((0, 0, 639, 479), "Asha " * 30, True), ((600, 440, 700, 500), "Person_2", False),
        ((-20, -20, 30, 30), "Unknown", False))]
    assert overlay.camera_panel(frame, people, "Gate", 960, 720).shape == (720, 960, 3)
    assert overlay.offline_panel("Gate", 640, 480).shape == (480, 640, 3)
    assert (frame == 90).all()          # the camera's own frame is not drawn on
