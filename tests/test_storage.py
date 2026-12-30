import time

import numpy as np
import pytest

from conftest import vector
from scripts import import_npy
from storage.db import Database
from utils import admin_controls


def test_embeddings_round_trip_and_are_visible_to_another_connection(db):
    stack = np.stack([vector(1), vector(2)])
    before = db.gallery_version()
    db.save_embeddings("Asha", {"face": stack})
    other = Database(db.path)
    assert np.allclose(other.load_gallery()["Asha"]["face"], stack)
    assert other.gallery_version() > before


def test_embeddings_from_another_model_are_ignored(db):
    db.save_embeddings("Asha", {"body": vector(1)}, models={"body": "resnet50"})
    assert db.load_gallery() == {}


def test_names_are_unique_and_validated(db):
    db.save_embeddings("Asha", {"face": vector(1)})
    with pytest.raises(ValueError):
        db.save_embeddings("asha", {"face": vector(2)}, must_be_new=True)
    for bad in ("", "  ", "Unknown", "Person_4", "x" * 81):
        with pytest.raises(ValueError):
            db.save_embeddings(bad, {"face": vector(1)})


def test_failed_save_leaves_nothing_behind(db):
    with pytest.raises(KeyError):
        db.save_embeddings("Asha", {"face": vector(1), "voice": vector(2)})
    assert db.list_persons() == []


def test_last_seen_is_the_latest_sighting(db):
    now = time.time()
    db.add_sighting("Asha", True, 0, "Gate", .9, "face", ts=now - 60)
    db.add_sighting("Asha", True, 1, "Library", .8, "face", ts=now)
    db.add_sighting("Asha", True, 0, "Hall", .7, "face", ts=now - 30)
    assert [r["location"] for r in db.last_seen()] == ["Library"]
    assert [r["location"] for r in db.sightings()] == ["Library", "Hall", "Gate"]


def test_sightings_filters(db):
    db.add_sighting("Asha", True, 0, "Gate", .9, "face", "red", "blue")
    db.add_sighting("Ravi", True, 0, "Gate", .9, "face", "red", "black")
    assert [r["person"] for r in db.sightings(upper="red", lower="black")] == ["Ravi"]
    assert len(db.sightings(person="ASHA")) == 1
    assert db.sightings(location="Hall") == []


def test_prune_keeps_seven_days(db):
    now = time.time()
    db.add_sighting("Old", True, 0, "Gate", 1, "face", ts=now - 8 * 86400)
    db.add_sighting("New", True, 0, "Gate", 1, "face", ts=now - 6 * 86400)
    db.prune()
    assert [r["person"] for r in db.sightings()] == ["New"]


def test_rename_and_delete_cover_history(db):
    db.save_embeddings("Asha", {"face": vector(1)})
    db.add_sighting("Asha", True, 0, "Gate", 1, "face")
    db.add_handoff("Asha", "Gate", "Hall", 5)
    db.rename_person("Asha", "Asha K")
    assert db.sightings(person="Asha K") and db.handoffs()[0]["person"] == "Asha K"
    db.delete_person("Asha K")
    assert (db.load_gallery(), db.sightings(), db.handoffs()) == ({}, [], [])
    with pytest.raises(ValueError):
        db.delete_person("Asha K")


def test_unanswered_command_is_withdrawn(db):
    cmd = db.send_command("name", label="Person_1", name="Asha")
    assert db.wait_for_command(cmd, timeout=0.2) is None
    assert db.pending_commands() == []


def test_import_understands_underscored_names(db, tmp_path, capsys):
    assert import_npy.parse("Person_1_face.npy") == ("Person_1", "face")
    folder = tmp_path / "old"
    folder.mkdir()
    np.save(folder / "Person_1_face.npy", np.stack([vector(1)] * 3))
    np.save(folder / "Person_1_body.npy", np.zeros((12, 2048), np.float32))
    import_npy.main([str(folder)], db)
    assert db.load_gallery() == {}                      # preview only
    import_npy.main([str(folder), "--apply"], db)
    assert list(db.load_gallery()["Imported Person 1"]) == ["face"]
    assert len(list(folder.iterdir())) == 2             # originals kept


def test_admin_commands(db, capsys):
    db.save_embeddings("Asha", {"face": vector(1)})
    assert admin_controls.main(["rename", "Asha", "Asha K"], db) == 0
    assert admin_controls.main(["rename", "Nobody", "X"], db) == 1
    assert admin_controls.main(["list"], db) == 0
    assert "Asha K" in capsys.readouterr().out
    assert admin_controls.main(["delete", "Asha K"], db) == 0
