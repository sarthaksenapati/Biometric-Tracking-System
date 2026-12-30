import pytest
from fastapi.testclient import TestClient

from backend import app as api
from conftest import vector


@pytest.fixture
def client(db, monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    api.app.dependency_overrides[api.get_db] = lambda: db
    yield TestClient(api.app, headers={"X-API-Key": "secret"})
    api.app.dependency_overrides.clear()


PRIVATE = ["/live", "/alerts", "/people", "/sightings"]


@pytest.mark.parametrize("path", PRIVATE)
def test_private_endpoints_need_the_key(client, path):
    assert client.get(path, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get(path, headers={"X-API-Key": "é".encode()}).status_code == 401


@pytest.mark.parametrize("path", PRIVATE)
def test_without_a_key_other_computers_are_refused(client, monkeypatch, path):
    monkeypatch.delenv("API_KEY")
    assert client.get(path).status_code == 403      # test client is not localhost


def test_health_reports_the_real_tracker_state(client, db, monkeypatch):
    assert client.get("/health/live").status_code == 200
    r = client.get("/health/ready")
    assert (r.status_code, r.json()["checks"]["tracker"]) == (503, "never started")
    db.set_live_state({"cameras": []})
    assert client.get("/health/ready").status_code == 200
    monkeypatch.setattr(api, "TRACKER_STALE_S", -1)
    r = client.get("/health/ready")
    assert (r.status_code, r.json()["checks"]["tracker"]) == (503, "not reporting")


def test_data_endpoints(client, db):
    db.save_embeddings("Asha", {"face": vector(1)})
    db.add_sighting("Asha", True, 0, "Gate", .9, "face", "red", "blue")
    db.open_alert("k", "Camera 0 is offline", "error")
    assert client.get("/live").status_code == 503
    assert client.get("/people").json()[0]["modalities"] == ["face"]
    assert len(client.get("/sightings", params={"upper": "red"}).json()) == 1
    assert client.get("/sightings", params={"upper": "green"}).json() == []
    assert client.get("/sightings", params={"hours": 0}).status_code == 422
    assert client.get("/alerts").json()[0]["message"] == "Camera 0 is offline"


def test_image_search_rejects_bad_input(client, monkeypatch):
    monkeypatch.setattr(api, "get_face_model", lambda: None)
    assert client.post("/search/image", content=b"junk").status_code == 400
    monkeypatch.setattr(api, "MAX_IMAGE_BYTES", 10)
    assert client.post("/search/image", content=b"x" * 11).status_code == 413


def test_metrics_are_exposed(client):
    client.get("/health/live")
    assert "http_request" in client.get("/metrics").text
