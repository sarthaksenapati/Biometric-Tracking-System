import json
import re
from pathlib import Path

import pytest
import yaml
from prometheus_client import REGISTRY

from monitoring import metrics
from monitoring.alerts import AlertManager

OBS = Path(__file__).parent.parent / "observability"


def test_alert_opens_once_and_resolves(db):
    a = AlertManager(db)
    for _ in range(3):
        a.set("camera_offline:0", True, "Camera 0 is offline")
    assert len(db.alerts()) == 1
    AlertManager(db).set("camera_offline:0", True, "still offline")     # after a restart
    assert len(db.alerts()) == 1
    a.set("camera_offline:0", False, "Camera 0 is back online")
    assert db.alerts(open_only=True) == [] and db.alerts()[0]["resolved_at"]
    a.set("camera_offline:0", True, "Camera 0 is offline")              # a new incident
    assert len(db.alerts()) == 2


def test_webhook_only_on_change(db, monkeypatch):
    monkeypatch.setenv("ALERT_WEBHOOK_URL", "http://example.invalid")
    sent = []
    monkeypatch.setattr(AlertManager, "_post", lambda self, text: sent.append(text))
    monkeypatch.setattr("monitoring.alerts.threading.Thread",
                        lambda target, args, daemon: type("T", (), {
                            "start": lambda self: target(*args)})())
    a = AlertManager(db)
    for active in (False, True, True, False, False):
        a.set("k", active, "m")
    assert sent == ["[ERROR] m", "[RESOLVED] m"]


def test_every_dashboard_query_uses_a_real_metric():
    metrics.init([0])
    with metrics.model_load("face"):        # set when models load, not by init()
        pass
    names = {s.name for m in REGISTRY.collect() for s in m.samples}
    dashboard = json.loads((OBS / "grafana/dashboards/overview.json").read_text())
    source = yaml.safe_load(
        (OBS / "grafana/provisioning/datasources/prometheus.yml").read_text())
    uid = source["datasources"][0]["uid"]
    for panel in dashboard["panels"]:
        for target in panel["targets"]:
            assert target["datasource"]["uid"] == uid
            for metric in re.findall(r"biometric_\w+", target["expr"]):
                assert metric in names, metric


def test_prometheus_scrapes_the_tracker_port():
    from utils.config import METRICS_PORT
    config = yaml.safe_load((OBS / "prometheus.yml").read_text())
    targets = {j["job_name"]: j["static_configs"][0]["targets"][0]
               for j in config["scrape_configs"]}
    assert targets["tracker"].endswith(f":{METRICS_PORT}")


@pytest.mark.parametrize("name", ["biometric_camera_up", "biometric_fps"])
def test_series_exist_before_any_event(name):
    metrics.init([7])
    assert REGISTRY.get_sample_value(name, {"cam_id": "7"}) == 0
