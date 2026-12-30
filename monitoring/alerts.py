"""Alerts that open once, stay open while the problem lasts, then resolve."""

import json
import logging
import os
import threading
import urllib.request

from monitoring import metrics
from storage.db import Database

log = logging.getLogger(__name__)


class AlertManager:
    """Set ALERT_WEBHOOK_URL to also post to Slack or Discord."""

    def __init__(self, db: Database):
        self.db = db
        self.webhook = os.environ.get("ALERT_WEBHOOK_URL")
        self._count()

    def _count(self):
        metrics.OPEN_ALERTS.set(len(self.db.alerts(open_only=True)))

    def set(self, key: str, active: bool, message: str, severity: str = "error"):
        """Report the current state of a condition. Repeating it is harmless."""
        if active:
            changed = self.db.open_alert(key, message, severity)
            text = f"[{severity.upper()}] {message}"
        else:
            changed = self.db.close_alert(key)
            text = f"[RESOLVED] {message}"
        if changed:
            log.warning(text)
            self._count()
            if self.webhook:
                threading.Thread(target=self._post, args=(text,), daemon=True).start()

    def _post(self, text):
        try:
            # Slack reads "text" and Discord reads "content".
            request = urllib.request.Request(
                self.webhook, json.dumps({"text": text, "content": text}).encode(),
                {"Content-Type": "application/json", "User-Agent": "biometric-tracker"})
            urllib.request.urlopen(request, timeout=5).close()
        except Exception as e:
            log.error("Could not send alert to webhook: %s", type(e).__name__)
