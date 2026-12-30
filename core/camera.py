"""One background thread per camera, always holding the newest frame."""

import logging
import os
import threading
import time

import cv2

from utils.config import CAMERA_RETRY_S, CAMERA_STALE_S

log = logging.getLogger(__name__)


class CameraReader(threading.Thread):
    """This thread alone opens, reads and reconnects its camera, so a capture is
    never released while another thread is reading from it."""

    def __init__(self, cam_id, source, location):
        super().__init__(daemon=True, name=f"camera-{cam_id}")
        self.cam_id, self.source, self.location = cam_id, source, location
        self._lock = threading.Lock()
        self._halt = threading.Event()      # Thread already uses the name _stop
        self._frame, self._seq, self._frame_ts = None, 0, 0.0

    def _open(self):
        if isinstance(self.source, str):
            return cv2.VideoCapture(self.source, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 3000,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000])
        return cv2.VideoCapture(self.source)

    def run(self):
        while not self._halt.is_set():
            cap = self._open()
            # Play files at normal speed; live sources set their own pace.
            is_file = isinstance(self.source, str) and os.path.exists(self.source)
            delay = 1 / (cap.get(cv2.CAP_PROP_FPS) or 25) if is_file else 0
            while cap.isOpened() and not self._halt.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                with self._lock:
                    self._frame, self._frame_ts = frame, time.time()
                    self._seq += 1
                if delay:
                    self._halt.wait(delay)
            cap.release()
            log.debug("Camera %s: no frames, retrying", self.cam_id)
            self._halt.wait(CAMERA_RETRY_S)

    @property
    def online(self) -> bool:
        return time.time() - self._frame_ts < CAMERA_STALE_S

    def get_new(self, after_seq: int):
        """(seq, frame) if there is a frame newer than after_seq, otherwise None.
        A frozen camera therefore cannot produce repeated sightings."""
        with self._lock:
            if self._frame is None or self._seq <= after_seq:
                return None
            return self._seq, self._frame

    def stop(self):
        self._halt.set()
