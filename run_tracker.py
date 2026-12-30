"""Runs the tracker on the built-in webcam only."""

from run_tracker_multi import main
from utils.config import CAMERA_ID

if __name__ == "__main__":
    main({0: CAMERA_ID}, {0: "Webcam"})
