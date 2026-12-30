# Copy this file to config.py and fill in your values. config.py is not committed.

DROIDCAM_IP   = "192.168.x.x"   # your DroidCam IP
DROIDCAM_PORT = 4747

# A source is a webcam index, a stream URL, or a path to a video file.
CAMERA_SOURCES = {
    0: 0,                                              # built-in webcam
    1: f"http://{DROIDCAM_IP}:{DROIDCAM_PORT}/video",  # DroidCam
}

CAMERA_LOCATIONS = {
    0: "Main Entrance",
    1: "Hallway",
}
