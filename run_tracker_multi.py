"""Runs the tracker for every camera in config.py.

    python run_tracker_multi.py                 live video window, ESC to quit
    python run_tracker_multi.py --headless      no window, Ctrl+C to quit
"""

import argparse
import logging

from prometheus_client import start_http_server

from utils.config import METRICS_HOST, METRICS_PORT


def main(sources=None, locations=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--headless", action="store_true", help="do not open a video window")
    parser.add_argument("--duration", type=float, help="stop after this many seconds")
    if sources is None:
        parser.add_argument("--source", action="append", metavar="SRC",
                            help="webcam number, URL or video file, instead of config.py "
                                 "(repeat for more cameras)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")

    if sources is None and args.source:
        sources = {i: int(s) if s.isdigit() else s for i, s in enumerate(args.source)}
        locations = {i: f"Camera {i}" for i in sources}
    elif sources is None:
        try:
            from config import CAMERA_LOCATIONS, CAMERA_SOURCES
        except ModuleNotFoundError:
            parser.error("config.py not found. Copy config.example.py to config.py first.")
        sources, locations = CAMERA_SOURCES, CAMERA_LOCATIONS

    from core.multi_tracker import MultiCameraTracker
    start_http_server(METRICS_PORT, addr=METRICS_HOST)
    logging.info("Metrics on http://%s:%s/metrics", METRICS_HOST, METRICS_PORT)
    MultiCameraTracker(sources, locations).run(display=not args.headless,
                                               duration=args.duration)


if __name__ == "__main__":
    main()
