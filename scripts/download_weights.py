"""Downloads the detection and body-matching weights into weights/.

    python -m scripts.download_weights
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

from utils.config import MODEL_PATH, REID_WEIGHTS

# OSNet x1.0 trained on MSMT17, from the deep-person-reid model zoo:
# https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO
FILES = {
    MODEL_PATH: (
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-seg.pt",
        "a7cd8f929e1903d78a12a48efecab430209f18dc46cb96c3599a5980c63c423c"),
    REID_WEIGHTS: (
        "gdrive:1IosIFlLiulGIjwW3H8uMRmx3MzPwf86x",
        "48df972f72887b95cf3b43b3a07c3a7d2398381aea0f9cae64a7ef11d512b727"),
}


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    failed = 0
    for target, (source, expected) in FILES.items():
        path = Path(target)
        if path.exists() and checksum(path) == expected:
            print(f"OK       {path.name} (already there)")
            continue
        path.parent.mkdir(exist_ok=True)
        part = path.with_suffix(".part")
        try:
            if source.startswith("gdrive:"):
                import gdown
                gdown.download(id=source.removeprefix("gdrive:"), output=str(part), quiet=True)
            else:
                urllib.request.urlretrieve(source, part)
            if checksum(part) != expected:
                raise ValueError("checksum does not match")
            part.replace(path)
            print(f"OK       {path.name}")
        except Exception as e:
            part.unlink(missing_ok=True)
            print(f"FAILED   {path.name}: {e}")
            failed = 1
    return failed


if __name__ == "__main__":
    sys.exit(main())
