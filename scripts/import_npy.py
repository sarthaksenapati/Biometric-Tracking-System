"""Imports faces from an old embeddings_db/ folder. The old files are not changed.

    python -m scripts.import_npy              show what would be imported
    python -m scripts.import_npy --apply

Only faces can be imported. Old body and gait data came from different models and
cannot be compared with the current ones, so register those again.
"""

import argparse
import re
from pathlib import Path

import numpy as np

from storage.db import Database


def parse(filename: str) -> tuple[str, str] | None:
    """'Person_1_face.npy' -> ('Person_1', 'face')"""
    m = re.fullmatch(r"(.+)_(face|body|gait)\.npy", filename)
    return (m[1], m[2]) if m else None


def main(argv=None, db: Database | None = None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", default="embeddings_db", type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    db = db or Database()

    for path in sorted(args.folder.glob("*.npy")):
        parsed = parse(path.name)
        if not parsed:
            print(f"skip    {path.name}: unrecognised name")
            continue
        name, modality = parsed
        if modality != "face":
            print(f"skip    {path.name}: register {modality} again")
            continue
        data = np.load(path, allow_pickle=False)
        if data.shape[-1] != 512:
            print(f"skip    {path.name}: {data.shape[-1]} values, expected 512")
            continue
        if re.fullmatch(r"Person_\d+", name):
            name = f"Imported {name.replace('_', ' ')}"
        if args.apply:
            try:
                db.save_embeddings(name, {"face": data}, must_be_new=True)
            except ValueError as e:
                print(f"skip    {path.name}: {e}")
                continue
        print(f"{'import ' if args.apply else 'would import'} {path.name} as '{name}'")


if __name__ == "__main__":
    main()
