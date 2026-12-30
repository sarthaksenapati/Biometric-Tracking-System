"""Measures recognition accuracy.

    python -m scripts.evaluate                 faces from the public LFW dataset
    python -m scripts.evaluate --full          all of LFW's 6000 pairs (slow)
    python -m scripts.evaluate --folder DIR    your own photos: DIR/<person>/*.jpg

LFW is downloaded on first use (about 230 MB). Two things are measured:

  Verification     are two photos the same person, at each threshold?
  Identification   the tracker's real matcher: some people are enrolled, then it is
                   shown new photos of them and photos of strangers.

With --folder, body matching is measured too, if the weights are installed.
"""

import argparse
import random
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from core.matcher import Matcher
from storage.db import Database
from utils.config import MATCH_THRESHOLD

ENROL_PHOTOS = 3


def lfw_root() -> Path:
    from sklearn.datasets import fetch_lfw_pairs, get_data_home
    # Loading it at a tiny size downloads and unpacks the originals, which are then
    # read one at a time. Loading them all at full size would need about 9 GB.
    fetch_lfw_pairs(subset="test", resize=0.1)
    return Path(get_data_home()) / "lfw_home"


def lfw_pairs(root: Path, per_fold: int) -> list[tuple[Path, Path, bool]]:
    def photo(name, number):
        return root / "lfw_funneled" / name / f"{name}_{int(number):04d}.jpg"
    pairs = []
    rows = [line.split("\t") for line in (root / "pairs.txt").read_text().splitlines()[1:]]
    for fold in range(10):
        block = rows[fold * 600:(fold + 1) * 600]
        for r in block[:per_fold // 2] + block[300:300 + per_fold // 2]:
            if len(r) == 3:
                pairs.append((photo(r[0], r[1]), photo(r[0], r[2]), True))
            else:
                pairs.append((photo(r[0], r[1]), photo(r[2], r[3]), False))
    return pairs


def verification(pairs, embed):
    same, different, no_face = [], [], 0
    for a, b, is_same in pairs:
        ea, eb = embed(a), embed(b)
        if ea is None or eb is None:
            no_face += 1
            continue
        (same if is_same else different).append(float(ea @ eb))
    same, different = np.array(same), np.array(different)
    print(f"\nVerification: {len(same)} same-person and {len(different)} different-person "
          f"pairs ({no_face} more skipped: no face found)")
    print("  threshold   same person missed   strangers accepted")
    grid = np.arange(0.10, 0.651, 0.05)
    for t in grid:
        note = "   <- MATCH_THRESHOLD" if abs(t - MATCH_THRESHOLD) < 1e-6 else ""
        print(f"     {t:.2f}         {np.mean(same < t):6.1%}               "
              f"{np.mean(different >= t):6.2%}{note}")
    fine = np.arange(0, 1, 0.005)
    accuracy = [(np.sum(same >= t) + np.sum(different < t)) / (len(same) + len(different))
                for t in fine]
    best = int(np.argmax(accuracy))
    print(f"  Best accuracy on these pairs: {accuracy[best]:.1%} at threshold {fine[best]:.2f}")


def identification(people: dict[str, list[Path]], strangers: list[Path], embed, embed_body=None):
    with tempfile.TemporaryDirectory() as tmp:
        db = Database(Path(tmp) / "eval.db")
        probes = []
        for name, photos in people.items():
            samples = {"face": [e for e in map(embed, photos[:ENROL_PHOTOS]) if e is not None]}
            if embed_body:
                samples["body"] = [e for e in map(embed_body, photos[:ENROL_PHOTOS])
                                   if e is not None]
            if samples["face"]:
                db.save_embeddings(name, {k: np.stack(v) for k, v in samples.items() if v})
                probes += [(name, p) for p in photos[ENROL_PHOTOS:]]
        matcher = Matcher(db)

        def ask(photo):
            face = embed(photo)
            if face is None:
                return None
            return matcher.identify(face, embed_body(photo) if embed_body else None)[0]

        known = Counter()
        for name, photo in probes:
            answer = ask(photo)
            known["no face" if answer is None else "correct" if answer == name else
                  "unknown" if answer == "Unknown" else "wrong"] += 1
        unknown = Counter("no face" if a is None else "rejected" if a == "Unknown" else
                          "accepted" for a in map(ask, strangers))

    def share(counter, key):
        total = sum(counter.values())
        return f"{counter[key]}/{total} ({counter[key] / total:.1%})" if total else "none tested"
    print(f"\nIdentification: {len(matcher.gallery)} people enrolled with up to "
          f"{ENROL_PHOTOS} photos each, threshold {matcher.threshold:.2f}")
    print(f"  Enrolled people named correctly   {share(known, 'correct')}")
    print(f"  Enrolled people named wrongly     {share(known, 'wrong')}")
    print(f"  Enrolled people left unknown      {share(known, 'unknown')}")
    print(f"  Enrolled people, no face found    {share(known, 'no face')}")
    print(f"  Strangers given someone's name    {share(unknown, 'accepted')}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--enrolled", type=int, default=10, help="people to enrol from LFW")
    args = parser.parse_args()
    rng = random.Random(0)

    from models.face_model import FaceRecognizer
    face_model = FaceRecognizer()
    cache = {}

    def embed(path):
        if path not in cache:
            cache[path] = face_model.get_embedding(cv2.imread(str(path)))
        return cache[path]

    if args.folder:
        people = {d.name: sorted(p for p in d.iterdir()
                                 if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
                  for d in sorted(args.folder.iterdir()) if d.is_dir()}
        names = [n for n, photos in people.items() if len(photos) > ENROL_PHOTOS]
        if not names:
            parser.error(f"needs people with more than {ENROL_PHOTOS} photos each")
        from models.reid_model import ReIDModel
        body = ReIDModel()
        embed_body = (lambda p: body.get_embedding(cv2.imread(str(p)))) if body.available else None
        others = [p for n in people if n not in names for p in people[n]]
        # Without separate strangers, leave each person out in turn.
        if others:
            identification({n: people[n] for n in names}, others, embed, embed_body)
        else:
            for out in names:
                print(f"\n--- {out} treated as a stranger ---")
                identification({n: people[n] for n in names if n != out}, people[out],
                               embed, embed_body)
        return

    root = lfw_root()
    verification(lfw_pairs(root, 600 if args.full else 60), embed)
    folders = {d.name: sorted(d.glob("*.jpg"))
               for d in sorted((root / "lfw_funneled").iterdir()) if d.is_dir()}
    many = [n for n, p in folders.items() if len(p) >= ENROL_PHOTOS + 5]
    chosen = rng.sample(many, args.enrolled)
    singles = [p[0] for n, p in folders.items() if len(p) == 1]
    identification({n: folders[n][:ENROL_PHOTOS + 5] for n in chosen},
                   rng.sample(singles, 2000 if args.full else 200), embed)


if __name__ == "__main__":
    main()
