"""Build track-disjoint GTSRB caches and reproducible, nested label budgets."""
import csv
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "03_results"
PLAN = {2: ([1, 5, 10, 30, 60], 5), 43: ([5, 15, 30, 60], 3)}


def read_image(item):
    path, class_id = item
    raw = path.read_bytes()
    with Image.open(io.BytesIO(raw)) as im:
        x = np.array(im.convert("RGB").resize((32, 32), Image.BILINEAR))
    return (path.parent.name + "/" + path.name, class_id, path.stem.split("_")[0],
            hashlib.sha256(raw).hexdigest(), x)


def read_split(folder):
    files = []
    for label_file in sorted(folder.glob("*/GT-*.csv")):
        with label_file.open(encoding="utf-8-sig", newline="") as src:
            for row in csv.DictReader(src, delimiter=";"):
                c = int(row["ClassId"])
                assert int(label_file.parent.name) == c
                files.append((label_file.parent / row["Filename"], c))
    assert len(files) == len(set(p for p, _ in files)) == len(list(folder.glob("*/*.ppm")))
    with ThreadPoolExecutor(16) as pool:
        return list(pool.map(read_image, files))


def prepare(n):
    root, = (ROOT / "00_dataset").glob("*-{}分类/GTSRB".format(n))
    out = OUT / str(n)
    out.mkdir(exist_ok=True, parents=True)
    test = read_split(root / "Test")
    train = read_split(root / "Train")
    test_hash = {r[3] for r in test}
    matches = [r for r in train if r[3] in test_hash]
    excluded = {r[1:3] for r in matches}
    pool = [r for r in train if r[1:3] not in excluded]
    assert not test_hash.intersection(r[3] for r in pool)
    classes = sorted(set(r[1] for r in pool))
    assert classes == ([0, 23] if n == 2 else list(range(n)))
    assert (len(pool), len(test)) == ((510, 210) if n == 2 else (26640, 12569))
    audit = dict(train_raw=len(train), test=len(test), matched_images=len(matches),
                 excluded_tracks=len(excluded), train_clean=len(pool), overlap_after=0,
                 train_tracks=len({r[1:3] for r in pool}), test_tracks=len({r[1:3] for r in test}),
                 classes=classes)
    print(n, audit, flush=True)
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "index", "image", "class_id", "track", "sha256"])
        for name, rows in [("train", pool), ("test", test),
                           ("excluded", [r for r in train if r[1:3] in excluded])]:
            for i, r in enumerate(rows):
                w.writerow([name, i] + list(r[:4]))
    data = {}
    for name, rows in [("train", pool), ("test", test)]:
        data[name] = np.stack([r[4] for r in rows])
        data[name + "_y"] = np.array([classes.index(r[1]) for r in rows], dtype=np.int64)
    np.savez(out / "images.npz", **data)
    budgets, seeds = PLAN[n]
    with (out / "labels.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "rank_in_class", "index", "class_id", "image"])
        for seed in range(seeds):
            rng = np.random.RandomState(seed)
            for i, c in enumerate(classes):
                order = rng.permutation(np.flatnonzero(data["train_y"] == i))
                assert len(order) >= max(budgets)
                for rank, j in enumerate(order[:max(budgets)], 1):
                    w.writerow([seed, rank, j, c, pool[j][0]])
    audit["manifest_sha256"] = hashlib.sha256((out / "manifest.csv").read_bytes()).hexdigest()
    (out / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


if __name__ == "__main__":
    for n in PLAN:
        prepare(n)
