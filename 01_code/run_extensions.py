"""Four controlled extensions of the original GTSRB experiments."""
import argparse
import csv
import hashlib
import json
import time
from collections import defaultdict

import numpy as np
import torch

from run_gtsrb import B, OUT, PLAN, STEPS, DEVICE, get_split, images, save_trial, train

EXT = OUT / "extensions"
FRAMES = (2, 8, 14, 20, 26)


def diversity(rows, seed):
    index = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        frame = int(r["image"].split("_")[-1].split(".")[0])
        index[int(r["class_id"])][r["track"]][frame] = int(r["index"])
    rng = np.random.RandomState(seed)
    concentrated, spread = [], []
    for c in (0, 23):
        selected = rng.permutation(sorted(index[c]))[:5]
        anchor = rng.choice(selected)
        for frame, track in zip(FRAMES, rng.permutation(selected)):
            concentrated.append(index[c][anchor][frame])
            spread.append(index[c][track][frame])
    return {"single": np.array(concentrated), "spread": np.array(spread)}


def schedules(n, rows):
    budgets, seeds = PLAN[n]
    full = np.arange(len(rows))
    for seed in range(seeds):
        if n == 2:
            for group, ids in diversity(rows, seed).items():
                for m in ("CNN", "FlexMatch"):
                    yield group, seed, 5, m, STEPS[n], ids
        for k in budgets:
            ids, _, _ = get_split(OUT / str(n), seed, k, n, len(rows))
            for m in (["Fixed95", "AcceptAll"] + (["PseudoLabel"] if n == 43 else [])):
                yield "random", seed, k, m, STEPS[n], ids
        yield "full", seed, None, "CNN", STEPS[n], full
    if n == 43:
        assert len(rows) * 20 % B == 0
        for seed in range(seeds):
            yield "full20", seed, None, "CNN", len(rows)*20//B, full


def path_for(n, group, seed, k, method):
    return EXT / str(n) / "{}_k{}_s{}_{}".format(group, k if k else "all", seed, method)


def load_rows(n):
    with (OUT / str(n) / "manifest.csv").open() as f:
        return [r for r in csv.DictReader(f) if r["split"] == "train"]


def run(n, group_filter):
    root = OUT / str(n)
    rows = load_rows(n)
    audit = json.loads((root / "audit.json").read_text())
    assert hashlib.sha256((root / "manifest.csv").read_bytes()).hexdigest() == audit["manifest_sha256"]
    classes = np.array(audit["classes"])
    with np.load(root / "images.npz") as data:
        tx, ty, vx, vy = (data[x] for x in ("train", "train_y", "test", "test_y"))
    assert np.array_equal(classes[ty], [int(r["class_id"]) for r in rows])
    for group, seed, k, method, steps, l in schedules(n, rows):
        if group_filter and group != group_filter:
            continue
        dest = path_for(n, group, seed, k, method)
        u = np.setdiff1d(np.arange(len(rows)), l)
        tracks = len({rows[j]["image"].split("_")[0] for j in l})
        full = group.startswith("full")
        if full:
            assert not len(u) and tracks == audit["train_tracks"]
        else:
            assert np.all(np.bincount(ty[l]) == k)
        ref = root / "runs" / "k{:02d}_s{}_FlexMatch".format(k or 60, seed)
        base = json.loads((ref / "metrics.json").read_text())
        assert base["manifest_sha256"] == audit["manifest_sha256"]
        split_hash = hashlib.sha256(l.astype("<i8").tobytes()).hexdigest()
        if group == "random":
            assert split_hash == base["split_sha256"] and base["steps"] == steps
        done = dest / "metrics.json"
        if done.exists():
            old = json.loads(done.read_text())
            assert old["split_sha256"] == split_hash and old["steps"] == steps
            continue
        print("Start", n, dest.name, steps, flush=True)
        dest.mkdir(parents=True, exist_ok=True)
        with (dest / "labeled.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["index", "class_id", "image"])
            writer.writerows((j, rows[j]["class_id"], rows[j]["image"]) for j in l)
        lx = images(tx[l])
        ly = torch.as_tensor(ty[l], device=DEVICE)
        ux = images(tx[u]) if method != "CNN" else None
        start = time.monotonic()
        model, history, init = train(n, method, seed, steps, lx, ly, ux, full_passes=full)
        elapsed = time.monotonic() - start
        del lx, ly, ux
        assert init == base["init_sha256"]
        save_trial(dest, model, history, init, elapsed, vx, vy, classes, n, k, seed,
                   method, steps, l, u, tracks, audit, group=group)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, choices=[2, 43])
    ap.add_argument("--group", choices=["random", "single", "spread", "full", "full20"])
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    print(DEVICE, torch.__version__, flush=True)
    for n in ([args.task] if args.task else [2, 43]):
        run(n, args.group)
