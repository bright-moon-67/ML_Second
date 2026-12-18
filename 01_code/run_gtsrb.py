"""Paired supervised, PseudoLabel and FlexMatch trials. No test-time selection."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from prepare_gtsrb import OUT, PLAN


STEPS = {2: 320, 43: 1600}
METHODS = {2: ["CNN", "FlexMatch", "PseudoLabel"], 43: ["CNN", "FlexMatch"]}
B, MU, THRESHOLD, DECAY = 32, 2, 0.95, 0.98
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def network(n):
    modules = []
    for a, b in [(3, 24), (24, 48), (48, 64)]:
        modules.extend([nn.Conv2d(a, b, 3, padding=1, bias=False),
                        nn.BatchNorm2d(b), nn.ReLU(inplace=True), nn.MaxPool2d(2)])
    return nn.Sequential(*modules, nn.Flatten(), nn.Linear(1024, n))


def images(a):
    # Per-image contrast normalization requires no dataset statistics.
    x = torch.as_tensor(a, device=DEVICE).permute(0, 3, 1, 2).float()
    return ((x - x.mean((1, 2, 3), keepdim=True)) /
            x.std((1, 2, 3), keepdim=True).clamp_min(20)).contiguous()


def get_split(folder, seed, k, n, train_size):
    with (folder / "labels.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["seed"]) == seed and int(r["rank_in_class"]) <= k]
    labeled = np.array([int(r["index"]) for r in rows])
    assert len(np.unique(labeled)) == len(labeled) == n * k
    unlabeled = np.setdiff1d(np.arange(train_size), labeled)
    return labeled, unlabeled, len({r["image"].split("_")[0] for r in rows})


def batches(n, steps, size, rng):
    # Within each pass, never repeat an unlabeled image. Carry the tail over.
    indices = []
    assert n >= 2 * size
    while len(indices) * n < steps * size:
        order = rng.permutation(n)
        tail = (len(indices) * n) % size
        if tail:
            # Do not assign two potentially different pseudo-labels to one
            # position when a batch crosses the boundary between two passes.
            repeated = np.isin(order[:size-tail], indices[-1][-tail:])
            src = np.flatnonzero(repeated)
            if len(src):
                dst = size + np.flatnonzero(~np.isin(order[size:], indices[-1][-tail:]))[:len(src)]
                order[src], order[dst] = order[dst], order[src]
        indices.append(order)
    return np.concatenate(indices)[:steps * size].reshape(steps, size)


def augment(x, p, grid, strong=False):
    # Grid coordinates use pixel centres. Reflection padding preserves the border.
    shift = (p[:, None, None, :2] * 5).floor() - 2
    g = grid + shift / 16
    if strong:
        theta = (p[:, 2] - 0.5) * (np.pi * 24 / 180)
        c, s = theta.cos(), theta.sin()
        rotation = torch.stack([c, -s, s, c], 1).view(-1, 2, 2)
        g = g + (p[:, None, None, 3:5] - 0.5) * 0.32
        g = torch.bmm(g.view(len(x), -1, 2), rotation).view_as(g)
    y = F.grid_sample(x, g, padding_mode="reflection", align_corners=False)
    if strong:
        distance = (grid - (p[:, None, None, 5:7] * 2 - 1)).abs().amax(dim=-1)
        half = (0.14 + 0.20 * p[:, 7]) * (p[:, 8] < 0.5)
        y = y * (distance >= half[:, None, None]).unsqueeze(1)
    return y


def train(n, method, seed, steps, lx, ly, ux, full_passes=False):
    if method not in ("CNN", "PseudoLabel", "FlexMatch", "Fixed95", "AcceptAll"):
        raise ValueError(method)
    torch.manual_seed(seed)
    model = network(n)
    init_hash = hashlib.sha256(b"".join(t.numpy().tobytes() for t in model.state_dict().values())).hexdigest()
    model.to(DEVICE).train()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    state = [v for v in model.state_dict().values() if v.is_floating_point()]
    ema = [v.clone() for v in state]
    rng = np.random.RandomState(1000 + seed)
    t = lambda a: torch.as_tensor(a, device=DEVICE)
    if full_passes:
        assert method == "CNN" and steps * B >= len(lx)
        order = batches(len(lx), steps, B, rng)
        assert len(np.unique(order)) == len(lx)
        ids = t(order.astype(np.int64))
        # Use a separate stream so the first 1600 updates of both full-label
        # schedules consume exactly the same images and augmentation parameters.
        rng = np.random.RandomState(2000 + seed)
    else:
        ids = t(rng.randint(len(lx), size=(steps, B)).astype(np.int64))
    params = t(rng.rand(steps, B, 2).astype("float32"))
    axis = (torch.arange(32, device=DEVICE) - 15.5) / 16
    grid = torch.stack([axis.repeat(32, 1), axis[:, None].repeat(1, 32)], -1)[None]
    u = MU * B
    if method != "CNN":
        ui = t(batches(len(ux), steps, u, rng).astype(np.int64))
        up = t(rng.rand(steps, u, 11).astype("float32"))
        # n denotes unknown. Curriculum follows the local LAMDA-SSL FlexMatch code.
        selected = torch.full((len(ux),), n, dtype=torch.long, device=DEVICE)
        ones = torch.ones_like(selected, dtype=torch.float32)
    hist = torch.zeros(steps, 3 + n, device=DEVICE)
    for i in range(steps):
        j = ids[i]
        x = augment(lx[j], params[i], grid)
        y = ly[j]
        opt.zero_grad(set_to_none=True)
        if method == "CNN":
            sup = F.cross_entropy(model(x), y)
            loss = sup
        else:
            idx = ui[i]
            raw = ux[idx]
            if method in ("FlexMatch", "Fixed95", "AcceptAll"):
                weak = augment(raw, up[i, :, :2], grid)
                strong = augment(raw, up[i, :, 2:], grid, True)
                logits = model(torch.cat([x, weak, strong]))
                lb, w, student = logits.split([B, u, u])
                conf, target = w.detach().softmax(1).max(1)
                counts = ones.new_zeros(n + 1).scatter_add_(0, selected, ones)
                mx = counts.max()
                status = counts[:n] / mx
                status = torch.where(mx == len(ux), torch.zeros_like(status), status)
                level = status[target]
                mask = conf >= THRESHOLD * level / (2.0 - level)
                if method == "Fixed95":
                    mask = conf >= THRESHOLD
                elif method == "AcceptAll":
                    mask = torch.ones_like(mask)
                selected[idx] = torch.where(conf >= THRESHOLD, target, selected[idx])
                weight = 1.
            else:
                lb = model(x)
                # Keep labeled running statistics for this single-view baseline.
                bn = [layer for layer in model if isinstance(layer, nn.BatchNorm2d)]
                for layer in bn:
                    layer.track_running_stats = False
                student = model(raw)
                for layer in bn:
                    layer.track_running_stats = True
                conf, target = student.detach().softmax(1).max(1)
                mask = conf >= THRESHOLD
                weight = min(1., i / (0.4 * steps))
            sup = F.cross_entropy(lb, y)
            unsup = (F.cross_entropy(student, target, reduction="none") * mask).mean()
            loss = sup + weight * unsup
            hist[i, 1] = unsup.detach()
            hist[i, 2] = mask.float().mean()
            hist[i, 3:].scatter_add_(0, target, mask.float())
        hist[i, 0] = sup.detach()
        loss.backward()
        opt.step()
        with torch.no_grad():
            for a, b in zip(ema, state):
                a.lerp_(b, 1 - DECAY)
    with torch.no_grad():
        for a, b in zip(ema, state):
            b.copy_(a)
    hist = hist.cpu().numpy()
    if not np.isfinite(hist).all():
        raise RuntimeError("Non-finite loss")
    return model.eval(), hist, init_hash


def evaluate(model, test_x, test_y, n):
    with torch.no_grad():
        scores = torch.cat([model(images(x)).softmax(1).cpu() for x in np.array_split(test_x, (len(test_x)+127)//128)]).numpy()
    assert np.isfinite(scores).all()
    pred = scores.argmax(1)
    mat = np.bincount(test_y * n + pred, minlength=n*n).reshape(n, n)
    acc = mat.trace() / mat.sum()
    f1 = np.mean(2 * mat.diagonal() / (mat.sum(0) + mat.sum(1)))
    return pred, scores.max(1), mat, float(acc), float(f1)


def run(n, smoke, only):
    folder = OUT / str(n)
    with np.load(folder / "images.npz") as data:
        train_x, train_y = data["train"], data["train_y"]
        if not smoke:
            test_x, test_y = data["test"], data["test_y"]
    audit = json.loads((folder / "audit.json").read_text())
    classes = np.array(audit["classes"])
    budgets, seeds = PLAN[n]
    steps = 30 if smoke else STEPS[n]
    for seed in range(1 if smoke else seeds):
        for k in (budgets[:1] if smoke else budgets):
            l, u, tracks = get_split(folder, seed, k, n, len(train_x))
            assert np.all(np.bincount(train_y[l]) == k)
            for method in METHODS[n]:
                if only and method != only:
                    continue
                dest = folder / "runs" / "k{:02d}_s{}_{}".format(k, seed, method)
                done = dest / "metrics.json"
                if not smoke and done.exists():
                    continue
                print("Start", n, k, seed, method, steps, flush=True)
                lx = images(train_x[l])
                ly = torch.as_tensor(train_y[l], device=DEVICE)
                ux = None if method == "CNN" else images(train_x[u])
                tic = time.monotonic()
                model, history, init = train(n, method, seed, steps, lx, ly, ux)
                elapsed = time.monotonic() - tic
                del ux
                if smoke:
                    print("Train only", elapsed, history[-5:, :3].mean(0), flush=True)
                    continue
                save_trial(dest, model, history, init, elapsed, test_x, test_y, classes,
                           n, k, seed, method, steps, l, u, tracks, audit)


def save_trial(dest, model, history, init, elapsed, test_x, test_y, classes,
               n, k, seed, method, steps, l, u, tracks, audit, **extra):
    done = dest / "metrics.json"
    pred, conf, mat, acc, mf1 = evaluate(model, test_x, test_y, n)
    dest.mkdir(exist_ok=True, parents=True)
    torch.save(model.cpu().state_dict(), dest / "model.pt")
    np.savetxt(dest / "history.csv", history, delimiter=",", fmt="%.7g", comments="",
               header="supervised,unsupervised,acceptance," + ",".join("accepted_"+str(c) for c in classes))
    np.savetxt(dest / "confusion.csv", mat, delimiter=",", fmt="%d")
    np.savetxt(dest / "predictions.csv", np.column_stack([np.arange(len(pred)), classes[test_y], classes[pred], conf]),
               fmt=["%d", "%d", "%d", "%.8f"], delimiter=",", comments="",
               header="test_index,true_class_id,predicted_class_id,confidence")
    result = dict(n=n, k=k, seed=seed, method=method, steps=steps, train_seconds=elapsed,
                  labeled=len(l), unlabeled_used_pool=0 if method == "CNN" else len(u),
                  labeled_tracks=tracks, test=len(pred), accuracy=acc, macro_f1=mf1,
                  balanced_accuracy=float(np.mean(mat.diagonal()/mat.sum(1))),
                  acceptance=float(history[:, 2].mean()) if method != "CNN" else None,
                  init_sha256=init, split_sha256=hashlib.sha256(l.astype("<i8").tobytes()).hexdigest(),
                  manifest_sha256=audit["manifest_sha256"], torch=torch.__version__, device=DEVICE)
    result.update(extra)
    tmp = dest / "metrics.tmp"
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(done)
    print("Done", dest.name, "seconds %.2f acc %.4f F1 %.4f" % (elapsed, acc, mf1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="30 train-only updates, no output files")
    parser.add_argument("--task", type=int, choices=[2, 43])
    parser.add_argument("--method", choices=METHODS[2])
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    print(torch.__version__, DEVICE, flush=True)
    for task in ([args.task] if args.task else [2, 43]):
        run(task, args.smoke, args.method)
