"""Independent audit of sample identity, label budgets, predictions and saved weights."""
import csv
import hashlib
import json
from collections import Counter

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from run_gtsrb import DEVICE, METHODS, PLAN, STEPS, OUT, get_split, network, images


def check(n):
    root = OUT / str(n)
    info = json.loads((root / "audit.json").read_text())
    manifest = root / "manifest.csv"
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert info["manifest_sha256"] == digest
    with manifest.open() as f:
        rows = list(csv.DictReader(f))
    by_split = {s: [r for r in rows if r["split"] == s] for s in ("train", "test", "excluded")}
    hashes = {s: {r["sha256"] for r in v} for s, v in by_split.items()}
    assert hashes["excluded"] == hashes["test"] and not hashes["train"] & hashes["test"]
    tr = lambda s: {(r["class_id"], r["track"]) for r in by_split[s]}
    assert not tr("train") & tr("excluded")
    classes = np.array(info["classes"])
    with np.load(root / "images.npz") as data:
        x = data["test"]
        y = np.array([int(r["class_id"]) for r in by_split["test"]])
        assert np.array_equal(classes[data["test_y"]], y)
        pool_y = classes[data["train_y"]]
        assert np.array_equal(pool_y, [int(r["class_id"]) for r in by_split["train"]])
    budgets, seeds = PLAN[n]
    count = 0
    max_diff = 0.
    rejected = 0
    for seed in range(seeds):
        prev = set()
        for k in budgets:
            l, u, tracks = get_split(root, seed, k, n, len(pool_y))
            assert set(l) > prev and not set(u) & set(l) and len(l) + len(u) == len(pool_y)
            assert Counter(pool_y[l]) == {c: k for c in classes}
            prev = set(l)
            inits = set()
            for method in METHODS[n]:
                dest = root / "runs" / "k{:02d}_s{}_{}".format(k, seed, method)
                meta = json.loads((dest / "metrics.json").read_text())
                assert (n, k, seed, method, tracks) == tuple(meta[i] for i in ["n", "k", "seed", "method", "labeled_tracks"])
                assert meta["manifest_sha256"] == digest
                assert meta["split_sha256"] == hashlib.sha256(l.astype("<i8").tobytes()).hexdigest()
                inits.add(meta["init_sha256"])
                history = np.loadtxt(dest / "history.csv", delimiter=",", skiprows=1)
                assert history.shape == (STEPS[n], n+3) and np.isfinite(history).all()
                np.testing.assert_allclose(history[:, 2] * 64, history[:, 3:].sum(1), atol=1e-5)
                if method == "FlexMatch":
                    rejected += int(64 * len(history) - history[:, 3:].sum())
                predictions = np.loadtxt(dest / "predictions.csv", delimiter=",", skiprows=1)
                assert np.array_equal(predictions[:, 0], np.arange(len(y)))
                assert np.array_equal(predictions[:, 1], y)
                pred = predictions[:, 2].astype(int)
                assert np.array_equal(confusion_matrix(y, pred, labels=classes),
                                      np.loadtxt(dest / "confusion.csv", delimiter=","))
                for name, score in [("accuracy", accuracy_score(y, pred)),
                                    ("macro_f1", f1_score(y, pred, average="macro")),
                                    ("balanced_accuracy", balanced_accuracy_score(y, pred))]:
                    assert abs(meta[name] - score) < 1e-12
                model = network(n)
                model.load_state_dict(torch.load(dest / "model.pt", map_location="cpu"))
                model.to(DEVICE).eval()
                with torch.no_grad():
                    scores = torch.cat([model(images(batch)).softmax(1).cpu()
                                        for batch in np.array_split(x, (len(x)+127)//128)]).numpy()
                assert np.array_equal(classes[scores.argmax(1)], pred), dest
                diff = float(np.max(abs(scores.max(1) - predictions[:, 3])))
                assert diff < 0.0001, (dest, diff)
                max_diff = max(max_diff, diff)
                count += 1
            assert len(inits) == 1
        print("Verified", n, "seed", seed, "runs", count, flush=True)
    return dict(runs=count, verified_test_predictions=count*len(y), maximum_confidence_error=max_diff,
                flexmatch_rejected=rejected, flexmatch_exposures=len(budgets)*seeds*STEPS[n]*64,
                test_train_intersection=0, matched_initializations=True, nested_budgets=True,
                all_reloaded_predictions_match=True, independent_sklearn_metrics_match=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    results = {n: check(n) for n in PLAN}
    print(results)
    (OUT / "verification.json").write_text(json.dumps(results, indent=2))
