"""Reconstruct the test predictions of each new run and audit the paired design."""
import argparse
import csv
import hashlib
import json

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from run_extensions import EXT, FRAMES, load_rows, schedules, path_for
from run_gtsrb import B, DEVICE, OUT, PLAN, STEPS, batches, network, images


def verify(n):
    root = OUT / str(n)
    audit = json.loads((root / "audit.json").read_text())
    assert audit["manifest_sha256"] == hashlib.sha256((root / "manifest.csv").read_bytes()).hexdigest()
    rows = load_rows(n)
    with (root / "manifest.csv").open() as f:
        test = [r for r in csv.DictReader(f) if r["split"] == "test"]
    assert not {r["sha256"] for r in test} & {r["sha256"] for r in rows}
    classes = np.array(audit["classes"])
    y = np.array([int(r["class_id"]) for r in test])
    with np.load(root / "images.npz") as data:
        x = data["test"]
        assert np.array_equal(y, classes[data["test_y"]])
    checked, max_err, singles, histograms = 0, 0., {}, {}
    for group, seed, k, method, steps, ids in schedules(n, rows):
        d = path_for(n, group, seed, k, method)
        meta = json.loads((d / "metrics.json").read_text())
        with (d / "labeled.csv").open() as f:
            selected = list(csv.DictReader(f))
        assert [int(r["index"]) for r in selected] == ids.tolist()
        assert len(set(ids)) == meta["labeled"] == len(ids)
        assert all(all(r[key] == rows[j][key] for key in r) for j, r in zip(ids, selected))
        assert meta["manifest_sha256"] == audit["manifest_sha256"]
        assert meta["split_sha256"] == hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()
        assert [meta[a] for a in ("group","seed","k","method","steps","n")] == [group,seed,k,method,steps,n]
        assert meta["unlabeled_used_pool"] == (0 if method == "CNN" else len(rows)-len(ids))
        ref = root/"runs"/"k{:02d}_s{}_FlexMatch".format(k or 60, seed)
        base = json.loads((ref / "metrics.json").read_text())
        assert base["init_sha256"] == meta["init_sha256"]
        if group == "random":
            assert base["split_sha256"] == meta["split_sha256"] and steps == base["steps"]
        if group in ("single", "spread"):
            for c in classes:
                subset = [r for r in selected if int(r["class_id"]) == c]
                assert [int(r["image"].split("_")[1][:-4]) for r in subset] == list(FRAMES)
                tracks = {r["image"].split("_")[0] for r in subset}
                assert len(tracks) == (1 if group=="single" else 5)
                if group == "single":
                    singles[seed, c] = tracks
                else:
                    assert singles[seed, c] < tracks
            other = path_for(n, group, seed, k, "CNN")
            assert (d/"labeled.csv").read_bytes() == (other/"labeled.csv").read_bytes()
        if group.startswith("full"):
            assert np.array_equal(ids, np.arange(len(rows)))
            order = batches(len(rows), steps, B, np.random.RandomState(1000+seed))
            assert np.min(np.bincount(order.ravel(), minlength=len(rows))) >= 1
            if group == "full20":
                assert np.all(np.bincount(order.ravel()) == 20)
                assert np.array_equal(order[:STEPS[n]], batches(len(rows), STEPS[n], B, np.random.RandomState(1000+seed)))
        h = np.loadtxt(d/"history.csv", delimiter=",", skiprows=1)
        assert h.shape == (steps, 3+n) and np.isfinite(h).all()
        np.testing.assert_allclose(64*h[:,2], h[:,3:].sum(1), atol=1e-5)
        if method == "CNN":
            assert np.all(h[:,1:]==0)
        else:
            assert abs(meta["acceptance"]-h[:,2].mean()) < 1e-6
            if method == "AcceptAll":
                assert np.all(h[:,2] == 1)
        if group.startswith("full"):
            if group == "full":
                histograms[seed] = h[:,0]
            else:
                np.testing.assert_allclose(h[:STEPS[n],0], histograms[seed], rtol=2e-5, atol=1e-6)
        pred = np.loadtxt(d/"predictions.csv", delimiter=",", skiprows=1)
        assert np.array_equal(pred[:,0], np.arange(len(y))) and np.array_equal(pred[:,1], y)
        p = pred[:,2].astype(int)
        assert np.array_equal(confusion_matrix(y,p,labels=classes), np.loadtxt(d/"confusion.csv",delimiter=","))
        measured = [accuracy_score(y,p), f1_score(y,p,average="macro"), balanced_accuracy_score(y,p)]
        np.testing.assert_allclose(measured, [meta[m] for m in ("accuracy","macro_f1","balanced_accuracy")], atol=1e-12, rtol=0)
        model = network(n)
        model.load_state_dict(torch.load(d/"model.pt", map_location="cpu"))
        model.to(DEVICE).eval()
        with torch.no_grad():
            scores = torch.cat([model(images(a)).softmax(1).cpu() for a in np.array_split(x, (len(x)+127)//128)]).numpy()
        assert np.array_equal(classes[scores.argmax(1)], p), d
        max_err = max(max_err, float(abs(scores.max(1)-pred[:,3]).max()))
        assert max_err < 1e-4
        checked += 1
        if checked % 10 == 0:
            print("Verified", n, checked, flush=True)
    assert checked == (75 if n==2 else 42)
    result = dict(n=n, runs=checked, predictions=checked*len(y), max_confidence_diff=max_err,
                  prediction_mismatches=0, matched_splits_and_initializations=True, train_test_hash_overlap=0,
                  sklearn_metrics_match=True, full_label_coverage=1.0)
    if n == 43:
        result["full_schedule_first_1600_losses_match"] = True
    else:
        result["diversity_matched_frames_and_track_counts"] = True
    (EXT / str(n) / "verification.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=int, choices=[2,43])
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    for n in ([args.task] if args.task else PLAN):
        verify(n)
