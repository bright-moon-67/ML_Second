"""Create seed-level tables and paired contrasts without selecting test runs."""
import csv
import json
from collections import defaultdict

import numpy as np

from prepare_gtsrb import OUT, PLAN

EXT = OUT / "extensions"
METRICS = ("accuracy", "macro_f1", "balanced_accuracy", "acceptance", "train_seconds")
ORDER = ["CNN", "PseudoLabel", "FlexMatch", "Fixed95", "AcceptAll"]


def write_csv(name, records):
    with (EXT/name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def read_all(tasks):
    runs = {}
    for n in tasks:
        for base, pattern in [(OUT/str(n), "runs/*/metrics.json"), (EXT/str(n), "*/metrics.json")]:
            for p in sorted(base.glob(pattern)):
                row = json.loads(p.read_text())
                row.setdefault("group", "random")
                row["folder"] = p.parent.relative_to(OUT).as_posix()
                row["source"] = "extension" if base.parent == EXT else "main"
                key = (n, row["group"], row["k"], row["method"], row["seed"])
                assert key not in runs
                runs[key] = row
        assert sum(key[0]==n for key in runs) == (150 if n == 2 else 66)
    return runs


def summarize(tasks=(2,43), save=True):
    runs = read_all(tasks)
    groups = defaultdict(list)
    for key in sorted(runs):
        groups[key[:-1]].append(runs[key])
    summary, vals, curves, recall = {}, {}, [], []
    for key, rows in groups.items():
        n, group, k, method = key
        assert [r["seed"] for r in rows] == list(range(PLAN[n][1]))
        record = {a: rows[0][a] for a in ("n","group","k","method","labeled","unlabeled_used_pool","steps","source")}
        record["seeds"] = len(rows)
        record["mean_tracks"] = np.mean([r["labeled_tracks"] for r in rows])
        for m in METRICS:
            x = np.array([r[m] for r in rows])
            vals[key+(m,)] = x
            record[m+"_mean"] = None if x[0] is None else float(x.mean())
            record[m+"_sd"] = None if x[0] is None else float(x.std(ddof=1))
        summary[key] = record
        if not save:
            continue
        matrices = np.stack([np.loadtxt(OUT/r["folder"]/"confusion.csv", delimiter=",",dtype=int) for r in rows])
        rates = matrices.diagonal(axis1=1,axis2=2) / matrices.sum(2)
        for col, class_id in enumerate([0,23] if n==2 else range(n)):
            recall.append(dict(n=n, group=group, k=k, method=method, class_id=class_id,
                               test_count=matrices[0,col].sum(), mean=rates[:,col].mean(),
                               sd=rates[:,col].std(ddof=1)))
        if method != "CNN":
            h = np.stack([np.loadtxt(OUT/r["folder"]/"history.csv", delimiter=",",skiprows=1,usecols=(0,1,2))
                          for r in rows])
            record["rejected"] = int(round((1-h[:,:,2]).sum()*64))
            record["exposures"] = h.shape[0]*h.shape[1]*64
            blocks = h.reshape(len(rows),20,-1,3).mean(2)
            for j in range(20):
                curves.append(dict(n=n,group=group,k=k,method=method,step_end=(j+1)*h.shape[1]//20,
                                   sup=blocks[:,j,0].mean(),unsup=blocks[:,j,1].mean(),
                                   acceptance=blocks[:,j,2].mean(),acceptance_sd=blocks[:,j,2].std(ddof=1)))
        else:
            record.update(rejected=None,exposures=None)
    pairs, contrasts, agreement = [], [], []

    def compare(title, n, k, plus, minus):
        # Terms are signed to allow the interaction between sampling and method.
        d = dict(n=n, k=k, comparison=title, seeds=PLAN[n][1])
        by_seed = [dict(n=n, k=k, comparison=title, seed=s) for s in range(PLAN[n][1])]
        for metric in METRICS[:3]:
            x = 100*(sum(vals[(n,)+key+(metric,)] for key in plus) -
                     sum(vals[(n,)+key+(metric,)] for key in minus))
            d[metric+"_pp"] = x.mean()
            d[metric+"_sd_pp"] = x.std(ddof=1)
            d[metric+"_wins"] = int((x>1e-10).sum())
            d[metric+"_ties"] = int((abs(x)<1e-10).sum())
            for row, value in zip(by_seed, x):
                row[metric+"_pp"] = value
        pairs.extend(by_seed)
        contrasts.append(d)

    if 2 in tasks:
        for m in ("CNN","FlexMatch"):
            compare("spread - single / "+m, 2, 5, [("spread",5,m)], [("single",5,m)])
        for group in ("single","spread"):
            compare("FlexMatch - CNN / "+group, 2, 5, [(group,5,"FlexMatch")], [(group,5,"CNN")])
        compare("spread - single / FlexMatch gain over CNN", 2, 5,
                [("spread",5,"FlexMatch"),("single",5,"CNN")],
                [("single",5,"FlexMatch"),("spread",5,"CNN")])
    for n in tasks:
        for k in PLAN[n][0]:
            if save:
                for seed in range(PLAN[n][1]):
                    dynamic = runs[n,"random",k,"FlexMatch",seed]
                    all_labels = runs[n,"random",k,"AcceptAll",seed]
                    assert all(dynamic[field] == all_labels[field] for field in
                               ("manifest_sha256","init_sha256","split_sha256","steps"))
                    a,b = [OUT/r["folder"] for r in (dynamic,all_labels)]
                    x,y = [np.loadtxt(p/"predictions.csv",delimiter=",",skiprows=1) for p in (a,b)]
                    assert np.array_equal(x[:,:2],y[:,:2])
                    mask = np.loadtxt(a/"history.csv",delimiter=",",skiprows=1,usecols=2)
                    agreement.append(dict(n=n,k=k,seed=seed,dynamic_rejected=int(round(64*(1-mask).sum())),
                                          test_images=len(x), prediction_differences=int((x[:,2]!=y[:,2]).sum()),
                                          max_confidence_diff=float(abs(x[:,3]-y[:,3]).max()),
                                          equal_history=(a/"history.csv").read_bytes()==(b/"history.csv").read_bytes()))
            for a,b in [("FlexMatch","Fixed95"), ("FlexMatch","AcceptAll"), ("Fixed95","AcceptAll"),
                        ("PseudoLabel","CNN"), ("FlexMatch","PseudoLabel"), ("FlexMatch","CNN")]:
                compare(a+" - "+b, n, k, [("random",k,a)], [("random",k,b)])
        for m in ORDER[:3]:
            compare("full - "+m+" k60", n, 60, [("full",None,"CNN")], [("random",60,m)])
        if n == 43:
            compare("full20 - full",n,None,[("full20",None,"CNN")],[("full",None,"CNN")])
    if save:
        write_csv("trials.csv", list(runs.values()))
        write_csv("summary.csv", list(summary.values()))
        write_csv("paired_gains.csv", contrasts)
        write_csv("paired_by_seed.csv", pairs)
        write_csv("class_recall.csv",recall)
        write_csv("training_curves.csv",curves)
        write_csv("mask_agreement.csv",agreement)
    return summary, vals, contrasts


if __name__=="__main__":
    summary, _, contrasts = summarize()
    for key, s in summary.items():
        print(key, "accuracy %.3f F1 %.3f accepted %s" %
              (s["accuracy_mean"],s["macro_f1_mean"],s["acceptance_mean"]))
    print(len(summary), "groups,", len(contrasts), "paired contrasts")
