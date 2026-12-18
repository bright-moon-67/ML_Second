"""Summarize all trials. Tables use fractions unless the column has a pp suffix."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image

from prepare_gtsrb import OUT, PLAN, ROOT

METHODS = {2: ["CNN", "FlexMatch", "PseudoLabel"], 43: ["CNN", "FlexMatch"]}
STYLE = {"CNN": ("#235B91", "o", "-"), "FlexMatch": ("#BF4B15", "s", "--"),
         "PseudoLabel": ("#00745C", "^", "-.")}
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)


def write(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def aggregate():
    trials, groups, diffs, recalls, errors, trends = [], [], [], [], [], []
    cms, series, means = {}, {}, {}
    for n, (budgets, seeds) in PLAN.items():
        folder = OUT / str(n)
        labels = json.loads((folder / "audit.json").read_text())["classes"]
        for k in budgets:
            for method in METHODS[n]:
                paths = [folder / "runs" / "k{:02d}_s{}_{}".format(k, s, method) for s in range(seeds)]
                rows = [json.loads((p / "metrics.json").read_text()) for p in paths]
                trials.extend(rows)
                key = (n, k, method)
                entry = dict(n=n, k=k, method=method, seeds=seeds, labeled=n*k,
                             unlabeled_pool=rows[0]["unlabeled_used_pool"])
                for metric in ["accuracy", "macro_f1", "balanced_accuracy", "labeled_tracks", "train_seconds", "acceptance"]:
                    v = [r[metric] for r in rows]
                    entry[metric+"_mean"] = np.mean(v) if v[0] is not None else None
                    entry[metric+"_sd"] = np.std(v, ddof=1) if v[0] is not None else None
                    series[key+(metric,)] = np.array(v)
                means[key] = entry
                groups.append(entry)
                if method != "CNN":
                    d = dict(n=n, k=k, comparison=method+" - CNN", seeds=seeds)
                    for metric in ["accuracy", "macro_f1"]:
                        gain = 100*(series[key+(metric,)] - series[n, k, "CNN", metric])
                        d[metric+"_mean_pp"] = gain.mean()
                        d[metric+"_sd_pp"] = gain.std(ddof=1)
                        d[metric+"_wins"] = int(sum(gain > 1e-12))
                        d[metric+"_ties"] = int(sum(abs(gain) <= 1e-12))
                    diffs.append(d)
                mats = np.stack([np.loadtxt(p / "confusion.csv", delimiter=",", dtype=int) for p in paths])
                rates = mats / mats.sum(2)[:, :, None]
                cms[key] = rates.mean(0)
                for i, c in enumerate(labels):
                    recalls.append(dict(n=n, k=k, method=method, class_id=c, test_count=mats[0, i].sum(),
                                        recall_mean=rates[:, i, i].mean(), recall_sd=rates[:, i, i].std(ddof=1)))
                total = mats.sum(0)
                for j in np.argsort(-total.ravel()):
                    a, b = divmod(int(j), n)
                    if a != b and total[a, b] > 0:
                        errors.append(dict(n=n, k=k, method=method, true_class=labels[a], predicted_class=labels[b],
                                           errors_across_seeds=total[a, b], true_count_across_seeds=total[a].sum(),
                                           fraction_of_true_class=total[a,b]/total[a].sum()))
                history = np.stack([np.loadtxt(p / "history.csv", delimiter=",", skiprows=1) for p in paths])
                chunks = history.reshape(seeds, 20, -1, n+3).mean(2)
                for i in range(20):
                    trends.append(dict(n=n, k=k, method=method, step_end=(i+1)*history.shape[1]//20,
                                       supervised=chunks[:, i, 0].mean(),
                                       unsupervised=chunks[:, i, 1].mean() if method != "CNN" else None,
                                       acceptance=chunks[:, i, 2].mean() if method != "CNN" else None))
    write("trials.csv", trials)
    write("summary.csv", groups)
    write("paired_gains.csv", diffs)
    write("class_recall.csv", recalls)
    write("misclassifications.csv", errors)
    write("training_curves.csv", trends)
    return means, series, cms, errors, trends


def export(fig, stem):
    fig.savefig(FIG / (stem + ".png"), dpi=300, facecolor="white")
    fig.savefig(FIG / (stem + ".svg"), facecolor="white")
    plt.close(fig)


def axes_style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#8597A7")
    ax.spines["bottom"].set_color("#8597A7")
    ax.grid(axis="y", color="#DAE3EB", lw=.75)
    ax.set_axisbelow(True)


def performance(means, series):
    fig, axs = plt.subplots(2, 2, figsize=(11, 8.1))
    fig.subplots_adjust(top=.86, left=.08, right=.98, bottom=.115, hspace=.34, wspace=.19)
    for col, (n, (budgets, seeds)) in enumerate(PLAN.items()):
        for row, (metric, title) in enumerate([("macro_f1", "Macro-F1（%）"), ("accuracy", "准确率（%）")]):
            ax = axs[row, col]
            axes_style(ax)
            for i, m in enumerate(METHODS[n]):
                color, marker, ls = STYLE[m]
                records = [means[n, k, m] for k in budgets]
                x = np.arange(len(budgets)) + (i-(len(METHODS[n])-1)/2)*.075
                ax.errorbar(x, [100*r[metric+"_mean"] for r in records],
                            yerr=[100*r[metric+"_sd"] for r in records], color=color, capsize=3,
                            marker=marker, ms=5, lw=1.9, elinewidth=1.1, ls=ls, label=m)
            ax.set_xticks(np.arange(len(budgets)), budgets)
            ax.set_ylim(20, 102)
            ax.set_yticks(np.arange(20, 101, 20))
            ax.set_ylabel(title)
            if row == 0:
                ax.set_title(("二分类" if n == 2 else "43 分类")+"    ·    {} 个种子".format(seeds), fontsize=13, pad=10)
            else:
                ax.set_xlabel("每类标注图片数")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5,.993))
    fig.text(.5, .021, "点与误差线为跨种子均值 ± 样本标准差。横轴为离散档位，同档点位略作错开。", ha="center", fontsize=10)
    export(fig, "performance")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.1))
    fig.subplots_adjust(top=.85, bottom=.24, left=.09, right=.98, wspace=.20)
    for ax, (n, (budgets, seeds)) in zip(axs, PLAN.items()):
        axes_style(ax)
        ax.axhline(0, color="#35495B", lw=1.2)
        for i, k in enumerate(budgets):
            d = (series[n,k,"FlexMatch","macro_f1"]-series[n,k,"CNN","macro_f1"])*100
            ax.scatter(i+np.linspace(-.12,.12,seeds), d, s=28, color="#235B91", alpha=.8, label="配对差值" if i==0 else None)
            ax.plot([i-.22, i+.22], [d.mean()]*2, color="#BF4B15", lw=3, label="均值" if i==0 else None)
        ax.set_xticks(np.arange(len(budgets)), budgets)
        ax.set_title("二分类" if n==2 else "43 分类")
        ax.set_xlabel("每类标注图片数")
        ax.set_ylim(-55, 28)
    axs[0].set_ylabel("Macro-F1 差值（百分点）")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    export(fig, "paired_gain")


def confusion(cms):
    fig, axs = plt.subplots(2, 3, figsize=(9, 5.9))
    fig.subplots_adjust(top=.88, bottom=.12, left=.08, right=.98, hspace=.42, wspace=.31)
    for row, k in enumerate([5, 60]):
        for col, m in enumerate(METHODS[2]):
            ax = axs[row, col]
            cm = cms[2,k,m]
            ax.imshow(cm, vmin=0, vmax=1, cmap="Blues", interpolation="nearest")
            for (i, j), v in np.ndenumerate(cm):
                ax.text(j, i, "{:.1%}".format(v), va="center", ha="center", color="white" if v>.55 else "#142C40")
            ax.set_xticks([0, 1], [0, 23])
            ax.set_yticks([0, 1], [0, 23])
            if not row:
                ax.set_title(m, pad=10)
            ax.set_ylabel("每类 {} 张".format(k))
    fig.text(.5,.025,"行表示真实类别，列表示预测类别。各行归一化后取 5 个种子的平均值。",ha="center")
    export(fig, "confusion_binary")
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.8))
    fig.subplots_adjust(left=.055, right=.90, top=.90, bottom=.15, wspace=.18)
    for ax, m in zip(axs, METHODS[43]):
        im = ax.imshow(cms[43,60,m], vmin=0, vmax=1, cmap="Blues", interpolation="nearest")
        ax.set_xticks(np.arange(0,43,3))
        ax.set_yticks(np.arange(0,43,3))
        ax.tick_params(labelsize=8)
        ax.set_title(m)
        ax.set_xlabel("预测类别")
        ax.set_ylabel("真实类别")
    fig.colorbar(im, cax=fig.add_axes([.925,.18,.012,.68]))
    fig.text(.5,.024,"每类标注 60 张。颜色为按真实类别归一化的预测比例，取 3 个种子的平均值。",ha="center")
    export(fig, "confusion_43")


def diagnostics(trends):
    fig, axs = plt.subplots(1, 2, figsize=(10.8, 4.2))
    fig.subplots_adjust(top=.86, bottom=.25, left=.085, right=.98, wspace=.21)
    for ax, n in zip(axs, PLAN):
        axes_style(ax)
        for i, k in enumerate(PLAN[n][0]):
            rows = [r for r in trends if r["n"] == n and r["method"] == "FlexMatch" and r["k"] == k]
            ax.plot([r["step_end"] for r in rows], [100*r["acceptance"] for r in rows],
                    label="k = {}".format(k), color=["#235B91","#BF4B15","#00745C","#774C94","#6D5728"][i],
                    marker="os^Dv"[i], ls=["-","--","-.",":","-"][i], ms=3, lw=1.4)
        ax.set_title("二分类" if n==2 else "43 分类")
        ax.set_ylim(85,101)
        ax.set_xlabel("更新步数")
        ax.legend(loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    axs[0].set_ylabel("伪标签接纳率（%）")
    fig.text(.5,.028,"FlexMatch 实际损失掩码。每段覆盖 5% 的训练步数，跨种子平均。43 分类各曲线接近 100% 并重合。",ha="center",fontsize=9.5)
    export(fig, "acceptance")


def examples(errors):
    folder = OUT / "43"
    root, = (ROOT / "00_dataset").glob("*-43分类/GTSRB/Test")
    with (folder / "manifest.csv").open() as f:
        paths = [r["image"] for r in csv.DictReader(f) if r["split"]=="test"]
    pred = np.stack([np.loadtxt(p, delimiter=",", skiprows=1) for p in sorted((folder/"runs").glob("k60_s*_FlexMatch/predictions.csv"))])
    top = [r for r in errors if r["n"]==43 and r["k"]==60 and r["method"]=="FlexMatch"][:4]
    fig, axs = plt.subplots(2,4, figsize=(9.5,5.3))
    fig.subplots_adjust(top=.84,bottom=.16,left=.09,right=.99,wspace=.14,hspace=.22)
    chosen, used = [], set()
    with np.load(folder / "images.npz") as data:
        pixels = data["test"].astype(np.float32)
    brightness = pixels.mean((1,2,3))
    contrast = pixels.std((1,2,3))
    for col, r in enumerate(top):
        a, b = r["true_class"],r["predicted_class"]
        count = (pred[:,:,2]==b).sum(0)
        idx = int(np.argmax(np.where(pred[0,:,1]==a, count, -1)))
        # Illustrative references are distinct, well-exposed frames, never
        # used for model selection. Leave the original image pixels unchanged.
        refs = np.flatnonzero((pred[0,:,1]==b) & (brightness>90) & (brightness<180))
        ref = next(j for j in refs[np.argsort(-contrast[refs])] if paths[j].split("_")[0] not in used)
        used.add(paths[ref].split("_")[0])
        for row, j in enumerate([idx, ref]):
            ax = axs[row,col]
            with Image.open(root/paths[j]) as im:
                ax.imshow(np.asarray(im), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axs[0,col].set_title("{} → {}   ({}/3)".format(a,b,count[idx]), fontsize=11)
        axs[1,col].set_xlabel("类别 {}".format(b))
        chosen.append(dict(true_id=a, predicted_id=b, error_image=paths[idx], seeds_predicting_b=count[idx], reference_image=paths[ref]))
    fig.text(.014,.66,"误判图",va="center")
    fig.text(.014,.32,"参照图",va="center")
    fig.text(.5,.038,"FlexMatch 每类标注 60 张。括号为对同一张图作出该误判的种子数。下排为预测类别的另一张测试图。",ha="center",fontsize=9)
    write("example_images.csv", chosen)
    export(fig, "error_examples")


if __name__ == "__main__":
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"font.size": 10.5, "axes.unicode_minus": False, "text.color": "#183349",
                         "axes.labelcolor": "#183349", "xtick.color": "#183349", "ytick.color": "#183349"})
    means, series, cms, errors, trends = aggregate()
    performance(means, series)
    confusion(cms)
    diagnostics(trends)
    examples(errors)
    print("Summarized", len(means), "groups into", FIG)
