"""Plot seed-paired results from the four GTSRB extensions."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image

from analyze_extensions import EXT, summarize, PLAN
from prepare_gtsrb import ROOT
from summarize_gtsrb import axes_style, STYLE

FIG = EXT / "figures"
STYLE.update({"Fixed95": ("#235B91","o","-"), "AcceptAll": ("#00745C","^","-.")})
NAMES = {"FlexMatch":"动态阈值", "Fixed95":"固定 0.95", "AcceptAll":"全部接纳"}


def setup():
    FIG.mkdir(exist_ok=True)
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"font.size":10.5, "axes.unicode_minus":False, "text.color":"#16354A",
                         "axes.labelcolor":"#16354A","xtick.color":"#16354A","ytick.color":"#16354A"})


def save(fig, name):
    for ext in ("png","svg"):
        fig.savefig(FIG/(name+"."+ext),dpi=300,facecolor="white")
    plt.close(fig)


def diversity(v):
    fig, axes = plt.subplots(1, 2, figsize=(9.4,4.3))
    fig.subplots_adjust(left=.085, right=.98, top=.87, bottom=.20, wspace=.18)
    for ax, m in zip(axes, ["CNN","FlexMatch"]):
        axes_style(ax)
        color = STYLE[m][0]
        y = 100*np.stack([v[2,g,5,m,"macro_f1"] for g in ("single","spread")])
        ax.plot([0,1], y, marker="o", ms=4, lw=1.25, color="#8196A7", alpha=.85)
        ax.plot([0,1], y.mean(1), color=color, lw=3, marker="D",ms=6)
        for i, val in enumerate(y.mean(1)):
            ax.text(i+(.07 if i else -.07),val,"{:.2f}".format(val),color=color,va="center",
                    ha="left" if i else "right",fontweight="bold")
        ax.set_xticks([0,1],["集中在 1 块标志","分散至 5 块标志"])
        ax.set(xlim=(-.45,1.45), ylim=(30,100))
        ax.set_title(m+"   "+("{:+.2f} 个百分点".format(np.diff(y.mean(1))[0])),fontsize=12,pad=10)
    axes[0].set_ylabel("Macro-F1（%）")
    fig.text(.5,.033,"每类标注 5 张。细线连接同一种子的两次测试，粗线连接 5 个种子的均值。",ha="center")
    save(fig,"diversity")


def example():
    root, = (ROOT/"00_dataset").glob("*-2分类/GTSRB/Train")
    fig, axs = plt.subplots(4,5,figsize=(8.6,6.4))
    fig.subplots_adjust(left=.16,right=.99,top=.91,bottom=.09,wspace=.06,hspace=.09)
    for j, group in enumerate(("single","spread")):
        with (EXT/"2"/(group+"_k5_s0_CNN")/"labeled.csv").open() as f:
            rows = list(csv.DictReader(f))
        for i, row in enumerate(rows):
            a,b = 2*(i//5)+j, i%5
            ax = axs[a,b]
            with Image.open(root/row["image"]) as im:
                ax.imshow(np.asarray(im), interpolation="nearest")
            if a==0:
                frame = int(row["image"].split("_")[1][:-4])
                ax.set_title("帧 {}".format(frame))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if b==0:
                fig.text(.137,.813-a*.21,"类 {} · {}".format(row["class_id"],"分散" if j else "集中"),
                         ha="right", va="center", fontsize=10)
    fig.text(.5,.025,"种子 0 的完整标注集。各列帧序号相同，原图按各自比例显示。",ha="center")
    save(fig,"diversity_examples")


def lines(ax, v, n, methods, metric, ablation=False):
    axes_style(ax)
    budgets = PLAN[n][0]
    for j,m in enumerate(methods):
        y = 100*np.stack([v[n,"random",k,m,metric] for k in budgets])
        c, marker, ls = STYLE[m]
        x = np.arange(len(budgets)) + (j-1)*.08
        ax.errorbar(x, y.mean(1), yerr=y.std(1,ddof=1), label=NAMES[m] if ablation else m,
                    color=c, marker=marker, ms=5, lw=1.8, elinewidth=1, ls=ls, capsize=3)
    ax.set_xticks(np.arange(len(budgets)), budgets)
    ax.set_xlim(-.32,len(budgets)-.68)
    ax.set_ylim(0,106)
    ax.set_yticks(np.arange(0,101,20))
    ax.set_ylabel({"accuracy":"准确率（%）","macro_f1":"Macro-F1（%）","acceptance":"接纳率（%）"}[metric])


def ablation(v):
    fig, axs = plt.subplots(2,2,figsize=(10,7.5))
    fig.subplots_adjust(top=.86,bottom=.13,left=.09,right=.98,hspace=.24,wspace=.23)
    for j,n in enumerate((2,43)):
        for i,metric in enumerate(("macro_f1","acceptance")):
            ax = axs[i,j]
            lines(ax,v,n,("FlexMatch","Fixed95","AcceptAll"),metric,True)
            if not i:
                ax.set_title("二分类   ·   5 个种子" if n==2 else "43 分类   ·   3 个种子",pad=9)
            else:
                ax.set_xlabel("每类标注图片数")
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc="upper center",frameon=False,ncol=3)
    fig.text(.5,.025,"点与误差线为均值 ± 样本标准差，同档点位略作错开。下排统计实际参与无监督损失的比例。",ha="center",fontsize=9.5)
    save(fig,"threshold")


def pseudo(v):
    fig, axs = plt.subplots(1,2,figsize=(9.8,4.6))
    fig.subplots_adjust(top=.82,bottom=.21,left=.09,right=.98,wspace=.25)
    for ax,metric in zip(axs,("accuracy","macro_f1")):
        lines(ax,v,43,("CNN","PseudoLabel","FlexMatch"),metric)
        ax.set_xlabel("每类标注图片数")
    fig.legend(*axs[0].get_legend_handles_labels(),loc="upper center",frameon=False,ncol=3)
    fig.text(.5,.03,"43 分类。每档 3 个种子，误差线为样本标准差，横轴按档位排列。",ha="center")
    save(fig,"pseudolabel")


def full(v):
    fig, axs = plt.subplots(1,2,figsize=(10.5,4.45))
    fig.subplots_adjust(top=.85,bottom=.22,left=.155,right=.985,wspace=.52)
    for ax,n in zip(axs,(2,43)):
        methods = [("random",60,m) for m in ("CNN","PseudoLabel","FlexMatch")]+[("full",None,"CNN")]
        labels = ["CNN · 60","PseudoLabel · 60","FlexMatch · 60","全标注 · 等步数"]
        if n == 43:
            methods.append(("full20",None,"CNN"))
            labels.append("全标注 · 20 轮")
        for i,key in enumerate(methods):
            y = 100*v[(n,)+key+("macro_f1",)]
            ax.scatter(y,i+np.linspace(-.11,.11,len(y)),s=27,color="#8196A7",zorder=3)
            ax.scatter(y.mean(),i,marker="D",color="#BF4B15" if i>=3 else "#235B91",s=45,zorder=4)
            ax.text(100.4,i,"{:.2f}".format(y.mean()),va="center",ha="left",fontsize=9)
        ax.set_yticks(np.arange(len(labels)),labels)
        ax.set_ylim(len(labels)-.4,-.6)
        ax.set_xlim(70,107)
        ax.set_xticks([70,80,90,100])
        ax.set_xlabel("Macro-F1（%）")
        ax.set_title("二分类" if n==2 else "43 分类",pad=10)
        ax.grid(axis="x",color="#DFE7ED")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)
    fig.text(.5,.03,"60 表示每类标注 60 张。圆点为单次测试，菱形和右侧数字为均值。全标注使用监督 CNN。",ha="center",fontsize=9.5)
    save(fig,"full_label")


if __name__=="__main__":
    setup()
    _,v,_ = summarize(save=False)
    diversity(v)
    example()
    ablation(v)
    pseudo(v)
    full(v)
