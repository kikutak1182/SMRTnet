"""Publication-friendly static plots of matched fold means (3 seeds each)."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    validation=pd.read_csv(args.root / "report/fold_means.tsv",sep="\t")
    test=pd.read_csv(args.root / "test/fold_means.tsv",sep="\t")
    order=["A","B","C","D","E01","E03","D_nopair","D_allpool"]
    fig,axes=plt.subplots(1,3,figsize=(15,4.4),layout="constrained")
    colors=plt.cm.tab10(np.linspace(0,.8,5))
    for ax,metric,title in ((axes[0],"recall@100","Validation Recall@100"),(axes[1],"recall@500","Validation Recall@500")):
        matrix=validation.pivot(index="fold",columns="condition",values=metric)[order]*100
        for (_,row),color in zip(matrix.iterrows(),colors):
            ax.plot(range(len(order)),row,marker="o",lw=.8,alpha=.55,color=color,markersize=4)
        ax.plot(range(len(order)),matrix.mean(),color="#111111",lw=2,marker="s",markersize=5,label="Mean of folds")
        ax.set_xticks(range(len(order)),order,rotation=40,ha="right")
        ax.set_title(title)
        ax.set_ylabel("Known positives recovered (%)")
        ax.grid(axis="y",alpha=.2)
    order_test=["A","C","D","E_selected"]
    matrix=test.pivot(index="fold",columns="condition",values="recall@100")[order_test]*100
    for (fold,row),color in zip(matrix.iterrows(),colors):
        axes[2].plot(range(4),row,marker="o",lw=.8,alpha=.6,color=color,label=f"Fold {fold}")
    axes[2].plot(range(4),matrix.mean(),color="#111111",lw=2,marker="s",label="Mean of folds")
    axes[2].set_xticks(range(4),["A","C","D","E (fold-selected)"] ,rotation=35,ha="right")
    axes[2].set_title("Held-out test Recall@100")
    axes[2].set_ylabel("Known positives recovered (%)")
    axes[2].grid(axis="y",alpha=.2)
    axes[2].legend(fontsize=8,loc="best")
    fig.suptitle("Local RNA structure ablations: 5 released folds, mean of 3 seeds within each fold",fontsize=12)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output.with_suffix(".png"),dpi=200)
    fig.savefig(args.output.with_suffix(".svg"))


if __name__=="__main__":
    main()
