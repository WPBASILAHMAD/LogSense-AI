import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve

from inference import NAMES, load
from logs import REPORT


def render(meta, pred, table):
    # Draw validation comparisons from fold summaries and test curves from saved scores.
    sns.set_theme(style="whitegrid")

    def save(key):
        plt.tight_layout()
        plt.savefig(REPORT / f"{key}.png", dpi=130, bbox_inches="tight")
        plt.close()

    for key in ["baseline", "ensemble", "comparison"]:
        df = pd.read_csv(REPORT / f"{key}.csv", index_col=0)
        df[["Accuracy", "Precision", "Recall", "F1"]].plot.barh(
            figsize=(9, 5),
            title=f"{key.title()} • mean validation performance",
            xlim=(0, 1.2),
        )
        save(key)
    for metric in ["Accuracy", "Precision", "Recall", "F1"]:
        df[metric].plot.barh(
            xerr=df[metric + "_sd"],
            figsize=(8, 5),
            xlim=(0, 1.1),
            title=metric + " • validation mean ± SD",
        )
        save(metric)
    for key, fn, x, y in [
        ("ROC", roc_curve, "False positive rate", "True positive rate"),
        ("PR", precision_recall_curve, "Recall", "Precision"),
    ]:
        plt.figure(figsize=(8, 5))
        for name in NAMES:
            a, b, _ = fn(pred.Label, pred[name])
            plt.plot(*((a, b) if key == "ROC" else (b, a)), label=name)
        plt.xlabel(x)
        plt.ylabel(y)
        plt.title(key + " • held-out test")
        plt.legend(bbox_to_anchor=(1, 1))
        save(key)
    _fig, axes = plt.subplots(5, 2, figsize=(10, 16))
    for ax, (name, r) in zip(axes.flat, table.iterrows()):
        sns.heatmap(
            [[r.TN, r.FP], [r.FN, r.TP]],
            annot=True,
            fmt="g",
            cbar=False,
            cmap="Blues",
            ax=ax,
        )
        ax.set(title=name, xlabel="Predicted", ylabel="Actual")
    save("matrices")
    pipe = load(3)
    names = pipe[0][2].get_feature_names_out(pipe[0][1].get_feature_names_out())
    imp = pd.Series(pipe[1].feature_importances_, index=names).sort_values()
    imp.to_csv(REPORT / "importance.csv")
    imp.plot.barh(figsize=(8, 7), title="Random forest • impurity reduction")
    save("importance")
    for i in [8, 9]:
        h = meta["models"][NAMES[i]]["history"]
        _fig, axes = plt.subplots(1, 2 + (i == 9), figsize=(12, 4))
        for ax, k in zip(axes, ["loss", "accuracy", "reconstruction"]):
            for col in [k, "val_" + k]:
                if col in h:
                    ax.plot(range(1, len(h[col]) + 1), h[col], label=col)
            ax.set_xlabel("Epoch")
            ax.legend()
        save(f"learning{i}")
