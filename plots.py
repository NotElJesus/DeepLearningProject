from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

resultsFolder = Path("results")

figuresFolder = Path("figures")
figuresFolder.mkdir(exist_ok=True)

def plotConfusionMatrices():
    lrMatrix = pd.read_csv(resultsFolder / "lrConfusionMatrix.csv", index_col=0)
    cnnMatrix = pd.read_csv(resultsFolder / "cnnSeed42ConfusionMatrix.csv", index_col=0)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    lrDisplay = ConfusionMatrixDisplay(confusion_matrix=lrMatrix.to_numpy(), display_labels=lrMatrix.columns)
    cnnDisplay = ConfusionMatrixDisplay(confusion_matrix=cnnMatrix.to_numpy(), display_labels=cnnMatrix.columns)

    maxCount = max(lrMatrix.to_numpy().max(), cnnMatrix.to_numpy().max())

    for display, ax, title in zip([lrDisplay, cnnDisplay], axes, ["Logistic Regression", "CNN - seed 42"]):
        display.plot(ax=ax, cmap="Greys", colorbar=False, values_format="d", xticks_rotation=45, im_kw={"vmin": 0, "vmax": maxCount})
        ax.set_title(title)

    fig.tight_layout()
    fig.savefig(figuresFolder / "confusionMatrices.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

def plotPerActivityF1():
    activityResults = pd.read_csv(resultsFolder / "perActivityResults.csv")

    fig, axes = plt.subplots(figsize=(10, 6))

    axes.plot(activityResults["activity"], activityResults["lrF1"], "o--", color="black", label="Logistic regression")
    axes.errorbar(activityResults["activity"], activityResults["cnnMeanF1"], yerr=activityResults["cnnStdF1"], fmt="s-", color="gray", capsize=4, label="CNN mean ± 1 SD across five seeds")
    axes.set_ylabel("Test F1")
    axes.set_ylim(0, 1.05)
    axes.tick_params(axis="x", labelrotation=30)
    axes.legend()

    fig.tight_layout()
    fig.savefig(figuresFolder / "perActivityF1.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

def plotTrainingCurve():
    history = pd.read_csv(resultsFolder / "cnnFinal_lr0.0003_drop0.3_seed42History.csv")

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(history["epoch"], history["trainLoss"],"o-", color="black", label="Training loss")
    ax.plot(history["epoch"], history["validationLoss"], "s--", color="gray",label="Validation loss")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Selected CNN configuration — seed 42")
    ax.legend()

    fig.tight_layout()
    fig.savefig(figuresFolder / "trainingCurve.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

def plotData():
    plotConfusionMatrices()
    plotPerActivityF1()
    plotTrainingCurve()

if __name__ == "__main__":
    plotData()
