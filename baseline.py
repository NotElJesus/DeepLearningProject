import numpy as np
from data import loadSplit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from time import perf_counter
from pathlib import Path
import pandas as pd
import joblib

def lrBaseline():
    features, signals, labels, subjects = loadSplit()

    with np.load("results/splitIndices.npz") as data:
        trainIndices = data["trainIndices"]
        valIndices = data["valIndices"]

    cValues = [0.001, 0.01, 0.1, 1, 10, 100]

    bestMacroF1 = -1.0
    bestPipeline = None
    bestC = None

    results = []
    for c in cValues:
        lrPipeline = make_pipeline(StandardScaler(), LogisticRegression(C=c, solver="lbfgs", max_iter=3000))

        startTime = perf_counter()
        lrPipeline.fit(features[trainIndices], labels[trainIndices])
        trainingSeconds = perf_counter() - startTime

        predictionResults = lrPipeline.predict(features[valIndices])

        accuracyScore = accuracy_score(labels[valIndices], predictionResults)
        macroF1Score = f1_score(labels[valIndices], predictionResults, average="macro", zero_division=0)
        results.append({"C": c, "validationAccuracy": accuracyScore, "validationMacroF1": macroF1Score, "trainingSeconds": trainingSeconds})

        if macroF1Score > bestMacroF1:
            bestMacroF1 = macroF1Score
            bestPipeline = lrPipeline
            bestC = c

        print(f"C={c:g} | Validation accuracy: {accuracyScore:.4f} | Macro-F1: {macroF1Score:.4f}")

    resultsFolder = Path("results")
    resultsFolder.mkdir(exist_ok=True)

    checkpointsFolder = Path("checkpoints")
    checkpointsFolder.mkdir(exist_ok=True)

    tableResults = pd.DataFrame(results)
    tableResults.to_csv(resultsFolder / "lrValidationResults.csv", index=False)

    joblib.dump(bestPipeline, checkpointsFolder / "lrBest.joblib")

    print(f"Selected C={bestC:g} | Validation macro-F1: {bestMacroF1:.4f}")

if __name__ == "__main__":
    lrBaseline()