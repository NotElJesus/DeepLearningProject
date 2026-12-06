from pathlib import Path
from evaluate import calculateMetrics

import numpy as np
import pandas as pd
import json
from sklearn.metrics import f1_score, confusion_matrix

resultsFolder = Path("results")
cnnSeed = [42, 43, 44, 45, 46]
activityNames = ["Walking", "Walking upstairs", "Walking downstairs", "Sitting", "Standing", "Laying"]

def bootstrapComparison(nResamples=2000, seed=42):
    testPredictions = pd.read_csv(resultsFolder / "testPredictions.csv")
    participantIDs = np.unique(testPredictions["participantID"])
    rng = np.random.default_rng(seed)
    bootstrapDifference = []

    for resample in range(nResamples):
        sampledParticipants = rng.choice(participantIDs, size=len(participantIDs), replace=True)

        sampledGroups = []

        for participant in sampledParticipants:
            participantRows = testPredictions[testPredictions["participantID"] == participant]

            sampledGroups.append(participantRows)

        sampledData = pd.concat(sampledGroups, ignore_index=True)

        lrMacroF1 = calculateMetrics(sampledData["trueLabel"], sampledData["lrPrediction"])["macroF1"]

        seedDifferences = []

        for s in cnnSeed:
            cnnMacroF1 = calculateMetrics(sampledData["trueLabel"], sampledData[f"cnnSeed{s}"])["macroF1"]

            seedDifferences.append(cnnMacroF1 - lrMacroF1)

        meanDifference = np.mean(seedDifferences)

        bootstrapDifference.append(meanDifference)

    pd.DataFrame({"meanMacroDifference": bootstrapDifference}).to_csv(resultsFolder / "bootstrapDifferences.csv", index=False)

    lower, upper = np.percentile(bootstrapDifference, [2.5, 97.5])

    summary = {
        "nResamples": nResamples,
        "bootstrapSeed": seed,
        "nParticipants": len(participantIDs),
        "cnnSeeds": cnnSeed,
        "differenceDirection": "CNN minus LR",
        "confidenceLevel": 0.95,
        "lower": float(lower),
        "upper": float(upper)
    }

    with open(resultsFolder / "bootstrapSummary.json", "w") as file:
        json.dump(summary, file, indent=2)

    print(f"95% CI for CNN minus LR macro-F1: [{lower:.4f}, {upper:.4f}]")

def perActivityAnalysis():
    testPredictions = pd.read_csv(resultsFolder / "testPredictions.csv")

    lrF1 = f1_score(testPredictions["trueLabel"], testPredictions["lrPrediction"], labels=list(range(6)), average=None, zero_division=0)

    cnnF1Scores = []

    for seed in cnnSeed:
        cnnSeedF1 = f1_score(testPredictions["trueLabel"], testPredictions[f"cnnSeed{seed}"], labels=list(range(6)), average=None, zero_division=0)

        cnnF1Scores.append(cnnSeedF1)

    cnnF1Scores = np.stack(cnnF1Scores)

    cnnMeanF1 = cnnF1Scores.mean(axis=0)
    cnnStdF1 = cnnF1Scores.std(axis=0, ddof=1)

    activityResults = pd.DataFrame({
        "activity": activityNames,
        "lrF1": lrF1,
        "cnnMeanF1": cnnMeanF1,
        "cnnStdF1": cnnStdF1,
        "cnnMinusLr": cnnMeanF1 - lrF1
    })

    activityResults.to_csv(resultsFolder / "perActivityResults.csv", index=False)

def confusionAnalysis():
    testPredictions = pd.read_csv(resultsFolder / "testPredictions.csv")

    lrMatrix = confusion_matrix(testPredictions["trueLabel"], testPredictions["lrPrediction"], labels=list(range(6)))
    cnnMatrix = confusion_matrix(testPredictions["trueLabel"], testPredictions["cnnSeed42"], labels=list(range(6)))

    pd.DataFrame(lrMatrix, index=activityNames, columns=activityNames).to_csv(resultsFolder / "lrConfusionMatrix.csv")
    pd.DataFrame(cnnMatrix, index=activityNames, columns=activityNames).to_csv(resultsFolder / "cnnSeed42ConfusionMatrix.csv")

def analyzeModels():
    bootstrapComparison()
    perActivityAnalysis()
    confusionAnalysis()
if __name__ == "__main__":
    analyzeModels()