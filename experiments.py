from train import trainCNN
import pandas as pd
from pathlib import Path

resultsFolder = Path("results")
resultsFolder.mkdir(exist_ok=True)

def tuneCNN():
    learningRates = [0.0001, 0.0003, 0.001]
    dropoutRates = [0.0, 0.3]

    results = []

    for lr in learningRates:
        for dropout in dropoutRates:
            runName = f"cnnTune_lr{lr}_drop{dropout}_seed42"

            runSummary = trainCNN(maxEpochs=50, learningRate=lr, dropout=dropout, runName=runName)

            results.append(runSummary)
            pd.DataFrame(results).to_csv(resultsFolder / "cnnTuningResults.csv", index=False)

    return results

def repeatBestCNN():
    tuningResults = pd.read_csv(resultsFolder / "cnnTuningResults.csv")

    bestRow = tuningResults.loc[tuningResults["bestMacroF1"].idxmax()]

    lr = float(bestRow["learningRate"])
    dropout = float(bestRow["dropout"])

    predefinedSeeds = [42, 43, 44, 45, 46]

    results = []

    for seed in predefinedSeeds:
        runName = f"cnnFinal_lr{lr}_drop{dropout}_seed{seed}"

        runSummary = trainCNN(maxEpochs=50, seed=seed, learningRate=lr, dropout=dropout, runName=runName)

        results.append(runSummary)
        pd.DataFrame(results).to_csv(resultsFolder / "cnnSeedResults.csv", index=False)

    return results

if __name__ == "__main__":
    repeatBestCNN()