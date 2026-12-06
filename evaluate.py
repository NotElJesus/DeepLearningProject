from pathlib import Path
import joblib
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

from data import loadSplit
from model import ActivityCNN


resultsFolder = Path("results")
resultsFolder.mkdir(exist_ok=True)

def loadModels():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    lrPipeline = joblib.load(Path("checkpoints") / "lrBest.joblib")

    seedResults : pd.DataFrame = pd.read_csv("results/cnnSeedResults.csv")

    cnnModels = {}

    for seed, runName in seedResults[["seed", "runName"]].itertuples(index=False, name=None):
        checkpointPath = Path("checkpoints") / f"{runName}Best.pt"
        checkpoint = torch.load(checkpointPath, map_location=device, weights_only=True)
        model = ActivityCNN(dropout=checkpoint["dropout"]).to(device)

        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        cnnModels[seed] = model

    return lrPipeline, cnnModels, device

def predictCNN(model, signals, device, batchSize=64):
    tensorSignals = torch.from_numpy(signals).float()

    signalDataset = TensorDataset(tensorSignals)
    signalDataloader = DataLoader(signalDataset, batch_size=batchSize, shuffle=False)

    allPredictions = []

    model.eval()

    with torch.no_grad():
        for (batchSignals,) in signalDataloader:
            batchSignals = batchSignals.to(device)
            outputs = model(batchSignals)

            predictions = outputs.argmax(dim=1)
            allPredictions.append(predictions.cpu().numpy())

    return np.concatenate(allPredictions)

def loadTestData():
    features, signals, labels, participantIDs = loadSplit("test")

    with np.load("data/cnnPrepared.npz") as data:
        mean = data["mean"]
        std = data["std"]

    normalizedSignals = (signals - mean) / std

    return features, normalizedSignals, labels, participantIDs

def evaluateModels():
    lr, cnnModels, device = loadModels()
    features, normalizedSignals, labels, participantIDs = loadTestData()

    lrPredictions = lr.predict(features)

    cnnPredictions = {}

    for seed, model in cnnModels.items():
        cnnPredictions[seed] = predictCNN(model, normalizedSignals, device)

    predictionData = {"participantID": participantIDs, "trueLabel": labels, "lrPrediction": lrPredictions}

    for seed, predictions in cnnPredictions.items():
        predictionData[f"cnnSeed{seed}"] = predictions

    predictionTable = pd.DataFrame(predictionData)

    predictionTable.to_csv(resultsFolder / "testPredictions.csv", index=False)

    metricRows = []

    lrMetrics = calculateMetrics(labels, lrPredictions)
    metricRows.append({
        "model": "LR",
        "seed": None,
        **lrMetrics,
        })

    for seed, predictions in cnnPredictions.items():
        cnnMetrics = calculateMetrics(labels, predictions)
        metricRows.append({
            "model": "CNN",
            "seed": seed,
            **cnnMetrics,
        })

    pd.DataFrame(metricRows).to_csv(resultsFolder / "testMetrics.csv", index=False)

    return labels, participantIDs, lrPredictions, cnnPredictions

def calculateMetrics(labels, predictions):
    return {
        "accuracy": accuracy_score(labels, predictions),
        "macroF1": f1_score(
            labels,
            predictions,
            labels=list(range(6)),
            average="macro",
            zero_division=0
        )
    }


if __name__ == "__main__":
    print("")